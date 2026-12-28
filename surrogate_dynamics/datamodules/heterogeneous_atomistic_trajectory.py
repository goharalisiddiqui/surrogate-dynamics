import math
import random
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
from collective_encoder.datamodules.coordinates_hetro import (
    HeterogeneousCoordinatesDataModule,
)

from surrogate_dynamics.datamodules.atomistic_trajectory import (
    AtomisticTrajectoryDataModule,
)


class HeterogeneousAtomisticTrajectoryDataModule(
    HeterogeneousCoordinatesDataModule, AtomisticTrajectoryDataModule
):
    """
    DataModule for multi-species atomistic trajectory sequence prediction tasks.

    Inherits multi-species coordinate reading, bond handling, and label alignment from
    :class:`~collective_encoder.datamodules.coordinates_hetro.HeterogeneousCoordinatesDataModule`
    and time-series windowing/horizon logic from
    :class:`~surrogate_dynamics.datamodules.atomistic_trajectory.AtomisticTrajectoryDataModule`.

    Loads sequence chunks from multiple molecular trajectory sources (different species)
    by injecting a ``CHUNK`` processor into each underlying trajectory datareader,
    ensuring each chunk is a contiguous physical sequence of frames from a single molecule,
    while mixing sequence chunks across species.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary supporting all
        :class:`HeterogeneousCoordinatesDataModule` and
        :class:`AtomisticTrajectoryDataModule` arguments plus:
        - ``sequence_length`` (int, optional): Total number of frames per sequence chunk.
        - ``input_chunk_length`` / ``context_length`` (int, optional): Context window length.
        - ``output_chunk_length`` / ``prediction_length`` (int, optional): Forecast window length.
        - ``n_seq_per_sample`` (int, default 1): Number of forecast chunks per sequence.
    kwargs : dict
        Additional keyword arguments forwarded to
        :class:`HeterogeneousCoordinatesDataModule`.
    """

    _IDENTIFIER = "HETEROGENEOUS_ATOMISTIC_TRAJECTORY"
    _REQUIRED_ARGS = HeterogeneousCoordinatesDataModule._REQUIRED_ARGS.copy()
    _OPTIONAL_ARGS = {
        **AtomisticTrajectoryDataModule._OPTIONAL_ARGS,
        **HeterogeneousCoordinatesDataModule._OPTIONAL_ARGS,
    }
    _COMPATIBLE_DATASETS = ["ATOMISTIC_DARTS"]

    def _inject_chunk_processor_to_config(
        self, dr_cfg: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Return a copy of the datareader configuration with a ``CHUNK`` processor
        matching ``self.sequence_length``.

        Parameters
        ----------
        dr_cfg : dict
            Datareader configuration dictionary (either nested with a
            ``"datareader_args"`` key or a flat datareader argument dictionary).

        Returns
        -------
        dict
            Updated shallow copy of ``dr_cfg`` with the ``CHUNK`` processor
            configured.
        """
        cfg_copy = dict(dr_cfg)
        if "datareader_args" in cfg_copy and isinstance(
            cfg_copy["datareader_args"], dict
        ):
            dr_args = dict(cfg_copy["datareader_args"])
            cfg_copy["datareader_args"] = dr_args
        elif "datareader_type" in cfg_copy or "type" in cfg_copy:
            dr_args = dict(cfg_copy.get("datareader_args") or {})
            cfg_copy["datareader_args"] = dr_args
        else:
            # Flat datareader argument dictionary (no nested datareader_args key)
            dr_args = cfg_copy

        raw_processors = dr_args.get("processors") or []
        processors: List[Dict[str, Any]] = [
            {"type": p["type"], "args": dict(p.get("args") or {})}
            for p in raw_processors
        ]

        injected = False
        for proc in processors:
            if str(proc.get("type", "")).upper() == "CHUNK":
                existing_len = proc["args"].get("chunk_length")
                if existing_len is None:
                    existing_len = proc["args"].get("sequence_length")
                if existing_len is not None and int(existing_len) != int(
                    self.sequence_length
                ):
                    self.raise_error(
                        f"Processor 'CHUNK' has chunk_length={existing_len}, "
                        f"which conflicts with DataModule sequence_length={self.sequence_length}."
                    )
                proc["args"]["chunk_length"] = self.sequence_length
                injected = True
                break

        if not injected:
            processors.insert(
                0,
                {
                    "type": "CHUNK",
                    "args": {"chunk_length": self.sequence_length},
                },
            )

        dr_args["processors"] = processors
        return cfg_copy

    def _initialize_datareaders(self) -> None:
        """
        Resolve ``sequence_length``, inject ``CHUNK`` processors into each datareader,
        and initialize all datareaders.
        """
        self._resolve_sequence_length(inject_into_datareader=False)

        raw_readers = getattr(self, "datareaders_configs", None)
        if raw_readers is None:
            raw_readers = self.args.get("datareaders", [])

        self.datareaders_configs = [
            self._inject_chunk_processor_to_config(dr_cfg)
            if isinstance(dr_cfg, dict)
            else dr_cfg
            for dr_cfg in raw_readers
        ]

        super()._initialize_datareaders()

    def _get_dr_chunk_lengths(self, dr_idx: int) -> Tuple[int, int]:
        """
        Return ``(raw_chunk_len, effective_chunk_len)`` for datareader ``dr_idx``.

        Accounts for ``CHUNK`` and ``COARSE_GRAIN`` processors so post-processed
        chunks remain aligned even when frames are coarse-grained.

        Parameters
        ----------
        dr_idx : int
            Index into ``self.datareaders``.

        Returns
        -------
        tuple of (int, int)
            ``(raw_chunk_len, effective_chunk_len)`` before and after coarse-graining.
        """
        raw_len = max(1, int(getattr(self, "sequence_length", 1) or 1))
        cg_window = 1
        if 0 <= dr_idx < len(getattr(self, "datareaders", [])):
            dr = self.datareaders[dr_idx]
            if hasattr(dr, "get_processors"):
                for proc in dr.get_processors():
                    pid = str(getattr(proc, "_IDENTIFIER", "")).upper()
                    if pid == "CHUNK":
                        clen = getattr(proc, "chunk_length", None) or getattr(
                            proc, "sequence_length", None
                        )
                        if clen is not None:
                            raw_len = max(1, int(clen))
                    elif pid == "COARSE_GRAIN":
                        cg = getattr(proc, "cg_window", None)
                        if cg is not None:
                            cg_window = max(1, int(cg))
        eff_len = max(1, raw_len // cg_window)
        return raw_len, eff_len

    def _calculate_indices(self) -> None:
        """
        Calculate leakage-free train, validation, test, and prediction chunk start
        indices for each datareader.

        Prefers mutually non-overlapping chunk positions when sufficient non-overlapping
        chunks exist; otherwise enforces a chronological purge gap of at least
        ``raw_chunk_len - 1`` raw frames between consecutive active splits.
        """
        self.split_indices_per_dr: List[Dict[str, np.ndarray]] = []
        seq_len = max(1, int(getattr(self, "sequence_length", 1) or 1))
        stride = max(1, int(getattr(self, "stride", 1) or 1))

        train_counts = self._allocate_counts(self.train_size)
        val_counts = self._allocate_counts(self.validation_size)
        test_counts = (
            [
                self._get_dr_max_frames(i) // seq_len
                for i in range(len(self.datareaders))
            ]
            if self.test_full_dataset
            else self._allocate_counts(self.test_size)
        )
        predict_counts = self._allocate_counts(self.predict_size)

        for i in range(len(self.datareaders)):
            avail_indices = self._get_dr_available_indices(i)
            n_avail = len(avail_indices)
            raw_len, _ = self._get_dr_chunk_lengths(i)
            step_non_overlap = max(1, math.ceil(raw_len / stride))
            c_train = train_counts[i]
            c_val = val_counts[i]
            c_test = test_counts[i]
            c_pred = predict_counts[i]

            req_i = (
                c_train
                + c_val
                + (0 if self.test_full_dataset else c_test)
                + c_pred
            )
            if n_avail <= 0:
                self.raise_error(
                    f"Datareader {i} ({self.species_names[i]}) has 0 available "
                    f"chunk start indices (stride={stride}, sequence_length={raw_len})."
                )

            non_overlap_pos = list(range(0, n_avail, step_non_overlap))
            if len(non_overlap_pos) >= req_i:
                if self.sequential:
                    start = (
                        random.randint(0, len(non_overlap_pos) - req_i)
                        if len(non_overlap_pos) > req_i
                        else 0
                    )
                    selected_pos = non_overlap_pos[start : start + req_i]
                else:
                    selected_pos = random.sample(non_overlap_pos, req_i)

                idx_train = avail_indices[np.array(selected_pos[:c_train], dtype=int)]
                idx_val = avail_indices[
                    np.array(selected_pos[c_train : c_train + c_val], dtype=int)
                ]
                if self.test_full_dataset:
                    idx_test = avail_indices[np.array(non_overlap_pos, dtype=int)]
                else:
                    idx_test = avail_indices[
                        np.array(
                            selected_pos[c_train + c_val : c_train + c_val + c_test],
                            dtype=int,
                        )
                    ]
                idx_pred = avail_indices[
                    np.array(
                        selected_pos[
                            c_train
                            + c_val
                            + (0 if self.test_full_dataset else c_test) : req_i
                        ],
                        dtype=int,
                    )
                ]
            else:
                purge_steps = max(0, step_non_overlap - 1)
                disjoint = [("train", c_train), ("val", c_val)]
                if not self.test_full_dataset:
                    disjoint.append(("test", c_test))
                disjoint.append(("predict", c_pred))
                active = [name for name, sz in disjoint if sz > 0]
                n_gaps = max(0, len(active) - 1)
                total_needed = req_i + n_gaps * purge_steps
                if n_avail < total_needed:
                    self.raise_error(
                        f"Datareader {i} ({self.species_names[i]}) has only {n_avail} "
                        f"available chunk start indices (stride={stride}), not enough "
                        f"for {req_i} leakage-free chunks with purge gap {purge_steps} "
                        f"(needs {total_needed})."
                    )
                if not self.sequential and purge_steps > 0 and n_gaps > 0:
                    self.log_warn(
                        f"Species {i} ({self.species_names[i]}): partitioning overlapping "
                        f"chunk windows into disjoint chronological blocks with a "
                        f"{purge_steps}-step purge gap to prevent frame leakage across splits."
                    )
                start = random.randint(0, n_avail - total_needed)
                cursor = start
                placed = False
                assigned: Dict[str, np.ndarray] = {}
                for name, sz in disjoint:
                    if sz <= 0:
                        assigned[name] = np.array([], dtype=int)
                        continue
                    if placed:
                        cursor += purge_steps
                    arr = avail_indices[cursor : cursor + sz].copy()
                    if not self.sequential:
                        arr_list = arr.tolist()
                        random.shuffle(arr_list)
                        arr = np.array(arr_list, dtype=int)
                    assigned[name] = arr
                    cursor += sz
                    placed = True
                idx_train = assigned["train"]
                idx_val = assigned["val"]
                idx_test = (
                    avail_indices.copy()
                    if self.test_full_dataset
                    else assigned["test"]
                )
                idx_pred = assigned["predict"]

            self.split_indices_per_dr.append({
                "train": idx_train,
                "val": idx_val,
                "test": idx_test,
                "predict": idx_pred,
            })

    def _create_datasets(self) -> None:
        """Create heterogeneous split datasets and deduplicate shared embedding models."""
        super()._create_datasets()
        self._deduplicate_embedding_models()

    def _get_complete_chunk_slices(
        self, dr_idx: int, split_idx: int, n_frames: int
    ) -> List[Tuple[int, int]]:
        """
        Return ``(start, end)`` index slices for every complete, uncorrupted chunk
        produced by datareader ``dr_idx`` for ``split_idx``.

        Respects ``COARSE_GRAIN`` effective chunk lengths and drops incomplete chunks
        when individual frames were skipped or filtered so subsequent chunks never
        drift across sequence boundaries.
        """
        raw_len, eff_len = self._get_dr_chunk_lengths(dr_idx)
        if n_frames < eff_len:
            return []

        dr = (
            self.datareaders[dr_idx]
            if 0 <= dr_idx < len(getattr(self, "datareaders", []))
            else None
        )
        split_positions = getattr(dr, "last_split_frame_positions", None)
        if (
            raw_len == eff_len
            and split_positions is not None
            and split_idx < len(split_positions)
            and len(split_positions[split_idx]) == n_frames
        ):
            pos_arr = np.asarray(split_positions[split_idx], dtype=int)
            # Detect whether any frames were dropped relative to contiguous chunk blocks
            if n_frames > 0 and (
                n_frames % eff_len != 0
                or not np.array_equal(pos_arr, np.arange(n_frames, dtype=int))
            ):
                slices: List[Tuple[int, int]] = []
                idx = 0
                while idx < n_frames:
                    chunk_id = int(pos_arr[idx]) // raw_len
                    j = idx + 1
                    while j < n_frames and int(pos_arr[j]) // raw_len == chunk_id:
                        j += 1
                    if j - idx == eff_len:
                        slices.append((idx, j))
                    else:
                        self.log_warn(
                            f"Dropping incomplete chunk {chunk_id} for species {dr_idx} "
                            f"(retained {j - idx}/{eff_len} frames after filtering/skipping).",
                            once=True,
                        )
                    idx = j
                return slices

        if n_frames % eff_len != 0:
            self.log_warn(
                f"Species {dr_idx} split {split_idx} has {n_frames} frames, which is not "
                f"divisible by effective chunk length {eff_len}; truncating trailing "
                f"{n_frames % eff_len} frame(s)."
            )
        n_chunks = n_frames // eff_len
        return [(c * eff_len, (c + 1) * eff_len) for c in range(n_chunks)]

    def _combine_split(
        self,
        structures_per_dr: List[List[Any]],
        labels_per_dr: List[List[Union[Dict[str, torch.Tensor], List[np.ndarray]]]],
        split_idx: int,
    ) -> Tuple[List[Any], Union[Dict[str, torch.Tensor], List[np.ndarray]]]:
        """
        Combine sequence chunks across species while strictly preserving intra-chunk frame contiguity.

        Parameters
        ----------
        structures_per_dr : list of list of ase.Atoms
            Per-datareader structures for each split.
        labels_per_dr : list of list of dict of str to torch.Tensor
            Per-datareader aligned label dictionaries for each split.
        split_idx : int
            Split index (0=train, 1=val, 2=test, 3=predict).

        Returns
        -------
        tuple of (list of ase.Atoms, dict of str to torch.Tensor)
            Combined multi-species structures and aligned label dictionary with intact sequence chunks.
        """
        chunked_structures: List[List[Any]] = []
        is_dict_labels = (
            len(self.datareaders) > 0
            and isinstance(labels_per_dr[0][split_idx], dict)
        )

        if is_dict_labels:
            all_keys: List[str] = []
            for i in range(len(self.datareaders)):
                for k in labels_per_dr[i][split_idx].keys():
                    if k not in all_keys:
                        all_keys.append(k)

            chunked_dict_labels: List[Dict[str, torch.Tensor]] = []
            for i in range(len(self.datareaders)):
                dr_structs = structures_per_dr[i][split_idx]
                dr_lbls = labels_per_dr[i][split_idx]
                if len(dr_structs) == 0:
                    continue

                for c_start, c_end in self._get_complete_chunk_slices(
                    i, split_idx, len(dr_structs)
                ):
                    chunked_structures.append(dr_structs[c_start:c_end])
                    chunked_dict_labels.append(
                        {k: dr_lbls[k][c_start:c_end] for k in all_keys}
                    )

            if not self.sequential and len(chunked_structures) > 0:
                perm = np.random.permutation(len(chunked_structures))
                chunked_structures = [chunked_structures[p] for p in perm]
                chunked_dict_labels = [chunked_dict_labels[p] for p in perm]

            flat_structures = [s for chunk in chunked_structures for s in chunk]
            flat_dict_labels: Dict[str, torch.Tensor] = {}
            for k in all_keys:
                if chunked_dict_labels:
                    flat_dict_labels[k] = torch.cat(
                        [chunk[k] for chunk in chunked_dict_labels], dim=0
                    )
                else:
                    w = (
                        labels_per_dr[0][split_idx][k].shape[1]
                        if (
                            len(self.datareaders) > 0
                            and k in labels_per_dr[0][split_idx]
                            and labels_per_dr[0][split_idx][k].ndim == 2
                        )
                        else 1
                    )
                    flat_dict_labels[k] = torch.zeros(
                        (0, w), dtype=torch.get_default_dtype()
                    )
            return flat_structures, flat_dict_labels

        chunked_labels: List[List[np.ndarray]] = []
        for i in range(len(self.datareaders)):
            dr_structs = structures_per_dr[i][split_idx]
            dr_lbls = labels_per_dr[i][split_idx]
            if len(dr_structs) == 0:
                continue

            for c_start, c_end in self._get_complete_chunk_slices(
                i, split_idx, len(dr_structs)
            ):
                chunked_structures.append(dr_structs[c_start:c_end])
                chunked_labels.append(dr_lbls[c_start:c_end])

        if not self.sequential and len(chunked_structures) > 0:
            perm = np.random.permutation(len(chunked_structures))
            chunked_structures = [chunked_structures[p] for p in perm]
            chunked_labels = [chunked_labels[p] for p in perm]

        flat_structures = [s for chunk in chunked_structures for s in chunk]
        flat_labels = [lbl for chunk in chunked_labels for lbl in chunk]
        return flat_structures, flat_labels


# Support both spellings
HetrogenousAtomisticTrajectoryDataModule = HeterogeneousAtomisticTrajectoryDataModule
