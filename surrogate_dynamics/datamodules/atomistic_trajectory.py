import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from collective_encoder.datamodules.coordinates import CoordinatesDataModule

from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule


class AtomisticTrajectoryDataModule(CoordinatesDataModule, BaseTimeseriesDataModule):
    """
    DataModule for atomistic trajectory sequence prediction tasks.

    Inherits atomistic trajectory reading and topology helpers from
    :class:`~collective_encoder.datamodules.coordinates.CoordinatesDataModule`
    and time-series windowing/horizon methods from
    :class:`~surrogate_dynamics.datamodules.timeseries.base.BaseTimeseriesDataModule`.

    Loads sequences as chunks of consecutive frames from a molecular trajectory
    by injecting a ``CHUNK`` processor into the underlying trajectory datareader
    (e.g., ``COMPRESSED_TRAJECTORY``). Each dataset item in ``ATOMISTIC_DARTS``
    represents one complete sequence of ``sequence_length`` consecutive frames,
    so each DataLoader batch contains ``batch_size`` sequences.

    To guarantee zero frame leakage across train, validation, test, and predict
    splits when overlapping windows are used (``stride < sequence_length``), a
    purge gap of at least ``sequence_length - 1`` raw frames is enforced between
    consecutive disjoint splits.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Supports all :class:`CoordinatesDataModule`
        and :class:`BaseTimeseriesDataModule` arguments plus:
        - ``sequence_length`` (int, optional): Total number of frames per sequence.
        - ``input_chunk_length`` / ``context_length`` (int, optional): Number of frames used as input.
        - ``output_chunk_length`` / ``prediction_length`` (int, optional): Number of frames used as output.
        - ``n_seq_per_sample`` (int, default 1): Number of output chunks per sequence.
          When ``input_chunk_length`` and ``output_chunk_length`` are given,
          ``sequence_length = input_chunk_length + output_chunk_length * n_seq_per_sample``.
    kwargs : dict
        Additional keyword arguments forwarded to :class:`CoordinatesDataModule`.
    """

    _IDENTIFIER = "ATOMISTIC_TRAJECTORY"
    _REQUIRED_ARGS = CoordinatesDataModule._REQUIRED_ARGS.copy()
    _OPTIONAL_ARGS = {
        **BaseTimeseriesDataModule._OPTIONAL_ARGS,
        **CoordinatesDataModule._OPTIONAL_ARGS,
    }

    _COMPATIBLE_DATASETS = ["ATOMISTIC_DARTS"]

    def get_context_length(self) -> Optional[int]:
        """
        Return the input context window length for this DataModule.

        Returns
        -------
        int or None
            Context window length, or ``None`` if not configured.
        """
        return self._resolve_context_length()

    def get_prediction_length(self) -> Optional[int]:
        """
        Return the forecast prediction horizon length for this DataModule.

        Returns
        -------
        int or None
            Prediction horizon length, or ``None`` if not configured.
        """
        return self._resolve_prediction_length()

    def _get_chunk_lengths_for_reader(self, dr: Any) -> Tuple[int, int]:
        """
        Return ``(raw_chunk_len, effective_chunk_len)`` for a trajectory datareader.

        Accounts for ``CHUNK`` and ``COARSE_GRAIN`` processors using
        ``math.ceil(raw_chunk_len / cg_window)`` to match
        :class:`~collective_encoder.datareaders.processors.coarse_grain.CoarseGrainProcessor`.

        Parameters
        ----------
        dr : Any
            Trajectory datareader instance (or ``None``).

        Returns
        -------
        tuple of (int, int)
            ``(raw_chunk_len, effective_chunk_len)`` before and after coarse-graining.
        """
        raw_len = max(1, int(getattr(self, "sequence_length", 1) or 1))
        cg_window = 1
        if dr is not None and hasattr(dr, "get_processors"):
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
                        cg_window *= max(1, int(cg))
        eff_len = max(1, math.ceil(raw_len / cg_window))
        return raw_len, eff_len

    def _get_complete_chunk_slices_for_reader(
        self,
        dr: Any,
        split_idx: int,
        n_frames: int,
        reader_label: str = "",
    ) -> List[Tuple[int, int]]:
        """
        Return ``(start, end)`` index slices for every complete, uncorrupted chunk
        produced by ``dr`` for ``split_idx``.

        Respects ``COARSE_GRAIN`` effective chunk lengths and drops incomplete
        chunks when individual frames were skipped or filtered (including when
        both ``COARSE_GRAIN`` and ``FILTER`` are active) so subsequent chunks
        never drift across sequence boundaries.

        Parameters
        ----------
        dr : Any
            Trajectory datareader instance.
        split_idx : int
            Zero-based split index (0=train, 1=val, 2=test, 3=predict).
        n_frames : int
            Total number of surviving frames read for this split.
        reader_label : str, optional
            Human-readable prefix for warning messages (e.g., ``"species 0"``).

        Returns
        -------
        list of tuple of (int, int)
            Contiguous ``(start, end)`` slices of length ``eff_len`` each.
        """
        _, eff_len = self._get_chunk_lengths_for_reader(dr)
        if n_frames < eff_len:
            if n_frames > 0:
                tag = f" for {reader_label}" if reader_label else ""
                self.log_warn(
                    f"Dropping incomplete split {split_idx}{tag} "
                    f"(retained {n_frames}/{eff_len} frames after filtering/skipping).",
                    once=True,
                )
            return []

        split_positions = getattr(dr, "last_split_frame_positions", None)
        if (
            split_positions is not None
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
                    chunk_id = int(pos_arr[idx]) // eff_len
                    j = idx + 1
                    while j < n_frames and int(pos_arr[j]) // eff_len == chunk_id:
                        j += 1
                    if j - idx == eff_len:
                        slices.append((idx, j))
                    else:
                        tag = f" for {reader_label}" if reader_label else ""
                        self.log_warn(
                            f"Dropping incomplete chunk {chunk_id}{tag} "
                            f"(retained {j - idx}/{eff_len} frames after filtering/skipping).",
                            once=True,
                        )
                    idx = j
                return slices

        if n_frames % eff_len != 0:
            tag = f"{reader_label} " if reader_label else ""
            self.log_warn(
                f"{tag}split {split_idx} has {n_frames} frames, which is not "
                f"divisible by effective chunk length {eff_len}; truncating trailing "
                f"{n_frames % eff_len} frame(s)."
            )
        n_chunks = n_frames // eff_len
        return [(c * eff_len, (c + 1) * eff_len) for c in range(n_chunks)]

    @staticmethod
    def _slice_split_labels(
        split_labels: Any, keep_indices: List[int], n_frames: int
    ) -> Any:
        """
        Subset per-frame split labels to ``keep_indices``, preserving container type.

        Parameters
        ----------
        split_labels : Any
            Split labels returned by ``datareader.read`` (dict, tensor, ndarray,
            list, or ``None``).
        keep_indices : list of int
            Surviving frame indices belonging to complete chunks.
        n_frames : int
            Original number of frames in the split before dropping incomplete chunks.

        Returns
        -------
        Any
            Filtered labels with the same structure as ``split_labels``.
        """
        if split_labels is None:
            return None
        if isinstance(split_labels, dict):
            out: Dict[str, Any] = {}
            for k, v in split_labels.items():
                if isinstance(v, torch.Tensor):
                    out[k] = (
                        v[torch.as_tensor(keep_indices, dtype=torch.long)]
                        if keep_indices
                        else v[:0]
                    )
                elif isinstance(v, np.ndarray):
                    out[k] = v[keep_indices] if keep_indices else v[:0]
                elif isinstance(v, list) and len(v) == n_frames:
                    out[k] = [v[idx] for idx in keep_indices]
                else:
                    out[k] = v
            return out
        if isinstance(split_labels, torch.Tensor):
            return (
                split_labels[torch.as_tensor(keep_indices, dtype=torch.long)]
                if keep_indices
                else split_labels[:0]
            )
        if isinstance(split_labels, np.ndarray):
            return split_labels[keep_indices] if keep_indices else split_labels[:0]
        if isinstance(split_labels, list):
            if len(split_labels) == n_frames:
                return [split_labels[idx] for idx in keep_indices]
            return split_labels
        return split_labels

    @staticmethod
    def _detect_cg_window(processors: List[Dict[str, Any]]) -> int:
        """
        Compute the combined coarse-graining window factor from ``COARSE_GRAIN``
        processor specifications in ``processors``.

        Parameters
        ----------
        processors : list of dict
            Processor specification dictionaries containing ``"type"`` and ``"args"``.

        Returns
        -------
        int
            Product of ``cg_window`` values across all ``COARSE_GRAIN``
            processors (``1`` when none are present).

        Raises
        ------
        ValueError
            If a ``COARSE_GRAIN`` processor specifies ``cg_window < 1``.
        """
        cg_window = 1
        for proc in processors:
            if str(proc.get("type", "")).upper() == "COARSE_GRAIN":
                raw_cg = (proc.get("args") or {}).get("cg_window", 1)
                if raw_cg is not None:
                    cg_val = int(raw_cg)
                    if cg_val < 1:
                        raise ValueError(
                            f"'cg_window' in COARSE_GRAIN processor must be >= 1, got {raw_cg!r}."
                        )
                    cg_window *= cg_val
        return cg_window

    def _get_chunk_frame_span(self) -> int:
        """
        Return the number of raw trajectory frames spanned by each chunk start index.

        Returns
        -------
        int
            Chunk span in raw frames (at least ``1``).
        """
        raw_len, _ = self._get_chunk_lengths_for_reader(getattr(self, "datareader", None))
        return raw_len

    def _calculate_non_leaking_split_indices(
        self, shuffle_within_split: bool
    ) -> None:
        """
        Partition ``self._index_pool`` into disjoint train/val/test/predict
        start-index splits with a purge gap of at least ``chunk_span - 1`` raw
        frames between consecutive active splits to prevent frame leakage.

        Parameters
        ----------
        shuffle_within_split : bool
            If ``True``, shuffle the start indices within each disjoint split
            after partitioning.
        """
        chunk_span = self._get_chunk_frame_span()
        stride = int(getattr(self, "stride", 1) or 1)
        purge_steps = max(0, math.ceil(chunk_span / stride) - 1)

        disjoint_splits = [
            ("train", int(self.train_size)),
            ("val", int(self.validation_size)),
        ]
        if not self.test_full_dataset:
            disjoint_splits.append(("test", int(self.test_size)))
        disjoint_splits.append(("predict", int(self.predict_size)))

        active_splits = [name for name, sz in disjoint_splits if sz > 0]
        n_gaps = max(0, len(active_splits) - 1)

        if shuffle_within_split and (purge_steps == 0 or n_gaps == 0):
            super()._calculate_random_indices()
            return

        if shuffle_within_split and purge_steps > 0 and n_gaps > 0:
            self.log_warn(
                f"sequential=False with stride={stride} < sequence_length={chunk_span} "
                f"would leak overlapping frames across splits; partitioning into disjoint "
                f"chronological split blocks separated by a purge gap of {purge_steps} "
                f"start indices (>= {chunk_span - 1} raw frames) and shuffling within each split."
            )

        pool = self._index_pool
        total_requested = sum(sz for _, sz in disjoint_splits)
        total_required = total_requested + n_gaps * purge_steps
        if len(pool) < total_required:
            self.raise_error(
                f"Not enough available chunk start indices ({len(pool)}) for leakage-free "
                f"splitting with sequence_length={chunk_span}, stride={stride} "
                f"(requires {total_requested} split chunks + {n_gaps} purge gap(s) of "
                f"{purge_steps} start indices = {total_required} total; "
                f"train={self.train_size}, val={self.validation_size}, "
                f"test={0 if self.test_full_dataset else self.test_size}, "
                f"predict={self.predict_size}).",
                ValueError,
            )

        start = random.randint(0, len(pool) - total_required)
        cursor = start
        placed_any = False
        assigned: Dict[str, np.ndarray] = {}

        for name, sz in disjoint_splits:
            if sz <= 0:
                assigned[name] = np.array([], dtype=int)
                continue
            if placed_any:
                cursor += purge_steps
            split_arr = pool[cursor : cursor + sz].copy()
            if shuffle_within_split:
                split_list = split_arr.tolist()
                random.shuffle(split_list)
                split_arr = np.array(split_list, dtype=int)
            assigned[name] = split_arr
            cursor += sz
            placed_any = True

        self.train_indices = assigned["train"]
        self.val_indices = assigned["val"]
        self.test_indices = (
            pool.copy() if self.test_full_dataset else assigned["test"]
        )
        self.predict_indices = assigned["predict"]

        for label_name, arr in (
            ("Train", self.train_indices),
            ("Validation", self.val_indices),
            ("Test", self.test_indices),
            ("Predict", self.predict_indices),
        ):
            if len(arr) > 0:
                self.log_info(
                    f"{label_name} indices ({len(arr)}): "
                    f"min={int(np.min(arr))} - max={int(np.max(arr))}"
                )

    def _calculate_sequential_indices(self) -> None:
        """Calculate chronological split indices with frame-leakage purge gaps."""
        self._calculate_non_leaking_split_indices(shuffle_within_split=False)

    def _calculate_random_indices(self) -> None:
        """Calculate leakage-free shuffled split indices."""
        self._calculate_non_leaking_split_indices(shuffle_within_split=True)

    def _inject_chunk_processor(self) -> None:
        """
        Ensure ``self.datareader_args['processors']`` includes a sequence-expanding
        ``CHUNK`` processor configured for ``self.sequence_length`` (scaled by
        ``cg_window`` when ``COARSE_GRAIN`` is present).
        """
        self.datareader_args = (self.datareader_args or {}).copy()
        raw_processors = self.datareader_args.get("processors") or []
        processors: List[Dict[str, Any]] = [
            {
                "type": p["type"],
                "args": dict(p.get("args") or {}),
            }
            for p in raw_processors
        ]

        cg_window = self._detect_cg_window(processors)
        required_raw_chunk_len = int(self.sequence_length) * cg_window

        injected = False
        for proc in processors:
            if str(proc.get("type", "")).upper() == "CHUNK":
                existing_len = proc["args"].get("chunk_length")
                if existing_len is None:
                    existing_len = proc["args"].get("sequence_length")
                if (
                    existing_len is not None
                    and int(existing_len) != required_raw_chunk_len
                ):
                    self.raise_error(
                        f"Processor 'CHUNK' has chunk_length={existing_len}, "
                        f"which conflicts with required raw chunk length "
                        f"{required_raw_chunk_len} "
                        f"(sequence_length={self.sequence_length}, "
                        f"cg_window={cg_window})."
                    )
                proc["args"]["chunk_length"] = required_raw_chunk_len
                injected = True
                break

        if not injected:
            processors.insert(
                0,
                {
                    "type": "CHUNK",
                    "args": {"chunk_length": required_raw_chunk_len},
                },
            )

        self.datareader_args["processors"] = processors

    def _initialize_datareader(self) -> None:
        """
        Resolve ``sequence_length``, inject the ``Chunk`` processor into
        ``datareader_args['processors']``, and initialize the trajectory reader.
        """
        self._resolve_sequence_length(inject_into_datareader=False)
        self._inject_chunk_processor()
        super()._initialize_datareader()

    def _filter_incomplete_chunks_from_splits(
        self, trajs: Any, labels: Any
    ) -> Tuple[List[Any], List[Any]]:
        """
        Drop incomplete chunks from every split returned by ``self.datareader.read``
        (e.g., when ``FilterProcessor`` or frame read errors drop individual frames)
        so every split passed to ``AtomisticDarts`` contains only intact sequences.
        """
        dr = self.datareader
        filtered_trajs = list(trajs)
        filtered_labels = list(labels)
        split_positions = getattr(dr, "last_split_frame_positions", None)
        split_segments = getattr(dr, "last_split_segment_ids", None)

        for split_idx in range(len(filtered_trajs)):
            split_structs = filtered_trajs[split_idx]
            n_frames = len(split_structs)
            if n_frames == 0:
                continue
            slices = self._get_complete_chunk_slices_for_reader(
                dr, split_idx, n_frames
            )
            keep_indices = [idx for s, e in slices for idx in range(s, e)]
            if len(keep_indices) == n_frames and keep_indices == list(range(n_frames)):
                continue

            filtered_trajs[split_idx] = [split_structs[idx] for idx in keep_indices]
            filtered_labels[split_idx] = self._slice_split_labels(
                filtered_labels[split_idx], keep_indices, n_frames
            )
            if (
                split_positions is not None
                and split_idx < len(split_positions)
                and len(split_positions[split_idx]) == n_frames
            ):
                pos_arr = np.asarray(split_positions[split_idx], dtype=int)
                split_positions[split_idx] = pos_arr[keep_indices]
            if (
                split_segments is not None
                and split_idx < len(split_segments)
                and len(split_segments[split_idx]) == n_frames
            ):
                seg_arr = np.asarray(split_segments[split_idx], dtype=int)
                split_segments[split_idx] = seg_arr[keep_indices]

        return filtered_trajs, filtered_labels

    def _create_datasets(self) -> None:
        """
        Create split datasets while dropping incomplete chunks and deduplicating
        shared embedding models.
        """
        dr = getattr(self, "datareader", None)
        if dr is not None and hasattr(dr, "read"):
            had_inst_read = "read" in dr.__dict__
            orig_read = dr.read

            def _filtered_read(*args: Any, **kwargs: Any) -> Tuple[List[Any], List[Any]]:
                raw_trajs, raw_labels = orig_read(*args, **kwargs)
                return self._filter_incomplete_chunks_from_splits(raw_trajs, raw_labels)

            dr.read = _filtered_read
            try:
                super()._create_datasets()
            finally:
                if had_inst_read:
                    dr.read = orig_read
                else:
                    dr.__dict__.pop("read", None)
        else:
            super()._create_datasets()
        self._deduplicate_embedding_models()
