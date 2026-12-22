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
    _COMPATIBLE_DATASETS = ["ATOMISTIC_DARTS", "BONDGRAPH"]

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
            if proc["type"] == "CHUNK":
                existing_len = proc["args"].get("chunk_length")
                if existing_len is None:
                    existing_len = proc["args"].get("sequence_length")
                if existing_len is not None and existing_len != self.sequence_length:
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
        seq_len = getattr(self, "sequence_length", 1) or 1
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

                n_chunks = len(dr_structs) // seq_len
                for c in range(n_chunks):
                    c_start = c * seq_len
                    c_end = (c + 1) * seq_len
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

            n_chunks = len(dr_structs) // seq_len
            for c in range(n_chunks):
                c_start = c * seq_len
                c_end = (c + 1) * seq_len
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
