import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from collective_encoder.datamodules.coordinates_hetro import (
    HeterogeneousCoordinatesDataModule,
)
from surrogate_dynamics.datamodules.atomistic_trajectory import (
    AtomisticTrajectoryDataModule,
)

warnings.filterwarnings("ignore")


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

    def _inject_chunk_processor_to_config(self, dr_cfg: Dict[str, Any]) -> None:
        """
        Ensure the datareader configuration contains a ``CHUNK`` processor
        matching ``self.sequence_length``.

        Parameters
        ----------
        dr_cfg : dict
            Datareader configuration dictionary.
        """
        dr_args = dr_cfg.setdefault("datareader_args", {})
        raw_processors = dr_args.get("processors") or []
        processors: List[Dict[str, Any]] = [
            {"type": p["type"], "args": dict(p.get("args") or {})}
            for p in raw_processors
        ]

        injected = False
        for proc in processors:
            if proc["type"] in ("CHUNK", "COARSE_GRAIN"):
                existing_len = proc["args"].get("sequence_length") or proc["args"].get(
                    "chunk_length"
                )
                if existing_len is not None and existing_len != self.sequence_length:
                    self.raise_error(
                        f"Processor '{proc['type']}' has sequence_length={existing_len}, "
                        f"which conflicts with DataModule sequence_length={self.sequence_length}."
                    )
                proc["args"]["chunk_length"] = self.sequence_length
                proc["args"]["sequence_length"] = self.sequence_length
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

    def _initialize_datareaders(self) -> None:
        """
        Resolve ``sequence_length``, inject ``CHUNK`` processors into each datareader,
        and initialize all datareaders.
        """
        self._resolve_sequence_length(inject_into_datareader=False)

        raw_readers = getattr(self, "datareaders_configs", None)
        if raw_readers is None:
            raw_readers = self.args.get("datareaders", [])
        self.datareaders_configs = raw_readers

        for dr_cfg in self.datareaders_configs:
            if isinstance(dr_cfg, dict):
                self._inject_chunk_processor_to_config(dr_cfg)

        super()._initialize_datareaders()

    def _combine_split(
        self,
        structures_per_dr: List[List[Any]],
        labels_per_dr: List[List[np.ndarray]],
        split_idx: int,
    ) -> Tuple[List[Any], List[np.ndarray]]:
        """
        Combine sequence chunks across species while strictly preserving intra-chunk frame contiguity.

        Parameters
        ----------
        structures_per_dr : list of list of ase.Atoms
            Per-datareader structures for each split.
        labels_per_dr : list of list of numpy.ndarray
            Per-datareader aligned labels for each split.
        split_idx : int
            Split index (0=train, 1=val, 2=test, 3=predict).

        Returns
        -------
        tuple of (list of ase.Atoms, list of numpy.ndarray)
            Combined multi-species structures and aligned labels with intact sequence chunks.
        """
        seq_len = getattr(self, "sequence_length", 1) or 1
        chunked_structures: List[List[Any]] = []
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
        flat_labels = [l for chunk in chunked_labels for l in chunk]
        return flat_structures, flat_labels


# Support both spellings
HetrogenousAtomisticTrajectoryDataModule = HeterogeneousAtomisticTrajectoryDataModule
