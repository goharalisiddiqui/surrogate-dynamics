import warnings
from typing import Any, Dict, List, Optional

import torch
from collective_encoder.datamodules.coordinates import CoordinatesDataModule
from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule

warnings.filterwarnings("ignore")


class AtomisticTrajectoryDataModule(CoordinatesDataModule, BaseTimeseriesDataModule):
    """
    DataModule for atomistic trajectory sequence prediction tasks.

    Inherits atomistic trajectory reading and topology helpers from
    :class:`~collective_encoder.datamodules.coordinates.CoordinatesDataModule`
    and time-series windowing/horizon methods from
    :class:`~surrogate_dynamics.datamodules.timeseries.base.BaseTimeseriesDataModule`.

    Loads sequences as chunks of consecutive frames from a molecular trajectory
    by injecting a ``Chunk`` processor into the underlying trajectory datareader
    (e.g., ``COMPRESSED_TRAJECTORY``), and scales dataloader batch sizes by
    ``sequence_length`` so each batch contains ``batch_size`` complete sequences
    of consecutive frames.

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

    def _inject_chunk_processor(self) -> None:
        """
        Ensure ``self.datareader_args['processors']`` includes a sequence-expanding
        processor configured with ``self.sequence_length``.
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

        injected = False
        for proc in processors:
            if proc["type"] in ("CHUNK", "COARSE_GRAIN"):
                existing_len = proc["args"].get("sequence_length")
                if existing_len is not None and existing_len != self.sequence_length:
                    self.raise_error(
                        f"Processor '{proc['type']}' has sequence_length={existing_len}, "
                        f"which conflicts with DataModule sequence_length={self.sequence_length}."
                    )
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

        self.datareader_args["processors"] = processors

    def _initialize_datareader(self) -> None:
        """
        Resolve ``sequence_length``, inject the ``Chunk`` processor into
        ``datareader_args['processors']``, and initialize the trajectory reader.
        """
        self._resolve_sequence_length(inject_into_datareader=False)
        self._inject_chunk_processor()
        super()._initialize_datareader()

    def _validate_traj_length(
        self,
        traj: List[Any],
        expected_length: int,
        failed_indices: List[int] = None,
        split_name: str = "",
    ) -> None:
        """
        Validate that the read trajectory split contains ``expected_length * sequence_length`` frames.
        """
        super()._validate_traj_length(
            traj=traj,
            expected_length=expected_length * self.sequence_length,
            failed_indices=failed_indices,
            split_name=split_name,
        )
