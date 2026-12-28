import random
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
from collective_encoder.common.registry import get_module
from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.datasets.resolver import get_dataset_cls_dl


class BaseTimeseriesDataModule(BaseDataModule, ABC):
    """
    Abstract base class for all time-series DataModules in ``surrogate_dynamics``.

    Defines the interface for querying sequence, context, and prediction horizon
    lengths (`get_context_length`, `get_prediction_length`, `get_sequence_length`)
    and provides shared chunk/sequence length resolution logic.
    """

    _OPTIONAL_ARGS = BaseDataModule._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update(
        {
            "sequence_length": None,
            "input_chunk_length": None,
            "output_chunk_length": None,
            "context_length": None,
            "prediction_length": None,
            "n_seq_per_sample": 1,
        }
    )

    @abstractmethod
    def get_context_length(self) -> Optional[int]:
        """
        Return the input context window length configured for this DataModule.

        Returns
        -------
        int or None
            Context window length, or ``None`` if not configured.
        """
        pass

    @abstractmethod
    def get_prediction_length(self) -> Optional[int]:
        """
        Return the forecast prediction horizon length configured for this DataModule.

        Returns
        -------
        int or None
            Prediction horizon length, or ``None`` if not configured.
        """
        pass

    def get_sequence_length(self) -> Optional[int]:
        """
        Return the total sequence length per sample.

        Returns
        -------
        int or None
            Total sequence length.
        """
        seq_len = getattr(self, "sequence_length", None)
        if seq_len is not None:
            return int(seq_len)
        ctx = self.get_context_length()
        pred = self.get_prediction_length()
        if ctx is not None and pred is not None:
            n_seq = int(getattr(self, "n_seq_per_sample", 1) or 1)
            return int(ctx) + int(pred) * n_seq
        return None

    def _resolve_context_length(self) -> Optional[int]:
        """
        Resolve the context window length from DataModule attributes, ``dataset_args``,
        or the active dataset instance.

        Returns
        -------
        int or None
            Resolved context window length.
        """
        for attr in ("context_length", "input_chunk_length"):
            val = getattr(self, attr, None)
            if val is not None:
                return int(val)

        ds_args = getattr(self, "dataset_args", None) or {}
        for key in ("context_length", "input_chunk_length"):
            if ds_args.get(key) is not None:
                return int(ds_args[key])

        try:
            ds = self.get_any_dataset()
        except Exception:
            ds = None
        if ds is not None:
            for attr in ("context_length", "input_chunk_length"):
                val = getattr(ds, attr, None)
                if val is not None:
                    return int(val)
        return None

    def _resolve_prediction_length(self) -> Optional[int]:
        """
        Resolve the prediction horizon length from DataModule attributes, ``dataset_args``,
        or the active dataset instance.

        Returns
        -------
        int or None
            Resolved prediction horizon length.
        """
        for attr in ("prediction_length", "output_chunk_length"):
            val = getattr(self, attr, None)
            if val is not None:
                return int(val)

        ds_args = getattr(self, "dataset_args", None) or {}
        for key in ("prediction_length", "output_chunk_length"):
            if ds_args.get(key) is not None:
                return int(ds_args[key])

        try:
            ds = self.get_any_dataset()
        except Exception:
            ds = None
        if ds is not None:
            for attr in ("prediction_length", "output_chunk_length"):
                val = getattr(ds, attr, None)
                if val is not None:
                    return int(val)
        return None

    def _resolve_sequence_length(
        self, inject_into_datareader: bool = True
    ) -> None:
        """
        Determine ``self.sequence_length`` from either ``sequence_length`` or
        ``input_chunk_length + output_chunk_length * n_seq_per_sample`` (or
        ``context_length`` / ``prediction_length`` aliases in DataModule or
        ``dataset_args``), and propagate chunk/sequence lengths into
        ``self.datareader_args`` and ``self.dataset_args``.

        Parameters
        ----------
        inject_into_datareader : bool, default True
            Whether to set ``self.datareader_args["sequence_length"] = self.sequence_length``.
        """
        if getattr(self, "datareader_args", None) is None:
            self.datareader_args = {}
        else:
            self.datareader_args = self.datareader_args.copy()

        if getattr(self, "dataset_args", None) is None:
            self.dataset_args = {}
        else:
            self.dataset_args = self.dataset_args.copy()

        if getattr(self, "input_chunk_length", None) is None:
            if getattr(self, "context_length", None) is not None:
                self.input_chunk_length = self.context_length
            elif self.dataset_args.get("context_length") is not None:
                self.input_chunk_length = self.dataset_args["context_length"]
            elif self.dataset_args.get("input_chunk_length") is not None:
                self.input_chunk_length = self.dataset_args["input_chunk_length"]

        if getattr(self, "output_chunk_length", None) is None:
            if getattr(self, "prediction_length", None) is not None:
                self.output_chunk_length = self.prediction_length
            elif self.dataset_args.get("prediction_length") is not None:
                self.output_chunk_length = self.dataset_args["prediction_length"]
            elif self.dataset_args.get("output_chunk_length") is not None:
                self.output_chunk_length = self.dataset_args["output_chunk_length"]

        if getattr(self, "input_chunk_length", None) is not None:
            self.context_length = self.input_chunk_length
        if getattr(self, "output_chunk_length", None) is not None:
            self.prediction_length = self.output_chunk_length

        n_seq = int(getattr(self, "n_seq_per_sample", 1) or 1)
        if n_seq < 1:
            self.raise_error(
                f"'n_seq_per_sample' must be a positive integer >= 1, got {n_seq}."
            )
        has_chunks = (
            getattr(self, "input_chunk_length", None) is not None
            and getattr(self, "output_chunk_length", None) is not None
        )
        if has_chunks:
            self.chunk_length = (
                int(self.input_chunk_length) + int(self.output_chunk_length)
            )
            computed_seq_len = (
                int(self.input_chunk_length)
                + int(self.output_chunk_length) * n_seq
            )
            if (
                getattr(self, "sequence_length", None) is not None
                and int(self.sequence_length) != computed_seq_len
            ):
                self.raise_error(
                    f"Conflicting sequence_length ({self.sequence_length}) and chunk settings "
                    f"(input_chunk_length={self.input_chunk_length}, "
                    f"output_chunk_length={self.output_chunk_length}, "
                    f"n_seq_per_sample={n_seq} -> {computed_seq_len})."
                )
            self.sequence_length = computed_seq_len
        elif getattr(self, "sequence_length", None) is None:
            if "sequence_length" in self.datareader_args:
                self.sequence_length = self.datareader_args["sequence_length"]
            else:
                self.raise_error(
                    "Either 'sequence_length' or both 'input_chunk_length' ('context_length') and "
                    "'output_chunk_length' ('prediction_length') must be provided."
                )

        if inject_into_datareader:
            self.datareader_args["sequence_length"] = self.sequence_length

        if getattr(self, "dataset_type", None) in (
            "DARTS_TIMESERIES",
            "ATOMISTIC_DARTS",
        ):
            self.dataset_args.setdefault("sequence_length", self.sequence_length)
            self.dataset_args.setdefault("n_seq_per_sample", n_seq)
            if getattr(self, "input_chunk_length", None) is not None:
                if (
                    "context_length" not in self.dataset_args
                    and "input_chunk_length" not in self.dataset_args
                ):
                    self.dataset_args["context_length"] = self.input_chunk_length
            if getattr(self, "output_chunk_length", None) is not None:
                if (
                    "prediction_length" not in self.dataset_args
                    and "output_chunk_length" not in self.dataset_args
                ):
                    self.dataset_args["prediction_length"] = self.output_chunk_length

    def _deduplicate_embedding_models(self) -> None:
        """
        Share a single ``embedding_model`` instance across split datasets
        (``train_data``, ``val_data``, ``test_data``, ``predict_data``) when
        they were loaded from the same checkpoint source and floating-point
        dtype so ``datamodule.pth`` serializes encoder weights only once.

        Distinct in-memory encoder instances (without a filesystem source) are
        keyed by object identity ``id(emb)`` and are never collapsed together.
        """
        from surrogate_dynamics.utils import get_model_dtype

        seen_by_key: Dict[Any, Any] = {}
        for attr in ("train_data", "val_data", "test_data", "predict_data"):
            ds = getattr(self, attr, None)
            if ds is None or isinstance(ds, list):
                continue
            emb = getattr(ds, "embedding_model", None)
            if emb is None:
                continue
            src = getattr(ds, "_embedding_layer_source", None)
            if src is not None:
                emb_dtype = get_model_dtype(emb)
                key: Any = ("source", src, emb_dtype)
            else:
                key = ("id", id(emb))
            if key in seen_by_key:
                ds.embedding_model = seen_by_key[key]
            else:
                seen_by_key[key] = emb


class TimeseriesDataModule(BaseTimeseriesDataModule):
    """
    Base PyTorch Lightning DataModule for 3-D time-series data of shape
    ``(n_datapoints, sequence_length, n_features)``.

    Supports configuring ``sequence_length`` either directly or via
    ``input_chunk_length + output_chunk_length * n_seq_per_sample`` (matching
    :class:`~surrogate_dynamics.datamodules.sequence.SequenceDataModule`), and
    automatically forwards ``sequence_length`` into ``datareader_args``.
    """

    _IDENTIFIER = "TIMESERIES"
    _COMPATIBLE_DATAREADERS = ["GIFT-EVAL", "GIFT-EVAL-PRETRAIN"]
    _COMPATIBLE_DATASETS = ["TIMESERIES", "DARTS_TIMESERIES"]
    _COMPATIBLE_LABELERS = ["DUMMY", "FROM_EXTERNAL", "CONCAT"]

    _REQUIRED_ARGS = BaseTimeseriesDataModule._REQUIRED_ARGS + [
        "datareader_type",
    ]
    _OPTIONAL_ARGS = BaseTimeseriesDataModule._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "dataset_type": "TIMESERIES",
        "datareader_args": None,
        "dataset_args": None,
        "labeler_type": None,
        "labeler_args": None,
        "test_full_dataset": False,
        "max_datapoints": None,
        "non_readability_tolerance": 0.02,
        "data_analysers": None,
    })

    def __init__(
        self,
        args: Dict[str, Any] = None,
        **kwargs,
    ):
        self.save_hyperparameters()
        super().__init__(args, **kwargs)

        if self.datareader_args is None:
            self.datareader_args = {}
        else:
            self.datareader_args = self.datareader_args.copy()
        if self.dataset_args is None:
            self.dataset_args = {}
        else:
            self.dataset_args = self.dataset_args.copy()
        if self.labeler_args is None:
            self.labeler_args = {}
        else:
            self.labeler_args = self.labeler_args.copy()

        self._resolve_sequence_length(inject_into_datareader=True)
        self._initialize_datareader()

        total_frames = self.datareader.get_total_frames()
        if self.max_datapoints is None:
            self.max_datapoints = total_frames
        elif self.max_datapoints > total_frames:
            self.log_warn(
                f"max_datapoints ({self.max_datapoints}) exceeds available datapoints "
                f"({total_frames}) in datareader; clamping to {total_frames}."
            )
            self.max_datapoints = total_frames

        if self.test_size > 0 and self.test_full_dataset:
            self.raise_error("test_size and test_full_dataset are mutually exclusive")

        required_frames = (
            self.train_size
            + self.validation_size
            + self.predict_size
            + (0 if self.test_full_dataset else self.test_size)
        )
        if self.max_datapoints < required_frames:
            raise ValueError(
                f"Not enough datapoints ({self.max_datapoints}) in dataset "
                f"for the requested split sizes (train: {self.train_size}, "
                f"val: {self.validation_size}, test: {self.test_size}, "
                f"predict: {self.predict_size})"
            )

        if self.test_full_dataset:
            self.test_size = self.max_datapoints

        self._create_datasets()
        self._analyze_data()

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

    def _initialize_datareader(self) -> None:
        """
        Instantiate the configured time-series datareader.
        """
        datareader_cls = get_module("datareaders", self.datareader_type)
        args = self.datareader_args.copy()
        if self.max_datapoints is not None:
            args["n_datapoints"] = self.max_datapoints
        if self.non_readability_tolerance is not None:
            args.setdefault(
                "non_readability_tolerance", self.non_readability_tolerance
            )
        self.datareader = datareader_cls(
            args=args,
            **self.get_run_args()
        )
        self.log_info(
            f"Total datapoints in datareader: {self.datareader.get_total_frames()}"
        )

    def _calculate_indices(self) -> None:
        """
        Calculate train, validation, test, and predict indices based on split configuration.
        """
        if self.max_datapoints > self.datareader.get_total_frames():
            raise ValueError(
                f"max_frames ({self.max_datapoints}) exceeds total datapoints in datareader "
                f"({self.datareader.get_total_frames()})"
            )
        self.log_debug("Calculating split indices...")
        required_size = self.train_size + self.validation_size + self.predict_size
        self.log_debug(f"Base required size (train + val + predict): {required_size}")
        if not self.test_full_dataset:
            required_size += self.test_size
        self.log_debug(f"Total required size (including test): {required_size}")

        start = random.randint(0, self.max_datapoints - required_size)
        self.train_indices = np.arange(start, start + self.train_size)
        if len(self.train_indices) > 0:
            self.log_info(
                f"Train indices: {self.train_indices[0]} - {self.train_indices[-1]}"
            )

        val_start = start + self.train_size
        val_end = val_start + self.validation_size
        self.val_indices = np.arange(val_start, val_end)
        if len(self.val_indices) > 0:
            self.log_info(
                f"Validation indices: {self.val_indices[0]} - {self.val_indices[-1]}"
            )

        if self.test_full_dataset:
            self.test_indices = np.arange(self.max_datapoints)
            pred_start = val_end
        else:
            test_end = val_end + self.test_size
            self.test_indices = np.arange(val_end, test_end)
            pred_start = test_end
        if len(self.test_indices) > 0:
            self.log_info(
                f"Test indices: {self.test_indices[0]} - {self.test_indices[-1]}"
            )

        self.predict_indices = np.arange(pred_start, pred_start + self.predict_size)
        if len(self.predict_indices) > 0:
            self.log_info(
                f"Predict indices: {self.predict_indices[0]} - {self.predict_indices[-1]}"
            )

    def _process_split_trajs(
        self, trajs: Tuple[np.ndarray, ...]
    ) -> Tuple[np.ndarray, ...]:
        """
        Hook for subclasses to validate or slice the feature axis (3rd dimension)
        of each split array in ``trajs``.
        """
        return trajs

    def _create_datasets(self) -> None:
        """
        Create train, validation, test, and predict datasets.
        """
        self.log_info("Calculating dataset split indices...")
        self._calculate_indices()
        self.log_info("Dataset split indices calculated.")

        self.log_msg(
            f"Train size: {self.train_size}, "
            f"Validation size: {self.validation_size}, "
            f"Test size: {self.test_size}, "
            f"Predict size: {self.predict_size}"
        )

        self.log_info("Reading time-series data and labels...")
        trajs, labels = self.datareader.read(
            indices=[
                self.train_indices,
                self.val_indices,
                self.test_indices,
                self.predict_indices,
            ],
            labeler_type=self.labeler_type,
            labeler_args=self.labeler_args,
        )
        self.log_info("Finished reading time-series data and labels.")

        trajs = self._process_split_trajs(tuple(trajs))

        dataset_class, dataset_args, self.dl_cls = get_dataset_cls_dl(
            self.dataset_type,
            self.dataset_args,
            self.datareader,
        )

        dps = self.datareader.get_processors()
        for dp in dps:
            dataset_class = dp.get_dataset_wrapper(dataset_class, dataset_args)
            self.log_info(f"Applied processor {dp.__class__.__name__} to dataset class.")


        if self.train_size > 0:
            self.log_info(
                f"Creating training dataset with {len(trajs[0])} datapoints..."
            )
            self.train_data = dataset_class(
                datapoints=trajs[0],
                labels=labels[0],
                args=dataset_args,
                **{**self.run_args, "tag": "train"},
            )
        else:
            self.train_data = []

        if self.validation_size > 0:
            self.log_info(
                f"Creating validation dataset with {len(trajs[1])} datapoints..."
            )
            self.val_data = dataset_class(
                datapoints=trajs[1],
                labels=labels[1],
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": "val"},
            )
        else:
            self.val_data = []

        if self.test_size > 0:
            self.log_info(f"Creating test dataset with {len(trajs[2])} datapoints...")
            self.test_data = dataset_class(
                datapoints=trajs[2],
                labels=labels[2],
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": "test"},
            )
        else:
            self.test_data = []

        if self.predict_size > 0:
            self.log_info(
                f"Creating predict dataset with {len(trajs[3])} datapoints..."
            )
            self.predict_data = dataset_class(
                datapoints=trajs[3],
                labels=labels[3],
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": "predict"},
            )
        else:
            self.predict_data = []

        self.num_frames = (
            len(self.train_data)
            + len(self.val_data)
            + len(self.test_data)
            + len(self.predict_data)
        )
        active_dataset = self.get_any_dataset()
        self.datapoint_shape = active_dataset.get_datapoint_shape()
        self.label_list = self.datareader.get_label_names()

        self.log_msg(
            f"Loaded dataset with {self.num_frames} datapoints -> "
            f"Train: {len(self.train_data)}, "
            f"Validation: {len(self.val_data)}, "
            f"Test: {len(self.test_data)}, "
            f"Predict: {len(self.predict_data)}"
        )
        self.log_msg(f"Datapoint shape: {self.datapoint_shape}")

        self._deduplicate_embedding_models()
        self._check_batch_sizes()
        self.release_reader_memory()
