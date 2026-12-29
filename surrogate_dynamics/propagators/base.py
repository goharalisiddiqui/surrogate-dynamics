import inspect
import sys
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from collective_encoder.common.registry import get_module
from collective_encoder.models.neural_nets.base import CENetBase
from darts.utils.likelihood_models import QuantileRegression
from tqdm import tqdm

from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule
from surrogate_dynamics.likelihoods.resolver import (
    _find_likelihood_class,
    likelihood_resolver,
)


class AutoregressivePropagatorBase(CENetBase, ABC):
    """
    Abstract base class for autoregressive time series propagators.

    Provides a unified autoregressive rollout engine supporting arbitrary rollout
    lengths (``predict_steps``), custom likelihood models with noise injection
    from :mod:`surrogate_dynamics.likelihoods`, and streaming chunks into test
    plotters.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary.
    **kwargs
        Additional runtime keyword arguments forwarded to :class:`CENetBase`.
    """

    _AUTOREGRESSIVE_TYPES = ("autoregressive", "autoregressive_rollout", "rollout")
    _TEACHER_FORCED_TYPES = ("teacher_forced", "teacher-forced", "teacher")
    _SUPPORTS_MULTI_CHUNK: bool = False

    _OPTIONAL_ARGS = CENetBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update(
        {
            "likelihood": None,
            "likelihood_args": None,
            "prediction_type": "autoregressive",
            "predict_steps": None,
            "inference_settings": None,
        }
    )

    def __init__(self, args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        kwargs.pop("map_location", None)
        super().__init__(args=args, **kwargs)
        self._inference_settings = dict(self.inference_settings or {})
        self._rollout_context: Optional[torch.Tensor] = None
        self._in_validation: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name == "losses"
            and isinstance(value, dict)
            and not isinstance(value, torch.nn.ModuleDict)
            and not all(isinstance(v, torch.nn.Module) for v in value.values())
        ):
            modules = self.__dict__.get("_modules")
            if modules is not None and "losses" in modules:
                del modules["losses"]
        super().__setattr__(name, value)

    def _set_propagator_metrics(self, metrics: Dict[str, Any]) -> None:
        """
        Configure ``self.metrics`` and ``self.test_metrics`` for a propagator,
        replacing :class:`CEModelBase`'s default autoencoder ``mae`` metric while
        preserving any user-configured ``extra_test_metrics``.

        Parameters
        ----------
        metrics : dict of str to callable
            Propagator metric mapping (e.g., ``{"mae_prop": self.metric_mae_prop}``).
        """
        self.metrics = dict(metrics)
        extra_names = {
            m["name"]
            for m in (getattr(self, "extra_test_metrics", None) or [])
            if isinstance(m, dict) and "name" in m
        }
        preserved_extras = {
            k: v
            for k, v in getattr(self, "test_metrics", {}).items()
            if k in extra_names
        }
        self.test_metrics = {**self.metrics, **preserved_extras}

    def _validate_prediction_type(self) -> None:
        """
        Validate that ``self.prediction_type`` is a supported forecasting mode
        and normalize it to lowercase.

        Raises
        ------
        ValueError
            If ``self.prediction_type`` is not a recognized autoregressive or
            teacher-forced mode string.
        """
        pred_type = str(self.prediction_type).strip().lower()
        valid = self._AUTOREGRESSIVE_TYPES + self._TEACHER_FORCED_TYPES
        if pred_type not in valid:
            self.raise_error(
                f"Invalid prediction_type='{self.prediction_type}'. "
                f"Expected one of {valid}."
            )
        self.prediction_type = pred_type

    @staticmethod
    def _is_quantile_likelihood_spec(
        likelihood: Union[str, Dict[str, Any], Any],
    ) -> bool:
        """
        Determine whether a likelihood specification resolves to
        :class:`~darts.utils.likelihood_models.QuantileRegression`.

        Parameters
        ----------
        likelihood : str, dict, or object
            Likelihood identifier, specification dictionary, or instance.

        Returns
        -------
        bool
            ``True`` if ``likelihood`` is or resolves to a ``QuantileRegression`` subclass.
        """
        if likelihood is None:
            return False
        if isinstance(likelihood, QuantileRegression):
            return True
        name: Optional[str] = None
        if isinstance(likelihood, str):
            name = likelihood
        elif isinstance(likelihood, dict):
            name = (
                likelihood.get("type")
                or likelihood.get("name")
                or likelihood.get("likelihood")
            )
        if not name:
            return False
        try:
            cls = _find_likelihood_class(str(name))
            return issubclass(cls, QuantileRegression)
        except Exception:
            return False

    def _resolve_future_target(
        self,
        output: torch.Tensor,
        labels: Optional[torch.Tensor],
        meta: Dict[str, Any],
    ) -> torch.Tensor:
        """
        Extract the ground-truth future target tensor matching ``output``'s
        device and dtype.

        Parameters
        ----------
        output : torch.Tensor
            Predicted tensor of shape ``(batch_size, prediction_length, target_dim)``.
        labels : torch.Tensor, optional
            Fallback label tensor.
        meta : dict of str to Any
            Forward metadata dictionary containing ``"future_target"``.

        Returns
        -------
        torch.Tensor
            Ground-truth future target tensor matching ``output``.

        Raises
        ------
        ValueError
            If neither ``meta["future_target"]`` nor matching ``labels`` is available.
        """
        future_target = meta.get("future_target")
        if future_target is not None:
            return future_target.to(device=output.device, dtype=output.dtype)
        if labels is not None and labels.numel() == output.numel():
            return labels.to(device=output.device, dtype=output.dtype).view_as(output)
        self.raise_error(
            f"{type(self).__name__} requires 'future_target' in the input batch or "
            "matching target labels to compute loss and metrics."
        )

    def _get_train_params(self):
        """Return trainable parameters from propagator and any ``nn.Module`` losses."""
        params = list(p for p in self.parameters() if p.requires_grad)
        seen = {id(p) for p in params}
        for loss in getattr(self, "losses", {}).values():
            if hasattr(loss, "parameters"):
                for p in loss.parameters():
                    if p.requires_grad and id(p) not in seen:
                        params.append(p)
                        seen.add(id(p))
        return params

    def _get_param_groups(self):
        """Partition trainable parameters into decayed and no-decay AdamW groups.

        Excludes 1-D parameters, biases, normalization layers, and
        :class:`torch.nn.Embedding` weights from weight decay, and safely
        handles bound-method loss entries (which do not expose ``.parameters()``).
        """
        decay_params = []
        no_decay_params = []
        seen = set()

        no_decay_param_ids = {
            id(p)
            for mod in self.modules()
            if isinstance(mod, torch.nn.Embedding)
            for p in mod.parameters(recurse=False)
        }

        def _classify(name: str, param: torch.nn.Parameter) -> None:
            if not param.requires_grad or id(param) in seen:
                return
            seen.add(id(param))
            if (
                id(param) in no_decay_param_ids
                or param.ndim < 2
                or name.endswith(".bias")
                or "norm" in name.lower()
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        for name, param in self.named_parameters():
            _classify(name, param)
        for loss_name, loss in getattr(self, "losses", {}).items():
            if hasattr(loss, "named_parameters"):
                for name, param in loss.named_parameters():
                    _classify(f"{loss_name}.{name}", param)
            elif hasattr(loss, "parameters"):
                for idx, param in enumerate(loss.parameters()):
                    _classify(f"{loss_name}.p{idx}", param)

        groups = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": float(self.weight_decay)})
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return groups or [{"params": self._get_train_params(), "weight_decay": 0.0}]

    def get_latent(self, data: Any) -> torch.Tensor:
        """Return the past-target context representation for a batch."""
        if isinstance(data, dict) and "past_target" in data:
            return data["past_target"]
        if isinstance(data, torch.Tensor):
            return data[:, : self.get_context_length(), :]
        _, latent, _ = self.forward(data)
        return latent

    @abstractmethod
    def get_context_length(self) -> int:
        """
        Return the required input context window length (number of past time steps).

        Returns
        -------
        int
            Input context length.
        """
        pass

    @abstractmethod
    def get_prediction_length(self) -> int:
        """
        Return the forecast horizon length produced per model evaluation step.

        Returns
        -------
        int
            Prediction horizon length.
        """
        pass

    @abstractmethod
    def _rollout_step(self, context: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Execute one autoregressive forecasting step on the context window.

        Parameters
        ----------
        context : torch.Tensor
            Normalized input context window tensor of shape
            ``(batch_size, context_length, target_dim)``.
        **kwargs
            Optional covariate or condition tensors.

        Returns
        -------
        torch.Tensor
            Raw model output for the next prediction horizon.
        """
        pass

    @abstractmethod
    def _default_point_prediction(self, raw: torch.Tensor) -> torch.Tensor:
        """
        Extract the default point prediction from raw model output when no likelihood is active.

        Parameters
        ----------
        raw : torch.Tensor
            Raw model output returned by :meth:`_rollout_step`.

        Returns
        -------
        torch.Tensor
            Point prediction tensor of shape ``(batch_size, prediction_length, target_dim)``.
        """
        pass

    def _sample_next(self, raw: torch.Tensor) -> torch.Tensor:
        """
        Sample the next step from raw output using the active likelihood model
        (forwarding any ``noise_type`` / ``noise_args`` from ``inference_settings``),
        or fall back to :meth:`_default_point_prediction`.

        Parameters
        ----------
        raw : torch.Tensor
            Raw model output returned by :meth:`_rollout_step`.

        Returns
        -------
        torch.Tensor
            Sampled or point prediction tensor of shape
            ``(batch_size, prediction_length, target_dim)``.
        """
        if getattr(self, "likelihood", None) is not None:
            inf = getattr(self, "inference_settings", None) or {}
            noise_type = inf.get("noise_type")
            noise_args = inf.get("noise_args")
            if noise_type is not None or noise_args is not None:
                sig = inspect.signature(self.likelihood.sample)
                params = sig.parameters
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in params.values()
                )
                extra_kwargs: Dict[str, Any] = {}
                if noise_type is not None and (
                    accepts_var_kw or "noise_type" in params
                ):
                    extra_kwargs["noise_type"] = noise_type
                if noise_args is not None and (
                    accepts_var_kw or "noise_args" in params
                ):
                    extra_kwargs["noise_args"] = noise_args
                if extra_kwargs:
                    return self.likelihood.sample(raw, **extra_kwargs)
            return self.likelihood.sample(raw)
        return self._default_point_prediction(raw)

    def set_likelihood(
        self,
        likelihood: Union[str, Dict[str, Any], Any],
        likelihood_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Override or initialize the active likelihood model.

        Parameters
        ----------
        likelihood : str, dict, or object
            Name, configuration dictionary, or instantiated likelihood object.
        likelihood_args : dict, optional
            Arguments forwarded to the likelihood constructor via
            :func:`~surrogate_dynamics.likelihoods.resolver.likelihood_resolver`.
        """
        if isinstance(likelihood, (str, dict)):
            self.likelihood = likelihood_resolver(likelihood, likelihood_args)
        else:
            self.likelihood = likelihood
        self.likelihood_args = likelihood_args

    def set_inference_settings(self, **kwargs) -> None:
        """
        Update runtime inference settings.

        Parameters
        ----------
        **kwargs
            Key-value pairs to merge into ``self.inference_settings``.
        """
        self._inference_settings.update(kwargs)
        self.inference_settings = self._inference_settings

    def _is_autoregressive(self) -> bool:
        """
        Check whether the model is configured for autoregressive evaluation rollout.

        Returns
        -------
        bool
            ``True`` when ``self.prediction_type`` is an autoregressive mode.
        """
        return str(self.prediction_type).strip().lower() in self._AUTOREGRESSIVE_TYPES

    def _resolve_datamodule(self, datamodule: Any = None) -> Any:
        """
        Resolve the active :class:`~collective_encoder.datamodules.base.BaseDataModule`.

        Parameters
        ----------
        datamodule : Any, optional
            Explicit datamodule instance if passed directly.

        Returns
        -------
        Any or None
            Resolved datamodule from ``datamodule``, ``self.trainer.datamodule``,
            or ``self.datamodule``, or ``None`` if unavailable.
        """
        if datamodule is not None:
            return datamodule
        if (
            getattr(self, "_trainer", None) is not None
            and getattr(self.trainer, "datamodule", None) is not None
        ):
            return self.trainer.datamodule
        if getattr(self, "datamodule", None) is not None:
            return self.datamodule
        return None

    def validate_datamodule_lengths(
        self, datamodule: Any = None, stage: str = "train"
    ) -> None:
        """
        Validate that the DataModule is a :class:`BaseTimeseriesDataModule` and
        that its ``context_length`` and ``prediction_length`` are compatible with
        the model for the given ``stage``.

        - For ``stage in ("train", "fit", "test")`` or teacher-forced prediction
          (``not self._is_autoregressive()``), both ``context_length`` and
          ``prediction_length`` must match between the DataModule and the model.
        - For autoregressive prediction (``stage == "predict"`` and
          ``self._is_autoregressive()``), ``prediction_length`` is not checked,
          and ``dm.get_context_length()`` must be at least ``self.get_context_length()``.

        Parameters
        ----------
        datamodule : Any, optional
            Explicit DataModule instance to validate. If ``None``, resolves via
            :meth:`_resolve_datamodule`.
        stage : str, default "train"
            Execution stage (``"train"``, ``"test"``, or ``"predict"``).

        Raises
        ------
        TypeError
            If the resolved DataModule is not an instance of
            :class:`~surrogate_dynamics.datamodules.timeseries.base.BaseTimeseriesDataModule`.
        ValueError
            If the DataModule and model context or prediction lengths are incompatible.
        """
        dm = self._resolve_datamodule(datamodule)
        if dm is None:
            return
        if not isinstance(dm, BaseTimeseriesDataModule):
            self.raise_error(
                f"Expected DataModule to be an instance of BaseTimeseriesDataModule, "
                f"got {type(dm).__name__}.",
                error_type=TypeError,
            )

        dm_context_len = dm.get_context_length()
        dm_pred_len = dm.get_prediction_length()
        model_context_len = int(self.get_context_length())
        model_pred_len = int(self.get_prediction_length())

        is_autoregressive_predict = (
            stage == "predict" and self._is_autoregressive()
        )

        if is_autoregressive_predict:
            if dm_context_len is None or int(dm_context_len) < model_context_len:
                self.raise_error(
                    f"DataModule context_length ({dm_context_len}) must be at least as "
                    f"long as model context_length ({model_context_len}) for "
                    f"autoregressive prediction warmup."
                )
        else:
            if dm_context_len is None or int(dm_context_len) != model_context_len:
                self.raise_error(
                    f"DataModule context_length ({dm_context_len}) does not match "
                    f"model context_length ({model_context_len}) during '{stage}'."
                )
            if dm_pred_len is None or int(dm_pred_len) != model_pred_len:
                self.raise_error(
                    f"DataModule prediction_length ({dm_pred_len}) does not match "
                    f"model prediction_length ({model_pred_len}) during '{stage}'."
                )
            dm_seq_len = (
                dm.get_sequence_length()
                if hasattr(dm, "get_sequence_length")
                else None
            )
            n_seq = int(getattr(dm, "n_seq_per_sample", 1) or 1)
            if dm_seq_len is not None and dm_context_len is not None:
                future_window_length = int(dm_seq_len) - int(dm_context_len)
            else:
                future_window_length = int(dm_pred_len) * n_seq
            if (
                not getattr(self, "_SUPPORTS_MULTI_CHUNK", False)
                and future_window_length != model_pred_len
            ):
                self.raise_error(
                    f"{type(self).__name__} does not support multi-chunk windows "
                    f"(DataModule future_window_length={future_window_length}, "
                    f"n_seq_per_sample={n_seq}, model prediction_length={model_pred_len}) "
                    f"during '{stage}'. Set n_seq_per_sample=1 or use DartsForecastingModel."
                )

    def on_validation_epoch_start(self) -> None:
        """Mark validation stage active and reset autoregressive rollout context."""
        self._in_validation = True
        self._rollout_context = None

    def on_validation_epoch_end(self) -> None:
        """Mark validation stage complete and reset autoregressive rollout context."""
        self._in_validation = False
        self._rollout_context = None

    def _prepare_plot_meta(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """
        Optional hook for subclasses to transform ``meta`` before passing it to
        test plotters (e.g., denormalizing ``future_target`` when ``normIn=True``).

        Parameters
        ----------
        meta : dict of str to Any
            Forward metadata dictionary.

        Returns
        -------
        dict of str to Any
            Metadata dictionary forwarded to test plotters.
        """
        return meta

    def _check_autoregressive_alignment(self) -> None:
        """
        Emit one-time warnings if stateful autoregressive evaluation rollout is
        invoked under multi-GPU distributed evaluation (``world_size > 1``) or
        when the DataModule window stride does not equal ``prediction_length``.
        """
        world_size = 1
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            world_size = max(world_size, int(getattr(trainer, "world_size", 1) or 1))
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            try:
                world_size = max(world_size, int(torch.distributed.get_world_size()))
            except Exception:
                pass
        if world_size > 1:
            self.log_warn(
                "Autoregressive rollout (_forward_autoregressive) maintains stateful "
                "sequential rollout context across batches, which is incompatible with "
                f"multi-GPU distributed evaluation (world_size={world_size}) because "
                "DistributedSampler shards windows across ranks. Evaluate on a single "
                "device or set prediction_type='teacher_forced'.",
                once=True,
            )

        dm = self._resolve_datamodule()
        if dm is None:
            return

        stride: Optional[int] = None
        raw_stride = getattr(dm, "stride", None)
        if raw_stride is not None:
            stride = int(raw_stride)
        else:
            readers = []
            if getattr(dm, "datareader", None) is not None:
                readers.append(dm.datareader)
            if isinstance(getattr(dm, "datareaders", None), (list, tuple)):
                readers.extend(dm.datareaders)
            for reader in readers:
                if not hasattr(reader, "get_processors"):
                    continue
                chunk_stride: Optional[int] = None
                cg_window = 1
                for proc in reader.get_processors():
                    proc_id = str(getattr(proc, "_IDENTIFIER", "")).upper()
                    if proc_id == "CHUNK" and getattr(proc, "stride", None) is not None:
                        chunk_stride = int(proc.stride)
                    elif proc_id == "COARSE_GRAIN":
                        cg_window = max(1, int(getattr(proc, "cg_window", 1) or 1))
                if chunk_stride is not None:
                    stride = max(1, chunk_stride // cg_window)
                    break

        pred_len = int(self.get_prediction_length())
        if stride is not None and stride != pred_len:
            self.log_warn(
                f"Autoregressive rollout steps by prediction_length={pred_len} per "
                f"window, but DataModule window stride is {stride}. Rollout predictions "
                "will not align frame-for-frame with batch future_target/labels; use "
                f"stride={pred_len} with sequential=True or switch to "
                "prediction_type='teacher_forced' / surrogate-dynamics-predict.",
                once=True,
            )

    @staticmethod
    def _resolve_dict_label_slices(
        datamodule: Any,
    ) -> Optional[Dict[str, Tuple[int, int]]]:
        """
        Inspect ``datamodule`` and its datasets for ``dict_label_slices`` metadata
        produced when multi-column dictionary labels (such as ``TOPOLOGY``) are
        flattened into a contiguous per-frame tensor.

        Parameters
        ----------
        datamodule : Any
            DataModule instance or ``None``.

        Returns
        -------
        dict of str to tuple of (int, int) or None
            Mapping from label key to ``(start_col, end_col)`` slice indices, or
            ``None`` if no multi-column dictionary label metadata is present.
        """
        if datamodule is None:
            return None
        candidates = [
            getattr(datamodule, "test_data", None),
            (
                datamodule.get_any_dataset()
                if hasattr(datamodule, "get_any_dataset")
                else None
            ),
            getattr(datamodule, "train_data", None),
            getattr(datamodule, "val_data", None),
            getattr(datamodule, "predict_data", None),
            datamodule,
        ]
        for cand in candidates:
            if cand is None:
                continue
            slices = getattr(cand, "dict_label_slices", None)
            if isinstance(slices, dict) and len(slices) > 0:
                return slices
        return None

    def _reshape_future_labels(
        self,
        labels: Any,
        context_len: int,
        pred_steps: int,
        n_labels: int,
        dict_label_slices: Optional[Dict[str, Tuple[int, int]]] = None,
        total_seq_len: Optional[int] = None,
        preserve_sequence_dim: bool = False,
    ) -> Any:
        """
        Slice and optionally flatten future-horizon labels from sequence-shaped
        tensors or multi-column label dictionaries into frame-level tensors aligned
        with ``(batch_size * pred_steps, ...)`` (or unflattened
        ``(batch_size, pred_steps, ...)`` when ``preserve_sequence_dim=True``)
        predictions.

        When ``dict_label_slices`` is provided (e.g., from :class:`AtomisticDarts`
        with ``TOPOLOGY`` labels) and ``labels`` is a flattened tensor whose per-frame
        width matches the total slice width, unflattens the future-horizon slice back
        into a dictionary ``{key: Tensor}`` so downstream test plotters receive each
        multi-column label entry cleanly.

        Parameters
        ----------
        labels : torch.Tensor, dict, or Any
            Batch labels (either a tensor or a mapping of label names to tensors).
        context_len : int
            Input context window length.
        pred_steps : int
            Number of forecast steps per sequence.
        n_labels : int
            Number of scalar label names (used for flat tensor labels).
        dict_label_slices : dict of str to tuple of (int, int), optional
            Optional per-key column slices for flattened multi-column dictionary
            labels.
        total_seq_len : int, optional
            Full sample sequence length from the DataModule (e.g.,
            ``context_len + prediction_length * n_seq_per_sample``), used when
            flattened labels span more steps than ``context_len + pred_steps``.
        preserve_sequence_dim : bool, default False
            If ``True``, keep the leading ``(batch_size, pred_steps, ...)``
            sequence axes instead of flattening into ``(batch_size * pred_steps, ...)``.

        Returns
        -------
        Any
            Aligned future labels as a tensor or dictionary keyed by label name.
        """
        seq_len = int(context_len + pred_steps)
        full_seq_len = (
            int(total_seq_len)
            if (total_seq_len is not None and int(total_seq_len) >= seq_len)
            else seq_len
        )
        cand_seq_lens: List[int] = []
        for s_len in (full_seq_len, seq_len):
            if s_len > 0 and s_len not in cand_seq_lens:
                cand_seq_lens.append(s_len)

        if isinstance(labels, dict):
            formatted: Dict[Any, Any] = {}
            for key, val in labels.items():
                if not isinstance(val, torch.Tensor):
                    formatted[key] = val
                    continue
                if val.ndim == 3 and val.shape[1] >= seq_len:
                    fut = val[:, context_len:seq_len, :]
                    formatted[key] = (
                        fut if preserve_sequence_dim else fut.reshape(-1, val.shape[-1])
                    )
                elif val.ndim == 3 and pred_steps > 0 and val.shape[1] == pred_steps:
                    formatted[key] = (
                        val if preserve_sequence_dim else val.reshape(-1, val.shape[-1])
                    )
                elif val.ndim == 2:
                    matched = False
                    for cand_seq in cand_seq_lens:
                        if val.shape[1] == cand_seq:
                            fut = val[:, context_len:seq_len]
                            formatted[key] = (
                                fut if preserve_sequence_dim else fut.reshape(-1)
                            )
                            matched = True
                            break
                    if not matched:
                        for cand_seq in cand_seq_lens:
                            if val.shape[1] % cand_seq == 0:
                                width = val.shape[1] // cand_seq
                                fut = val.reshape(val.shape[0], cand_seq, width)[
                                    :, context_len:seq_len, :
                                ]
                                formatted[key] = (
                                    fut
                                    if preserve_sequence_dim
                                    else fut.reshape(-1, width)
                                )
                                matched = True
                                break
                    if not matched:
                        if pred_steps > 0 and val.shape[1] == pred_steps:
                            formatted[key] = (
                                val if preserve_sequence_dim else val.reshape(-1)
                            )
                        elif pred_steps > 0 and val.shape[1] % pred_steps == 0:
                            width = val.shape[1] // pred_steps
                            fut = val.reshape(val.shape[0], pred_steps, width)
                            formatted[key] = (
                                fut
                                if preserve_sequence_dim
                                else fut.reshape(-1, width)
                            )
                        else:
                            formatted[key] = val
                else:
                    formatted[key] = val
            return formatted

        if isinstance(labels, torch.Tensor) and dict_label_slices:
            total_width = max(int(end) for _, end in dict_label_slices.values())
            if total_width > 0:
                batch_size = labels.shape[0]
                fut_3d: Optional[torch.Tensor] = None
                fut_2d: Optional[torch.Tensor] = None
                if (
                    labels.ndim == 3
                    and labels.shape[1] >= seq_len
                    and labels.shape[-1] == total_width
                ):
                    fut_3d = labels[:, context_len:seq_len, :]
                elif (
                    labels.ndim == 3
                    and pred_steps > 0
                    and labels.shape[1] == pred_steps
                    and labels.shape[-1] == total_width
                ):
                    fut_3d = labels
                elif labels.ndim == 2:
                    for cand_seq in cand_seq_lens:
                        if labels.shape[1] == cand_seq * total_width:
                            labels_3d = labels.reshape(
                                batch_size, cand_seq, total_width
                            )
                            fut_3d = labels_3d[:, context_len:seq_len, :]
                            break
                    if fut_3d is None:
                        if (
                            pred_steps > 0
                            and labels.shape[1] == pred_steps * total_width
                        ):
                            fut_3d = labels.reshape(
                                batch_size, pred_steps, total_width
                            )
                        elif labels.shape[1] == total_width:
                            fut_2d = labels

                if fut_3d is not None:
                    unflattened: Dict[str, torch.Tensor] = {}
                    if preserve_sequence_dim:
                        for key, (start, end) in dict_label_slices.items():
                            s_idx, e_idx = int(start), int(end)
                            if e_idx - s_idx == 1:
                                unflattened[str(key)] = fut_3d[:, :, s_idx]
                            else:
                                unflattened[str(key)] = fut_3d[:, :, s_idx:e_idx]
                    else:
                        fut_flat = fut_3d.reshape(-1, total_width)
                        for key, (start, end) in dict_label_slices.items():
                            s_idx, e_idx = int(start), int(end)
                            if e_idx - s_idx == 1:
                                unflattened[str(key)] = fut_flat[:, s_idx]
                            else:
                                unflattened[str(key)] = fut_flat[:, s_idx:e_idx]
                    return unflattened

                if fut_2d is not None:
                    unflattened = {}
                    for key, (start, end) in dict_label_slices.items():
                        s_idx, e_idx = int(start), int(end)
                        if e_idx - s_idx == 1:
                            unflattened[str(key)] = fut_2d[:, s_idx]
                        else:
                            unflattened[str(key)] = fut_2d[:, s_idx:e_idx]
                    return unflattened

        if isinstance(labels, torch.Tensor) and n_labels > 0:
            batch_size = labels.shape[0]
            if labels.ndim == 3 and labels.shape[1] >= seq_len:
                future_labels = labels[:, context_len:seq_len, :]
                return (
                    future_labels
                    if preserve_sequence_dim
                    else future_labels.reshape(-1, future_labels.shape[-1])
                )
            if labels.ndim == 3 and pred_steps > 0 and labels.shape[1] == pred_steps:
                return (
                    labels
                    if preserve_sequence_dim
                    else labels.reshape(-1, labels.shape[-1])
                )
            if labels.ndim == 2:
                for cand_seq in cand_seq_lens:
                    if labels.shape[1] == cand_seq * n_labels:
                        labels_3d = labels.reshape(batch_size, cand_seq, n_labels)
                        future_labels = labels_3d[:, context_len:seq_len, :]
                        return (
                            future_labels
                            if preserve_sequence_dim
                            else future_labels.reshape(-1, n_labels)
                        )
                if pred_steps > 0 and labels.shape[1] == pred_steps * n_labels:
                    future_labels = labels.reshape(batch_size, pred_steps, n_labels)
                    return (
                        future_labels
                        if preserve_sequence_dim
                        else future_labels.reshape(-1, n_labels)
                    )
        return labels

    def _plot_test_start(self) -> None:
        """
        Initialize test plotters prior to evaluation and reset rollout state.

        Automatically injects ``embedding_model`` and ``datamodule`` from the
        active DataModule when required or accepted by a configured test plotter.
        Safe to invoke multiple times across repeated ``test()`` calls.
        """
        self._rollout_context = None
        dm = self._resolve_datamodule()
        if (
            self._is_autoregressive()
            and dm is not None
            and getattr(dm, "sequential", True) is False
        ):
            self.log_warn(
                f"Autoregressive rollout (prediction_type='{self.prediction_type}') is "
                "running on a DataModule with sequential=False: rollout predictions are "
                "generated continuously from the first context window, so frame-wise "
                "test_mae_prop is compared against non-sequential windows."
            )
        ds = (
            dm.get_any_dataset()
            if (dm is not None and hasattr(dm, "get_any_dataset"))
            else None
        )
        dm_embedding_model = (
            getattr(ds, "embedding_model", None) or getattr(ds, "embedding_layer", None)
            if ds is not None
            else None
        )

        updated_plotters = []
        for entry in self.test_plotters:
            if not isinstance(entry, tuple):
                if dm is not None and hasattr(entry, "datamodule"):
                    entry.datamodule = dm
                updated_plotters.append(entry)
                continue
            name, args = entry
            plotter_args = (args or {}).copy()
            try:
                plotter_cls = get_module("testplotters", name)
                required_args = getattr(plotter_cls, "_REQUIRED_ARGS", [])
                optional_args = getattr(plotter_cls, "_OPTIONAL_ARGS", {})
                if (
                    "embedding_model" in required_args
                    and plotter_args.get("embedding_model") is None
                    and dm_embedding_model is not None
                ):
                    plotter_args["embedding_model"] = dm_embedding_model
                if (
                    ("datamodule" in required_args or "datamodule" in optional_args)
                    and plotter_args.get("datamodule") is None
                    and dm is not None
                ):
                    plotter_args["datamodule"] = dm
            except Exception:
                pass
            updated_plotters.append((name, plotter_args))

        self.test_plotters = updated_plotters
        super()._plot_test_start()

    def _plot_test_batch(
        self,
        inp: Any,
        latent: torch.Tensor,
        output: torch.Tensor,
        labels: Any,
        meta: Dict[str, Any],
        datamodule: Any = None,
    ) -> None:
        """
        Format sequence predictions, latents, and future horizon labels before
        forwarding to test plotters.

        By default, flattens 3-D ``(batch_size, pred_steps, D)`` tensors into
        2-D frame-level ``(batch_size * pred_steps, D)`` tensors for backward
        compatibility. Plotters that set ``_PRESERVE_SEQUENCE_DIM = True``
        (such as ``TransferOperatorPlotter`` and ``MSMPlotter``) receive
        unflattened 3-D tensors so transitions are never computed across
        independent sequence boundaries.

        Parameters
        ----------
        inp : Any
            Batch of input data.
        latent : torch.Tensor
            Context sequence tensor of shape ``(batch_size, context_length, target_dim)``.
        output : torch.Tensor
            Prediction tensor of shape ``(batch_size, pred_steps, target_dim)``.
        labels : torch.Tensor or dict
            Per-sequence ground-truth labels.
        meta : dict of str to Any
            Batch metadata dictionary from :meth:`forward`.
        datamodule : Any, optional
            Explicit datamodule instance.
        """
        dm = self._resolve_datamodule(datamodule)
        label_names = dm.get_label_names() if dm is not None else []
        n_labels = len(label_names)
        context_len = int(self.get_context_length())
        is_seq_output = isinstance(output, torch.Tensor) and output.ndim == 3
        batch_size = (
            int(output.shape[0])
            if is_seq_output
            else (
                int(latent.shape[0])
                if isinstance(latent, torch.Tensor) and latent.ndim >= 1
                else 0
            )
        )
        pred_steps = (
            int(output.shape[1])
            if is_seq_output
            else int(self.get_prediction_length())
        )
        total_seq_len = (
            dm.get_sequence_length()
            if (dm is not None and hasattr(dm, "get_sequence_length"))
            else None
        )
        dict_label_slices = self._resolve_dict_label_slices(dm)

        raw_plot_meta = self._prepare_plot_meta(meta)
        plot_meta = dict(raw_plot_meta) if isinstance(raw_plot_meta, dict) else {}
        plot_meta["pred_steps"] = pred_steps
        plot_meta["batch_size"] = batch_size

        latent_3d = latent
        if isinstance(latent, torch.Tensor) and latent.ndim == 3:
            if pred_steps > 0 and latent.shape[1] != pred_steps:
                if latent.shape[1] > pred_steps:
                    latent_3d = latent[:, -pred_steps:, :]
                else:
                    pad_n = pred_steps - latent.shape[1]
                    latent_3d = torch.cat(
                        [latent, latent[:, -1:, :].expand(-1, pad_n, -1)], dim=1
                    )

        active_plotters = list(getattr(self, "test_plotters", []))
        has_preserve_plotters = any(
            getattr(p, "_PRESERVE_SEQUENCE_DIM", False) for p in active_plotters
        )
        has_flat_plotters = any(
            not getattr(p, "_PRESERVE_SEQUENCE_DIM", False) for p in active_plotters
        )

        if not has_preserve_plotters:
            flat_labels = self._reshape_future_labels(
                labels=labels,
                context_len=context_len,
                pred_steps=pred_steps,
                n_labels=n_labels,
                dict_label_slices=dict_label_slices,
                total_seq_len=total_seq_len,
                preserve_sequence_dim=False,
            )
            flat_output = (
                output.reshape(-1, output.shape[-1]) if is_seq_output else output
            )
            flat_latent = (
                latent_3d.reshape(-1, latent_3d.shape[-1])
                if (isinstance(latent_3d, torch.Tensor) and latent_3d.ndim == 3)
                else latent_3d
            )
            super()._plot_test_batch(
                inp, flat_latent, flat_output, flat_labels, plot_meta, datamodule=dm
            )
            return

        def _to_labels_dict(lbl: Any, preserve_seq: bool) -> Dict[str, Any]:
            if isinstance(lbl, dict):
                return lbl
            if isinstance(lbl, torch.Tensor):
                if preserve_seq and lbl.ndim == 3:
                    if len(label_names) != lbl.shape[2]:
                        self.raise_error(
                            f"Number of label names ({len(label_names)}) "
                            f"does not match number of label columns ({lbl.shape[2]})."
                        )
                    return {name: lbl[:, :, i] for i, name in enumerate(label_names)}
                t = lbl.unsqueeze(1) if lbl.ndim == 1 else lbl
                if len(label_names) != t.shape[1]:
                    self.raise_error(
                        f"Number of label names ({len(label_names)}) "
                        f"does not match number of label columns ({t.shape[1]})."
                    )
                return {name: t[:, i] for i, name in enumerate(label_names)}
            self.raise_error(f"Unexpected labels type: {type(lbl)}")

        labels_3d_dict = _to_labels_dict(
            self._reshape_future_labels(
                labels=labels,
                context_len=context_len,
                pred_steps=pred_steps,
                n_labels=n_labels,
                dict_label_slices=dict_label_slices,
                total_seq_len=total_seq_len,
                preserve_sequence_dim=True,
            ),
            preserve_seq=True,
        )

        flat_output = None
        flat_latent = None
        labels_2d_dict: Optional[Dict[str, Any]] = None
        if has_flat_plotters:
            labels_2d_dict = _to_labels_dict(
                self._reshape_future_labels(
                    labels=labels,
                    context_len=context_len,
                    pred_steps=pred_steps,
                    n_labels=n_labels,
                    dict_label_slices=dict_label_slices,
                    total_seq_len=total_seq_len,
                    preserve_sequence_dim=False,
                ),
                preserve_seq=False,
            )
            flat_output = (
                output.reshape(-1, output.shape[-1]) if is_seq_output else output
            )
            flat_latent = (
                latent_3d.reshape(-1, latent_3d.shape[-1])
                if (isinstance(latent_3d, torch.Tensor) and latent_3d.ndim == 3)
                else latent_3d
            )

        for plotter in active_plotters:
            if getattr(plotter, "_PRESERVE_SEQUENCE_DIM", False):
                plotter.add_batch(inp, latent_3d, output, labels_3d_dict, plot_meta)
            else:
                plotter.add_batch(
                    inp, flat_latent, flat_output, labels_2d_dict, plot_meta
                )

    def _plot_test_finish(self) -> None:
        """Finalize test plotters and reset autoregressive rollout state."""
        self._rollout_context = None
        super()._plot_test_finish()

    def on_fit_start(self) -> None:
        """
        Validate DataModule context and prediction lengths at the start of fitting.
        """
        self.validate_datamodule_lengths(stage="train")
        super().on_fit_start()

    def on_test_start(self) -> None:
        """
        Validate DataModule context and prediction lengths at the start of testing.
        """
        self.validate_datamodule_lengths(stage="test")
        super().on_test_start()

    def test(self, datamodule: Any) -> None:
        """
        Validate DataModule lengths and evaluate model on the DataModule test set.

        Parameters
        ----------
        datamodule : BaseTimeseriesDataModule
            DataModule to evaluate on.
        """
        self.validate_datamodule_lengths(datamodule=datamodule, stage="test")
        super().test(datamodule)

    @torch.inference_mode()
    def rollout(
        self,
        warmup: torch.Tensor,
        n_steps: int,
        on_chunk: Optional[Callable[[torch.Tensor], None]] = None,
        include_warmup: bool = False,
        show_progress: Optional[bool] = None,
        **step_kwargs,
    ) -> torch.Tensor:
        """
        Execute an autoregressive rollout of ``n_steps`` starting from ``warmup``.

        Parameters
        ----------
        warmup : torch.Tensor
            Initial context tensor in data space (unnormalized), of shape
            ``(context_length, target_dim)`` or ``(1, context_length, target_dim)``.
        n_steps : int
            Total number of steps to generate.
        on_chunk : callable, optional
            Callback invoked with each generated chunk tensor ``(1, chunk_len, target_dim)``
            in data space.
        include_warmup : bool, default False
            Whether to prepend the ``context_length`` warmup steps to the returned
            trajectory and pass them to ``on_chunk``.
        show_progress : bool, optional
            Whether to display a ``tqdm`` progress bar over generated steps.
            Defaults to ``bool(getattr(self, "verbose", True))``.
        **step_kwargs
            Additional keyword arguments passed to :meth:`_rollout_step`.

        Returns
        -------
        torch.Tensor
            Complete generated trajectory tensor in data space of shape
            ``(n_steps, target_dim)`` when ``include_warmup=False``, or
            ``(context_length + n_steps, target_dim)`` when ``include_warmup=True``.

        Raises
        ------
        ValueError
            If ``warmup`` tensor dimensions or length do not match requirements.
        """
        if int(n_steps) < 0:
            raise ValueError(f"n_steps must be non-negative, got {n_steps}.")
        if warmup.ndim == 2:
            warmup = warmup.unsqueeze(0)
        elif warmup.ndim != 3:
            raise ValueError(
                f"Expected warmup tensor with 2 or 3 dimensions, got shape {warmup.shape}"
            )

        context_len = self.get_context_length()
        if warmup.shape[1] < context_len:
            raise ValueError(
                f"Warmup length ({warmup.shape[1]}) is shorter than required context length ({context_len})"
            )

        first_param = next(self.parameters(), None)
        device = first_param.device if first_param is not None else warmup.device
        target_dtype = (
            first_param.dtype
            if (first_param is not None and first_param.is_floating_point())
            else warmup.dtype
        )
        warmup = warmup[:, -context_len:, :].to(device=device, dtype=target_dtype)

        was_training = self.training
        self.eval()
        try:
            # Normalize context if normIn is enabled
            cur_context = self.normalize(warmup)

            collected_steps: List[torch.Tensor] = []
            if include_warmup:
                warmup_cpu = warmup.detach().cpu()
                collected_steps.append(warmup_cpu)
                if on_chunk is not None:
                    on_chunk(warmup)

            if n_steps == 0:
                if include_warmup:
                    return warmup.detach().cpu().squeeze(0)
                return torch.empty(
                    (0, warmup.shape[-1]),
                    dtype=warmup.dtype,
                    device=torch.device("cpu"),
                )

            total_generated = 0
            use_pbar = (
                bool(getattr(self, "verbose", True))
                if show_progress is None
                else bool(show_progress)
            )

            with tqdm(
                total=int(n_steps),
                desc="Autoregressive rollout",
                unit="step",
                disable=not use_pbar,
                dynamic_ncols=True,
                mininterval=1.0,
                file=sys.stdout,
            ) as pbar:
                while total_generated < n_steps:
                    input_window = cur_context[:, -context_len:, :]
                    raw = self._rollout_step(input_window, **step_kwargs)
                    step_sample = self._sample_next(raw)

                    # Ensure 3D (batch, time, dim) and match context device/dtype
                    if step_sample.ndim == 2:
                        step_sample = step_sample.unsqueeze(1)
                    if step_sample.shape[1] <= 0:
                        self.raise_error(
                            "Autoregressive rollout step produced 0 timesteps; "
                            "verify prediction_length > 0."
                        )
                    step_sample = step_sample.to(
                        device=cur_context.device, dtype=cur_context.dtype
                    )

                    # Slide normalized context window
                    cur_context = torch.cat([cur_context, step_sample], dim=1)[
                        :, -context_len:, :
                    ]

                    # Denormalize step for output
                    step_denorm = self.denormalize(step_sample)

                    steps_to_take = min(step_denorm.shape[1], n_steps - total_generated)
                    step_chunk = step_denorm[:, :steps_to_take, :]
                    collected_steps.append(step_chunk.detach().cpu())

                    if on_chunk is not None:
                        on_chunk(step_chunk)

                    total_generated += steps_to_take
                    pbar.update(steps_to_take)

            trajectory = torch.cat(collected_steps, dim=1).squeeze(0)
            return trajectory
        finally:
            if was_training:
                self.train()
