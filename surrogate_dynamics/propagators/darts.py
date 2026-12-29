import importlib
import inspect
import math
import pkgutil
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from collective_encoder.common.registry import get_module  # noqa: F401
from darts.models.forecasting.foundation_model import FoundationModel
from darts.utils.data.torch_datasets.utils import (
    ModuleStage,
    PLModuleInput,
    TorchTrainingSample,
)
from darts.utils.likelihood_models import QuantileRegression
from gslibs.utils.common import get_init_args, get_required_init_args
from torch import nn
from tqdm import tqdm

from surrogate_dynamics.finetuning.lora import (
    DEFAULT_LORA_TARGET_MODULES,
    apply_lora_to_module,
)
from surrogate_dynamics.likelihoods.modified_quantile import _sample_quantiles
from surrogate_dynamics.likelihoods.resolver import likelihood_resolver
from surrogate_dynamics.propagators.base import AutoregressivePropagatorBase


class DartsForecastingModel(AutoregressivePropagatorBase):
    """
    Propagator wrapper for Darts :class:`~darts.models.forecasting.torch_forecasting_model.TorchForecastingModel`
    architectures (such as ``TFTModel``, ``NBEATSModel``, ``TCNModel``, ``TiDEModel``, etc.).

    Instantiates the requested Darts forecasting model and its underlying PyTorch
    Lightning module (:class:`~darts.models.forecasting.pl_forecasting_module.PLForecastingModule`)
    as ``self.propagator``, operating directly in the latent / feature space without
    coupling an encoder-decoder inside the propagator (decoding is handled downstream
    by test plotters such as :class:`~surrogate_dynamics.testplotters.simple.TimeseriesSimplePlotter`).

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary.
        Required keys:
        - ``darts_model_name`` (str): Class name of the Darts forecasting model in
          ``darts.models.forecasting`` (e.g., ``"TFTModel"``).
        Optional keys:
        - ``darts_model_args`` (dict): Keyword arguments forwarded to the Darts model
          constructor (must include ``input_chunk_length`` and ``output_chunk_length``
          unless inferred from the DataModule).
        - ``target_dim`` (int, optional): Target / latent feature dimension (inferred
          from DataModule when omitted).
        - ``feat_dynamic_real_dim`` (int, default 0): Future dynamic covariate dimension.
        - ``past_feat_dynamic_real_dim`` (int, default 0): Past dynamic covariate dimension.
        - ``static_covariates_dim`` (int, default 0): Static covariate dimension.
        - ``long_sequence_length`` (int, optional): Total sequence length per sample.
        - ``likelihood`` (str or object, optional): Optional likelihood model identifier
          or instance.
        - ``likelihood_args`` (dict, optional): Arguments for ``likelihood_resolver``.
        - ``loss_fn`` (torch.nn.Module, default ``nn.MSELoss()``): Point prediction loss.
        - ``inference_settings`` (dict, optional): Settings for ``predict_step`` rollout.
        - ``prediction_type`` (str, default ``"autoregressive"``): Evaluation forecasting
          mode (``"autoregressive"`` or ``"teacher_forced"``).
        - ``train_input_noise_std`` (float, default ``0.0``): Standard deviation of
          zero-mean Gaussian noise added to ``past_target`` during training only
          (leaving ``future_target`` clean) to reduce autoregressive exposure bias.
    **kwargs
        Additional runtime keyword arguments forwarded to :class:`CENetBase`.
    """

    _IDENTIFIER = "DARTS"
    _SUPPORTS_MULTI_CHUNK = True
    _REQUIRED_ARGS = [
        "darts_model_name",
    ]

    _OPTIONAL_ARGS = AutoregressivePropagatorBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "darts_model_args": None,
        "target_dim": None,
        "feat_dynamic_real_dim": 0,
        "past_feat_dynamic_real_dim": 0,
        "static_covariates_dim": 0,
        "long_sequence_length": None,
        "loss_fn": None,
        "lora": False,
        "lora_args": None,
        "freeze_backbone": False,
        "train_input_noise_std": 0.0,
    })

    @staticmethod
    def extract_args_from_datamodule(datamodule: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        Infer ``target_dim``, covariate dimensions, ``long_sequence_length``, and
        chunk lengths from ``datamodule`` when not already specified in ``args``.

        Parameters
        ----------
        datamodule : BaseDataModule
            DataModule instance providing dataset shape and sequence length metadata.
        args : dict
            Model configuration dictionary.

        Returns
        -------
        dict
            Updated model configuration dictionary.
        """
        out_args = (args or {}).copy()
        darts_args = dict(out_args.get("darts_model_args") or {})

        any_ds = (
            datamodule.get_any_dataset()
            if (datamodule is not None and hasattr(datamodule, "get_any_dataset"))
            else None
        )

        if any_ds is not None and hasattr(any_ds, "get_feature_dims"):
            dims = any_ds.get_feature_dims()
            if out_args.get("target_dim") is None:
                out_args["target_dim"] = int(dims["target_dim"])
            if not out_args.get("feat_dynamic_real_dim"):
                out_args["feat_dynamic_real_dim"] = int(dims.get("feat_dynamic_real_dim", 0))
            if not out_args.get("past_feat_dynamic_real_dim"):
                out_args["past_feat_dynamic_real_dim"] = int(
                    dims.get("past_feat_dynamic_real_dim", 0)
                )
            if not out_args.get("static_covariates_dim"):
                out_args["static_covariates_dim"] = int(dims.get("static_covariates_dim", 0))

            if darts_args.get("input_chunk_length") is None and getattr(
                any_ds, "context_length", None
            ) is not None:
                darts_args["input_chunk_length"] = int(any_ds.context_length)
            if darts_args.get("output_chunk_length") is None and getattr(
                any_ds, "prediction_length", None
            ) is not None:
                darts_args["output_chunk_length"] = int(any_ds.prediction_length)

        if out_args.get("target_dim") is None and datamodule is not None and hasattr(
            datamodule, "get_datapoint_shape"
        ):
            dp_shape = datamodule.get_datapoint_shape()
            if isinstance(dp_shape, (tuple, list)) and len(dp_shape) >= 1:
                out_args["target_dim"] = int(dp_shape[-1])

        if datamodule is not None:
            if darts_args.get("input_chunk_length") is None and getattr(
                datamodule, "input_chunk_length", None
            ) is not None:
                darts_args["input_chunk_length"] = int(datamodule.input_chunk_length)
            if darts_args.get("output_chunk_length") is None and getattr(
                datamodule, "output_chunk_length", None
            ) is not None:
                darts_args["output_chunk_length"] = int(datamodule.output_chunk_length)
            if out_args.get("long_sequence_length") is None and getattr(
                datamodule, "sequence_length", None
            ) is not None:
                out_args["long_sequence_length"] = int(datamodule.sequence_length)

        out_args["darts_model_args"] = darts_args
        return out_args

    def __init__(
        self,
        args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """
        Initialize ``DartsForecastingModel`` and its inner Darts ``PLForecastingModule``.

        Parameters
        ----------
        args : dict, optional
            Configuration dictionary.
        **kwargs
            Additional runtime keyword arguments forwarded to :class:`CENetBase`.
        """
        self.save_hyperparameters()
        super().__init__(args, **kwargs)

        self._validate_prediction_type()
        self.darts_model_args = dict(self.darts_model_args or {})
        if self.loss_fn is None:
            self.loss_fn = nn.MSELoss()

        if self.inference_settings is None:
            self.inference_settings = {}

        self._raw_likelihood_spec = (
            self.likelihood
            if self.likelihood is not None
            else self.darts_model_args.get("likelihood")
        )
        merged_l_args: Dict[str, Any] = {}
        if isinstance(self.darts_model_args.get("likelihood_args"), dict):
            merged_l_args.update(self.darts_model_args["likelihood_args"])
        if isinstance(self.likelihood_args, dict):
            merged_l_args.update(self.likelihood_args)
        self._raw_likelihood_args = merged_l_args or None

        self._init_model()

        self.losses = {
            "loss_prop": self.loss_prop,
        }
        self._set_propagator_metrics({"mae_prop": self.metric_mae_prop})

    _LOADING_FROM_CHECKPOINT: bool = False

    @classmethod
    def load_from_checkpoint(cls, *args, **kwargs):
        """
        Load a :class:`DartsForecastingModel` checkpoint while allowing test-time
        overrides such as ``prediction_type='autoregressive'`` on a LoRA-finetuned
        model.
        """
        cls._LOADING_FROM_CHECKPOINT = True
        try:
            return super().load_from_checkpoint(*args, **kwargs)
        finally:
            cls._LOADING_FROM_CHECKPOINT = False

    def _validate_foundation_finetuning(self) -> None:
        """
        Verify that a Darts :class:`FoundationModel` has ``enable_finetuning=True``
        when training is started.

        Raises
        ------
        ValueError
            If ``self.propagator`` exposes ``_finetuning_quantile_indices`` set
            to ``None`` (indicating ``enable_finetuning=False``).
        """
        prop = getattr(self, "propagator", None)
        if (
            prop is not None
            and hasattr(prop, "_finetuning_quantile_indices")
            and prop._finetuning_quantile_indices is None
        ):
            self.raise_error(
                f"Cannot train Darts FoundationModel '{self.darts_model_name}' "
                "with enable_finetuning=False (_finetuning_quantile_indices is None). "
                "Set darts_model_args.enable_finetuning: True (or enable "
                "lora=True / freeze_backbone=True) to fine-tune this model."
            )

    def on_fit_start(self) -> None:
        """
        Validate at the start of training that autoregressive rollout is not enabled
        during LoRA fine-tuning or backbone freezing, and that any Darts
        :class:`FoundationModel` has ``enable_finetuning=True``.
        """
        super().on_fit_start()
        self._validate_foundation_finetuning()
        use_lora = bool(self.lora) or bool(self.lora_args)
        if (use_lora or bool(self.freeze_backbone)) and self._is_autoregressive():
            self.raise_error(
                f"Autoregressive rollout (prediction_type='{self.prediction_type}') "
                "cannot be used during model fine-tuning because training batches "
                "are shuffled and multi-quantile losses are computed per window. "
                "Set prediction_type='teacher_forced'."
            )

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        self._validate_foundation_finetuning()
        return super().training_step(batch, batch_idx)

    def _validate_lora_config(self, model_cls: type) -> None:
        """
        Validate that LoRA fine-tuning or backbone freezing is only used with
        pretrained Darts :class:`~darts.models.forecasting.foundation_model.FoundationModel`
        classes and with ``prediction_type='teacher_forced'``.

        Parameters
        ----------
        model_cls : type
            Resolved Darts forecasting model class.

        Raises
        ------
        ValueError
            If ``lora=True``, ``lora_args`` is non-empty, or ``freeze_backbone=True``
            when ``model_cls`` is not a subclass of ``FoundationModel``, or when
            ``prediction_type`` is set to an autoregressive mode during training
            initialization.
        """
        use_lora = bool(self.lora) or bool(self.lora_args)
        if use_lora or bool(self.freeze_backbone):
            if not issubclass(model_cls, FoundationModel):
                self.raise_error(
                    f"LoRA fine-tuning (lora=True / lora_args) and freeze_backbone "
                    f"can only be used with pretrained Darts FoundationModel classes "
                    f"(e.g. 'TimesFM3Model', 'TimesFM2p5Model', 'Chronos2Model'), "
                    f"got '{self.darts_model_name}'."
                )
            if self._is_autoregressive() and not getattr(
                self, "_LOADING_FROM_CHECKPOINT", False
            ):
                self.raise_error(
                    f"Autoregressive rollout (prediction_type='{self.prediction_type}') "
                    "cannot be used during model fine-tuning because training batches "
                    "are shuffled and multi-quantile losses are computed per window. "
                    "Set prediction_type='teacher_forced'."
                )

    def _apply_lora_or_freeze(self) -> None:
        """
        Apply Low-Rank Adaptation (LoRA) or backbone freezing to ``self.propagator``
        after pretrained weights have been loaded.
        """
        use_lora = bool(self.lora) or bool(self.lora_args)
        if use_lora:
            lora_cfg = dict(self.lora_args or {})
            r = int(lora_cfg.get("r", 8))
            alpha = float(lora_cfg.get("alpha", 16.0))
            dropout = float(lora_cfg.get("dropout", 0.0))
            target_modules = lora_cfg.get(
                "target_modules", DEFAULT_LORA_TARGET_MODULES
            )
            trainable_modules = lora_cfg.get("trainable_modules", None)

            lora_summary = apply_lora_to_module(
                self.propagator,
                r=r,
                alpha=alpha,
                dropout=dropout,
                target_modules=target_modules,
                trainable_modules=trainable_modules,
            )
            self.propagator.to(dtype=torch.get_default_dtype())
            self.log_info(
                f"Applied LoRA (r={r}, alpha={alpha}, dropout={dropout}) to "
                f"{self.darts_model_name} ({type(self.propagator).__name__}): "
                f"trainable_params={lora_summary['trainable_params']:,} / "
                f"{lora_summary['total_params']:,} "
                f"({lora_summary['trainable_pct']:.2f}%), "
                f"replaced_layers={len(lora_summary['replaced_layers'])}, "
                f"unfrozen_modules={lora_summary['unfrozen_modules']}"
            )
        elif bool(self.freeze_backbone):
            for param in self.propagator.parameters():
                param.requires_grad = False
            head_names = (
                "pre_transformer_resblock",
                "output_head",
                "tokenizer",
                "output_projection_point",
                "output_projection_quantiles",
                "input_patch_embedding",
                "output_patch_embedding",
                "in_layer",
                "out_layer",
            )
            unfrozen_heads: List[str] = []
            for mod_name, head_mod in self.propagator.named_modules():
                if not mod_name:
                    continue
                leaf_name = mod_name.split(".")[-1]
                if leaf_name in head_names or any(
                    mod_name == h or mod_name.endswith(f".{h}")
                    for h in head_names
                ):
                    for param in head_mod.parameters():
                        param.requires_grad = True
                    unfrozen_heads.append(mod_name)
            trainable_params = sum(
                p.numel() for p in self.propagator.parameters() if p.requires_grad
            )
            total_params = sum(p.numel() for p in self.propagator.parameters())
            if trainable_params == 0:
                self.raise_error(
                    f"freeze_backbone=True on {self.darts_model_name} "
                    f"({type(self.propagator).__name__}) left 0 trainable parameters "
                    f"(checked head module names: {head_names}). Use lora=True with "
                    "explicit target_modules/trainable_modules or full fine-tuning instead."
                )
            self.log_info(
                f"Froze {self.darts_model_name} backbone "
                f"(unfrozen heads={unfrozen_heads}): "
                f"trainable_params={trainable_params:,} / {total_params:,}"
            )

    # ------------------------------------------------------------------
    # Darts Model Discovery & Initialization
    # ------------------------------------------------------------------

    def _find_darts_model(self) -> type:
        """
        Locate and import ``self.darts_model_name`` from ``darts.models.forecasting``.

        Returns
        -------
        type
            The Darts forecasting model class matching ``self.darts_model_name``.
        """
        package_name = "darts.models.forecasting"
        package = importlib.import_module(package_name)

        for _, modname, _ in pkgutil.iter_modules(package.__path__):
            full_modname = f"{package_name}.{modname}"
            try:
                module = importlib.import_module(full_modname)
                cls_obj = getattr(module, self.darts_model_name)
                return cls_obj
            except Exception:
                continue

        self.raise_error(
            f"Could not import DARTS model '{self.darts_model_name}'. "
            "Ensure that the 'darts' package is installed and "
            "the model name is correct."
        )

    def _check_model_args(self, model_cls: type) -> None:
        """
        Verify that all required constructor arguments of ``model_cls`` are present
        in ``self.darts_model_args``.

        Parameters
        ----------
        model_cls : type
            Darts forecasting model class to inspect.
        """
        required_args = get_required_init_args(model_cls)
        missing_args = [
            arg for arg in required_args if arg not in (self.darts_model_args or {})
        ]
        if missing_args:
            self.raise_error(
                f"Missing required arguments for DARTS model '{self.darts_model_name}': "
                f"{missing_args}. Please provide these arguments in 'darts_model_args'."
            )

    def _build_dummy_train_sample(self) -> TorchTrainingSample:
        """
        Construct a :class:`~darts.utils.data.torch_datasets.utils.TorchTrainingSample`
        of dummy NumPy arrays with the configured chunk lengths and feature dimensions
        for Darts ``_init_model()``.

        Returns
        -------
        TorchTrainingSample
            Dummy training sample with ``past_target``, ``past_covariates``,
            ``historic_future_covariates``, ``future_covariates``,
            ``static_covariates``, and ``future_target``.
        """
        np_dtype = (
            np.float64 if torch.get_default_dtype() == torch.float64 else np.float32
        )
        t_in = int(self.input_chunk_length)
        t_out = int(self.output_chunk_length)
        d_target = int(self.latent_dim)
        d_past_cov = int(self.past_feat_dynamic_real_dim or 0)
        d_fut_cov = int(self.feat_dynamic_real_dim or 0)
        d_static = int(self.static_covariates_dim or 0)

        past_target = np.zeros((t_in, d_target), dtype=np_dtype)
        past_cov = (
            np.zeros((t_in, d_past_cov), dtype=np_dtype) if d_past_cov > 0 else None
        )
        hist_fut_cov = (
            np.zeros((t_in, d_fut_cov), dtype=np_dtype) if d_fut_cov > 0 else None
        )
        fut_cov = (
            np.zeros((t_out, d_fut_cov), dtype=np_dtype) if d_fut_cov > 0 else None
        )
        static_cov = (
            np.zeros((1, d_static), dtype=np_dtype) if d_static > 0 else None
        )
        future_target = np.zeros((t_out, d_target), dtype=np_dtype)
        return TorchTrainingSample(
            past_target=past_target,
            past_covariates=past_cov,
            historic_future_covariates=hist_fut_cov,
            future_covariates=fut_cov,
            static_covariates=static_cov,
            future_target=future_target,
        )

    def _resolve_likelihood(self) -> Optional[Any]:
        """
        Resolve and instantiate any configured likelihood model from ``self.likelihood``
        or ``self.darts_model_args``.

        Supports string identifiers (resolved via :func:`likelihood_resolver`),
        dictionary specifications (``{"type": ..., "args": ...}``), or pre-instantiated
        :class:`~darts.utils.likelihood_models.torch.TorchLikelihood` objects.

        Returns
        -------
        TorchLikelihood or None
            Instantiated likelihood model or ``None`` if deterministic loss is used.
        """
        darts_args = self.darts_model_args or {}
        raw_likelihood = (
            self.likelihood
            if self.likelihood is not None
            else darts_args.get("likelihood")
        )
        if raw_likelihood is None:
            return None

        merged_likelihood_args: Dict[str, Any] = {}
        if isinstance(darts_args.get("likelihood_args"), dict):
            merged_likelihood_args.update(darts_args["likelihood_args"])
        if isinstance(self.likelihood_args, dict):
            merged_likelihood_args.update(self.likelihood_args)

        return likelihood_resolver(raw_likelihood, merged_likelihood_args)

    def _get_foundation_quantile_spec(self) -> Tuple[Optional[List[float]], int]:
        """
        Inspect ``self.propagator`` for pretrained quantile levels and any leading
        index offset used by Darts :class:`FoundationModel` modules.

        Returns
        -------
        tuple of (list of float or None, int)
            ``(pretrained_quantiles, index_offset)`` where ``pretrained_quantiles``
            is ``None`` for non-foundation Darts modules. For ``_TimesFM2p5Module``,
            ``index_offset`` is ``1`` because index ``0`` holds the unused mean.
        """
        prop = getattr(self, "propagator", None)
        if prop is None:
            return None, 0

        # TimesFM 2.5: config.quantiles with +1 offset for leading mean channel
        cfg = getattr(prop, "config", None)
        if cfg is not None and hasattr(cfg, "quantiles"):
            offset = 1 if hasattr(prop, "num_quantiles_plus_one") else 0
            return [float(q) for q in cfg.quantiles], offset

        # TimesFM 3: model_quantiles (0-indexed)
        if hasattr(prop, "model_quantiles") and prop.model_quantiles is not None:
            return [float(q) for q in prop.model_quantiles], 0

        # Chronos-2: chronos_config.quantiles (0-indexed)
        chronos_cfg = getattr(prop, "chronos_config", None)
        if chronos_cfg is not None and hasattr(chronos_cfg, "quantiles"):
            return [float(q) for q in chronos_cfg.quantiles], 0

        # PatchTST-FM: quantile_levels (0-indexed)
        if hasattr(prop, "quantile_levels") and prop.quantile_levels is not None:
            return [float(q) for q in prop.quantile_levels], 0

        return None, 0

    @staticmethod
    def _match_quantile_indices(
        requested: List[float],
        available: List[float],
        offset: int = 0,
    ) -> List[int]:
        """
        Map requested quantile levels to indices in ``available`` with an optional
        leading offset.

        Parameters
        ----------
        requested : list of float
            Quantile levels requested by the active likelihood.
        available : list of float
            Pretrained quantile levels supported by the foundation model.
        offset : int, default 0
            Leading index offset (e.g., ``1`` for TimesFM 2.5's unused mean slot).

        Returns
        -------
        list of int
            Indices corresponding to ``requested`` in the raw model output tensor.

        Raises
        ------
        ValueError
            If any requested quantile is not present in ``available``.
        """
        indices: List[int] = []
        for q in requested:
            matched_idx: Optional[int] = None
            for i, avail_q in enumerate(available):
                if math.isclose(float(q), float(avail_q), rel_tol=0.0, abs_tol=1e-6):
                    matched_idx = i + offset
                    break
            if matched_idx is None:
                raise ValueError(
                    f"Requested quantile {q} is not in the model's pretrained "
                    f"quantiles {available}."
                )
            indices.append(matched_idx)
        return indices

    def _get_propagator_nr_params(self) -> Optional[int]:
        """
        Inspect ``self.propagator`` to determine the number of likelihood parameters
        produced by its output head for non-foundation Darts modules.

        Returns
        -------
        int or None
            Fixed parameter count of ``self.propagator``'s output head, or ``None``
            if indeterminate.
        """
        prop = getattr(self, "propagator", None)
        if prop is None:
            return None
        nr_params = getattr(prop, "nr_params", None)
        if isinstance(nr_params, int) and nr_params > 0:
            return nr_params
        hparams = getattr(prop, "hparams", None)
        if hparams is not None and hasattr(hparams, "get"):
            hp_nr = hparams.get("nr_params")
            if isinstance(hp_nr, int) and hp_nr > 0:
                return hp_nr
            out_dim = hparams.get("output_dim")
            if isinstance(out_dim, (tuple, list)) and len(out_dim) >= 2:
                return int(out_dim[-1])
        out_dim_attr = getattr(prop, "output_dim", None)
        if isinstance(out_dim_attr, (tuple, list)) and len(out_dim_attr) >= 2:
            return int(out_dim_attr[-1])
        return None

    def set_likelihood(
        self,
        likelihood: Union[str, Dict[str, Any], Any],
        likelihood_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Override the active likelihood model and synchronize Darts foundation
        model quantile selection (``user_quantile_indices``).

        When ``self.propagator`` is a quantile-based Darts
        :class:`~darts.models.forecasting.foundation_model.FoundationModel`
        (such as ``TimesFM2p5Model``, ``TimesFM3Model``, ``Chronos2Model``, or
        ``PatchTSTFMModel``) and a quantile likelihood is configured without
        explicit ``quantiles``, defaults ``quantiles`` to the model's full set
        of pretrained quantiles and updates ``self.propagator.user_quantile_indices``
        so inference outputs match the likelihood's quantile dimension.

        When ``self.propagator`` is a non-foundation Darts model already
        configured with a :class:`QuantileRegression` likelihood and overridden
        with another quantile likelihood omitting ``quantiles``, inherits the
        existing quantile grid so the output head parameter count remains aligned.

        Parameters
        ----------
        likelihood : str, dict, object, or None
            Likelihood name, configuration dict, instantiated likelihood object,
            or ``None`` to revert to deterministic median forecasting.
        likelihood_args : dict, optional
            Arguments forwarded to
            :func:`~surrogate_dynamics.likelihoods.resolver.likelihood_resolver`.

        Raises
        ------
        ValueError
            If a non-quantile likelihood is supplied for a quantile-based Darts
            ``FoundationModel``, if a requested quantile is absent from the
            foundation model's pretrained quantiles, or if the new likelihood's
            ``num_parameters`` is incompatible with the propagator's output head.
        """
        prev_likelihood = getattr(self, "likelihood", None)
        l_args = dict(likelihood_args or {})
        pretrained_quantiles, q_offset = self._get_foundation_quantile_spec()

        has_explicit_quantiles = "quantiles" in l_args or (
            isinstance(likelihood, dict)
            and (
                "quantiles" in likelihood
                or (
                    isinstance(likelihood.get("args"), dict)
                    and "quantiles" in likelihood["args"]
                )
            )
        )

        if pretrained_quantiles is not None:
            if likelihood is not None and not self._is_quantile_likelihood_spec(
                likelihood
            ):
                self.raise_error(
                    f"Darts FoundationModel '{self.darts_model_name}' outputs "
                    "pretrained quantiles and only supports QuantileRegression-based "
                    f"likelihoods (or None), got {likelihood!r}."
                )
            if (
                self._is_quantile_likelihood_spec(likelihood)
                and not isinstance(likelihood, QuantileRegression)
                and not has_explicit_quantiles
            ):
                l_args["quantiles"] = list(pretrained_quantiles)
        elif (
            isinstance(prev_likelihood, QuantileRegression)
            and self._is_quantile_likelihood_spec(likelihood)
            and not isinstance(likelihood, QuantileRegression)
            and not has_explicit_quantiles
        ):
            l_args["quantiles"] = list(prev_likelihood.quantiles)
        elif (
            prev_likelihood is None
            and self._is_quantile_likelihood_spec(likelihood)
            and not isinstance(likelihood, QuantileRegression)
            and not has_explicit_quantiles
            and self._get_propagator_nr_params() == 1
        ):
            l_args["quantiles"] = [0.5]

        effective_l_args = l_args if l_args else None
        resolved_likelihood = (
            likelihood_resolver(likelihood, effective_l_args)
            if isinstance(likelihood, (str, dict))
            else likelihood
        )

        if (
            pretrained_quantiles is not None
            and resolved_likelihood is not None
            and not isinstance(resolved_likelihood, QuantileRegression)
        ):
            self.raise_error(
                f"Darts FoundationModel '{self.darts_model_name}' outputs "
                "pretrained quantiles and only supports QuantileRegression-based "
                f"likelihoods (or None), got {type(resolved_likelihood).__name__}."
            )

        matched_q_indices: Optional[List[int]] = None
        if pretrained_quantiles is not None:
            if isinstance(resolved_likelihood, QuantileRegression):
                user_quantiles = [float(q) for q in resolved_likelihood.quantiles]
                matched_q_indices = self._match_quantile_indices(
                    user_quantiles, pretrained_quantiles, offset=q_offset
                )
            elif resolved_likelihood is None:
                median_q = (
                    [0.5]
                    if any(
                        math.isclose(q, 0.5, abs_tol=1e-6)
                        for q in pretrained_quantiles
                    )
                    else [pretrained_quantiles[len(pretrained_quantiles) // 2]]
                )
                matched_q_indices = self._match_quantile_indices(
                    median_q, pretrained_quantiles, offset=q_offset
                )
        elif resolved_likelihood is not None:
            expected_nr_params = self._get_propagator_nr_params()
            new_nr_params = getattr(resolved_likelihood, "num_parameters", None)
            if (
                expected_nr_params is not None
                and new_nr_params is not None
                and int(new_nr_params) != int(expected_nr_params)
            ):
                self.raise_error(
                    f"Incompatible likelihood '{type(resolved_likelihood).__name__}' "
                    f"(num_parameters={new_nr_params}) for Darts model "
                    f"'{self.darts_model_name}' whose output head has "
                    f"nr_params={expected_nr_params}."
                )

        super().set_likelihood(resolved_likelihood, effective_l_args)

        prop = getattr(self, "propagator", None)
        if prop is not None:
            if hasattr(prop, "likelihood"):
                prop.likelihood = self.likelihood

            if matched_q_indices is not None and hasattr(
                prop, "user_quantile_indices"
            ):
                prop.user_quantile_indices = matched_q_indices

        forecast_model = getattr(self, "forecast_model", None)
        if forecast_model is not None:
            if hasattr(forecast_model, "_likelihood"):
                forecast_model._likelihood = self.likelihood
            elif hasattr(forecast_model, "likelihood"):
                try:
                    forecast_model.likelihood = self.likelihood
                except AttributeError:
                    pass

    @staticmethod
    def _sync_likelihood_tensor(likelihood: Any, model_output: torch.Tensor) -> None:
        """
        Ensure any cached ``quantiles_tensor`` on a Darts ``QuantileRegression``
        likelihood matches ``model_output.device`` and ``model_output.dtype``.

        Parameters
        ----------
        likelihood : object
            Active likelihood or ``_finetuning_likelihood`` instance.
        model_output : torch.Tensor
            Raw model output tensor passed to ``compute_loss``.
        """
        if not isinstance(likelihood, QuantileRegression):
            return
        quantiles = getattr(likelihood, "quantiles", None)
        if quantiles is None:
            return
        q_tensor = getattr(likelihood, "quantiles_tensor", None)
        if getattr(likelihood, "first", False):
            if (
                model_output.ndim == 4
                and model_output.shape[3] == len(quantiles)
            ):
                likelihood.quantiles_tensor = torch.tensor(
                    quantiles,
                    device=model_output.device,
                    dtype=model_output.dtype,
                )
                likelihood.first = False
        elif (
            q_tensor is None
            or q_tensor.device != model_output.device
            or q_tensor.dtype != model_output.dtype
        ):
            likelihood.quantiles_tensor = torch.tensor(
                quantiles,
                device=model_output.device,
                dtype=model_output.dtype,
            )

    def _init_model(self) -> None:
        """
        Instantiate the Darts forecasting wrapper and initialize its underlying
        PyTorch ``PLForecastingModule`` as ``self.propagator``.

        For Darts :class:`FoundationModel` subclasses, resolves and aligns any
        configured quantile likelihood **after** ``_init_model()`` so the
        likelihood adopts the pretrained foundation model's native quantile grid
        and updates ``user_quantile_indices`` cleanly.
        """
        model_cls = self._find_darts_model()
        self._validate_lora_config(model_cls)
        self._check_model_args(model_cls)

        is_foundation = issubclass(model_cls, FoundationModel)
        raw_likelihood = getattr(self, "_raw_likelihood_spec", self.likelihood)
        raw_likelihood_args = getattr(
            self, "_raw_likelihood_args", self.likelihood_args
        )

        if not is_foundation:
            self.likelihood = self._resolve_likelihood()
        else:
            self.likelihood = None

        model_args = get_init_args(model_cls)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(model_cls.__init__).parameters.values()
        )
        if accepts_var_kw:
            model_kwargs = dict(self.darts_model_args or {})
            model_kwargs.pop("likelihood_args", None)
            model_kwargs.pop("target_dim", None)
            if is_foundation:
                model_kwargs.pop("likelihood", None)
        else:
            model_kwargs = {
                arg: self.darts_model_args.get(arg)
                for arg in model_args
                if arg in self.darts_model_args
            }
            if is_foundation:
                model_kwargs.pop("likelihood", None)

        if (
            bool(self.lora) or bool(self.lora_args) or bool(self.freeze_backbone)
        ) and is_foundation:
            model_kwargs.setdefault("enable_finetuning", True)

        if self.likelihood is not None:
            model_kwargs["likelihood"] = self.likelihood
            if "loss_fn" in model_args or accepts_var_kw:
                model_kwargs["loss_fn"] = None
        elif (
            "loss_fn" in model_args
            and model_kwargs.get("loss_fn") is None
            and self.loss_fn is not None
        ):
            model_kwargs["loss_fn"] = self.loss_fn

        self.forecast_model = model_cls(**model_kwargs)
        if (
            not is_foundation
            and self.likelihood is None
            and getattr(self.forecast_model, "likelihood", None) is not None
        ):
            self.likelihood = self.forecast_model.likelihood
        self.input_chunk_length = int(self.forecast_model.input_chunk_length)
        self.output_chunk_length = int(self.forecast_model.output_chunk_length)
        self.sequence_length = self.input_chunk_length + self.output_chunk_length

        if self.target_dim is None:
            self.target_dim = int(self.darts_model_args.get("target_dim", 1) or 1)
        self.latent_dim = int(self.target_dim)

        if self.long_sequence_length is None:
            self.long_sequence_length = self.sequence_length

        self.forecast_model.train_sample = self._build_dummy_train_sample()
        self.propagator: nn.Module = self.forecast_model._init_model().to(
            dtype=torch.get_default_dtype()
        )
        if is_foundation:
            if raw_likelihood is not None:
                self.set_likelihood(raw_likelihood, raw_likelihood_args)
            elif getattr(self.forecast_model, "likelihood", None) is not None:
                self.likelihood = self.forecast_model.likelihood
        self._apply_lora_or_freeze()

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def _validate_norm_sizes(
        self, Mean: torch.Tensor, Range: torch.Tensor
    ) -> None:
        """
        Validate that ``Mean`` and ``Range`` normalization buffers match ``latent_dim``.

        Parameters
        ----------
        Mean : torch.Tensor
            Feature mean buffer.
        Range : torch.Tensor
            Feature range/scale buffer.
        """
        if Mean.size(0) != self.latent_dim:
            raise ValueError(
                f"Mean size {Mean.size(0)} does not match expected {self.latent_dim}"
            )
        if Range.size(0) != self.latent_dim:
            raise ValueError(
                f"Range size {Range.size(0)} does not match expected {self.latent_dim}"
            )

    def get_norm_len(self) -> int:
        """
        Return the number of features expected by the normalization buffers.

        Returns
        -------
        int
            Target / latent dimension ``self.latent_dim``.
        """
        nested_dim = (getattr(self, "darts_model_args", None) or {}).get("target_dim")
        return int(
            getattr(self, "latent_dim", None)
            or getattr(self, "target_dim", None)
            or nested_dim
            or 1
        )

    def _normalize_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize a tensor along its last dimension using ``self.Mean`` and ``self.Range``.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with last dimension equal to ``self.latent_dim``.

        Returns
        -------
        torch.Tensor
            Normalized tensor.
        """
        if x.shape[-1] != self.Mean.numel():
            self.raise_error(
                f"Mean and Range buffers ({self.Mean.numel()}) must match the last "
                f"dimension of the input tensor ({x.shape})."
            )
        view_shape = (1,) * (x.ndim - 1) + (self.Mean.numel(),)
        mean_exp = self.Mean.to(device=x.device, dtype=x.dtype).view(view_shape)
        range_exp = self.Range.to(device=x.device, dtype=x.dtype).view(view_shape)
        return (x - mean_exp) / range_exp

    def _denormalize_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """
        Denormalize a tensor along its last dimension using ``self.Mean`` and ``self.Range``.

        Parameters
        ----------
        x : torch.Tensor
            Normalized tensor with last dimension equal to ``self.latent_dim``.

        Returns
        -------
        torch.Tensor
            Denormalized tensor.
        """
        if x.shape[-1] != self.Mean.numel():
            self.raise_error(
                f"Mean and Range buffers ({self.Mean.numel()}) must match the last "
                f"dimension of the input tensor ({x.shape})."
            )
        view_shape = (1,) * (x.ndim - 1) + (self.Mean.numel(),)
        mean_exp = self.Mean.to(device=x.device, dtype=x.dtype).view(view_shape)
        range_exp = self.Range.to(device=x.device, dtype=x.dtype).view(view_shape)
        return x * range_exp + mean_exp

    def _normalize(self, x: Union[torch.Tensor, Dict[str, Any]]) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        Normalize a tensor or a ``DartsTimeseriesDataset`` batch dictionary.

        Parameters
        ----------
        x : torch.Tensor or dict
            Input tensor or batch dictionary.

        Returns
        -------
        torch.Tensor or dict
            Normalized tensor or batch dictionary.
        """
        if isinstance(x, dict):
            out = dict(x)
            if out.get("past_target") is not None:
                out["past_target"] = self._normalize_tensor(out["past_target"])
            if out.get("future_target") is not None:
                out["future_target"] = self._normalize_tensor(out["future_target"])
            return out
        return self._normalize_tensor(x)

    def _denormalize(self, x: Union[torch.Tensor, Dict[str, Any]]) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        Denormalize a tensor or a ``DartsTimeseriesDataset`` batch dictionary.

        Parameters
        ----------
        x : torch.Tensor or dict
            Normalized tensor or batch dictionary.

        Returns
        -------
        torch.Tensor or dict
            Denormalized tensor or batch dictionary.
        """
        if isinstance(x, dict):
            out = dict(x)
            if out.get("past_target") is not None:
                out["past_target"] = self._denormalize_tensor(out["past_target"])
            if out.get("future_target") is not None:
                out["future_target"] = self._denormalize_tensor(out["future_target"])
            return out
        return self._denormalize_tensor(x)

    # ------------------------------------------------------------------
    # Forward Pass & Forecasting Modes
    # ------------------------------------------------------------------

    def get_long_seq_length(self) -> int:
        """
        Return the total sequence length per trajectory chunk.

        Returns
        -------
        int
            ``self.long_sequence_length`` if set, otherwise ``self.sequence_length``.
        """
        return int(self.long_sequence_length or self.sequence_length)

    def get_context_length(self) -> int:
        """Return the model input chunk length."""
        return int(self.input_chunk_length)

    def get_prediction_length(self) -> int:
        """Return the model output chunk length."""
        return int(self.output_chunk_length)

    def _rollout_step(self, context: torch.Tensor, **kwargs) -> torch.Tensor:
        """Execute one step of the Darts model on the context window."""
        return self._call_propagator(
            past_target=context,
            past_cov=kwargs.get("past_cov"),
            hist_fut_cov=kwargs.get("hist_fut_cov"),
            fut_cov=kwargs.get("fut_cov"),
            static_cov=kwargs.get("static_cov"),
        )

    def _default_point_prediction(self, raw: torch.Tensor) -> torch.Tensor:
        """Extract the central point prediction from raw propagator output."""
        if raw.ndim == 4:
            if raw.shape[-1] == 1:
                return raw.squeeze(-1)
            return raw[..., raw.shape[-1] // 2]
        return raw

    def prop_sample(self, prop_out: torch.Tensor) -> torch.Tensor:
        """
        Convert raw propagator output ``prop_out`` of shape ``(B, T_out, D, n_params)``
        into point/sampled predictions of shape ``(B, T_out, D)``.

        During foundation-model fine-tuning (when ``_finetuning_likelihood`` is
        present and ``prop_out`` contains the full pretrained quantile grid),
        samples cleanly against ``_finetuning_likelihood`` while preserving
        ``prop_out.dtype``.

        Parameters
        ----------
        prop_out : torch.Tensor
            Raw output tensor from ``self.propagator``.

        Returns
        -------
        torch.Tensor
            Sampled or point prediction tensor of shape ``(B, T_out, D)``.
        """
        ft_likelihood = getattr(
            getattr(self, "propagator", None), "_finetuning_likelihood", None
        )
        in_ft_stage = self.training or getattr(self, "_in_validation", False)
        if (
            in_ft_stage
            and ft_likelihood is not None
            and prop_out.ndim == 4
            and (
                self.likelihood is None
                or (
                    isinstance(self.likelihood, QuantileRegression)
                    and len(self.likelihood.quantiles) != prop_out.shape[-1]
                )
            )
        ):
            if (
                isinstance(ft_likelihood, QuantileRegression)
                and len(ft_likelihood.quantiles) == prop_out.shape[-1]
            ):
                return _sample_quantiles(ft_likelihood.quantiles, prop_out)
            return ft_likelihood.sample(prop_out).to(
                device=prop_out.device, dtype=prop_out.dtype
            )
        return self._sample_next(prop_out)

    def _call_propagator(
        self,
        past_target: torch.Tensor,
        past_cov: Optional[torch.Tensor] = None,
        hist_fut_cov: Optional[torch.Tensor] = None,
        fut_cov: Optional[torch.Tensor] = None,
        static_cov: Optional[torch.Tensor] = None,
        future_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run a single chunk forward pass through ``self.propagator``.

        Ensures cached Darts buffers (such as ``attention_mask`` and ``relative_index``
        in ``_TFTModule``) are regenerated if the device or dtype has changed.

        Parameters
        ----------
        past_target : torch.Tensor
            Past target sequence of shape ``(B, input_chunk_length, D)``.
        past_cov : torch.Tensor, optional
            Past covariates of shape ``(B, input_chunk_length, C_past)``.
        hist_fut_cov : torch.Tensor, optional
            Historic future covariates of shape ``(B, input_chunk_length, C_fut)``.
        fut_cov : torch.Tensor, optional
            Future covariates of shape ``(B, output_chunk_length, C_fut)``.
        static_cov : torch.Tensor, optional
            Static covariates of shape ``(B, 1, C_static)`` or ``(B, C_static)``.
        future_target : torch.Tensor, optional
            Future target sequence of shape ``(B, output_chunk_length, D)``.

        Returns
        -------
        torch.Tensor
            Raw output tensor of shape ``(B, output_chunk_length, D, n_params)``.
        """
        param = next(self.propagator.parameters(), None)
        target_device = param.device if param is not None else past_target.device
        target_dtype = param.dtype if param is not None else past_target.dtype

        def _to(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return t.to(device=target_device, dtype=target_dtype) if t is not None else None

        past_target = _to(past_target)
        past_cov = _to(past_cov)
        hist_fut_cov = _to(hist_fut_cov)
        fut_cov = _to(fut_cov)
        static_cov = _to(static_cov)
        future_target = _to(future_target)

        if static_cov is not None and static_cov.ndim == 2:
            static_cov = static_cov.unsqueeze(1)

        # Reset Darts _TFTModule cached mask/relative_index if device or dtype changed
        cached_mask = getattr(self.propagator, "attention_mask", None)
        cached_rel = getattr(self.propagator, "relative_index", None)
        if (
            (cached_mask is not None and cached_mask.device != target_device)
            or (
                cached_rel is not None
                and (cached_rel.device != target_device or cached_rel.dtype != target_dtype)
            )
        ):
            self.propagator.batch_size_last = -1

        has_ft_likelihood = (
            getattr(self.propagator, "_finetuning_likelihood", None) is not None
        )
        can_use_train_stage = (
            not hasattr(self.propagator, "_finetuning_quantile_indices")
            or self.propagator._finetuning_quantile_indices is not None
        )
        if can_use_train_stage and (
            self.training
            or (getattr(self, "_in_validation", False) and has_ft_likelihood)
        ):
            stage = ModuleStage.TRAIN
        elif getattr(self, "_in_validation", False):
            stage = ModuleStage.VALIDATE
        else:
            stage = ModuleStage.PREDICT

        x_in = PLModuleInput(
            past_target=past_target,
            past_covariates=past_cov,
            historic_future_covariates=hist_fut_cov,
            future_covariates=fut_cov,
            static_covariates=static_cov,
            future_target=future_target if self.training else None,
            stage=stage,
        )
        out = self.propagator(x_in)
        return out.prediction if hasattr(out, "prediction") else out

    def _parse_forward_inputs(
        self, data: Union[Dict[str, torch.Tensor], torch.Tensor]
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        Extract ``past_target``, ``future_target``, and optional covariates from either
        a ``DartsTimeseriesDataset`` dictionary or a 2-D/3-D tensor.

        Parameters
        ----------
        data : dict or torch.Tensor
            Batch input data.

        Returns
        -------
        dict of str to (torch.Tensor or None)
            Dictionary with keys ``past_target``, ``future_target``, ``past_cov``,
            ``hist_fut_cov``, ``fut_cov``, ``static_cov``, and ``full_seq``.
        """
        t_in = self.input_chunk_length
        t_out = self.output_chunk_length

        if isinstance(data, dict):
            norm_data = self.normalize(data) if self.normIn else data
            past_target = norm_data["past_target"]
            future_target = norm_data.get("future_target")
            past_cov = norm_data.get("past_feat_dynamic_real")
            feat_dyn = norm_data.get("feat_dynamic_real")
            hist_fut_cov = feat_dyn[:, :t_in, :] if feat_dyn is not None else None
            fut_cov = (
                feat_dyn[:, t_in : t_in + t_out, :]
                if (feat_dyn is not None and feat_dyn.shape[1] >= t_in + t_out)
                else None
            )
            static_cov = norm_data.get("static_covariates")
            full_seq = (
                torch.cat([past_target, future_target], dim=1)
                if future_target is not None
                else past_target
            )
            return {
                "past_target": past_target,
                "future_target": future_target,
                "past_cov": past_cov,
                "hist_fut_cov": hist_fut_cov,
                "fut_cov": fut_cov,
                "feat_dyn": feat_dyn,
                "static_cov": static_cov,
                "full_seq": full_seq,
            }

        if isinstance(data, torch.Tensor):
            norm_tensor = self.normalize(data) if self.normIn else data
            long_seq_len = self.get_long_seq_length()
            seq = (
                norm_tensor.view(-1, long_seq_len, self.latent_dim)
                if norm_tensor.ndim == 2
                else norm_tensor
            )
            past_target = seq[:, :t_in, :]
            future_target = seq[:, t_in:, :] if seq.shape[1] > t_in else None
            return {
                "past_target": past_target,
                "future_target": future_target,
                "past_cov": None,
                "hist_fut_cov": None,
                "fut_cov": None,
                "static_cov": None,
                "full_seq": seq,
            }

        self.raise_error(
            f"Unsupported input type for DartsForecastingModel.forward: {type(data)}."
        )

    @staticmethod
    def _slice_or_pad_cov(
        cov: Optional[torch.Tensor],
        start: int,
        length: int,
    ) -> Optional[torch.Tensor]:
        """
        Slice ``cov[:, start : start + length, :]``, gracefully clamping/padding
        with the last available frame if ``cov`` is shorter than ``start + length``.

        Parameters
        ----------
        cov : torch.Tensor or None
            Covariate tensor of shape ``(B, T, C)``.
        start : int
            Start timestep index.
        length : int
            Required window length.

        Returns
        -------
        torch.Tensor or None
            Covariate slice of shape ``(B, length, C)``, or ``None`` if ``cov`` is ``None``.
        """
        if cov is None:
            return None
        total = cov.shape[1]
        if total == 0:
            return None
        if start + length <= total:
            return cov[:, start : start + length, :]
        if start < total:
            avail = cov[:, start:total, :]
            pad_n = length - avail.shape[1]
            return torch.cat([avail, cov[:, -1:, :].expand(-1, pad_n, -1)], dim=1)
        if total >= length:
            return cov[:, -length:, :]
        pad_n = length - total
        return torch.cat([cov, cov[:, -1:, :].expand(-1, pad_n, -1)], dim=1)

    def _forward_autoregressive(
        self, parsed: Dict[str, Optional[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Execute an autoregressive rollout across the batch of sequence windows.

        Starts from ``self._rollout_context`` (if continuing across test batches) or
        ``parsed['past_target'][0:1]``, and iteratively predicts ``output_chunk_length``
        frames at a time, updating the context window with its own sampled predictions.

        Parameters
        ----------
        parsed : dict of str to (torch.Tensor or None)
            Parsed batch dictionary from :meth:`_parse_forward_inputs`.

        Returns
        -------
        torch.Tensor
            Stacked raw propagator outputs of shape
            ``(batch_size, output_chunk_length, latent_dim, n_params)``.
        """
        self._check_autoregressive_alignment()
        past_target = parsed["past_target"]
        batch_size = past_target.shape[0]
        cur_context = (
            self._rollout_context.to(
                device=past_target.device, dtype=past_target.dtype
            )
            if self._rollout_context is not None
            else past_target[0:1]
        )

        past_cov = parsed["past_cov"]
        hist_fut_cov = parsed["hist_fut_cov"]
        fut_cov = parsed["fut_cov"]
        feat_dyn = parsed.get("feat_dyn")
        static_cov = parsed["static_cov"]

        future_target = parsed.get("future_target")
        target_future_len = (
            int(future_target.shape[1])
            if future_target is not None
            else self.output_chunk_length
        )
        n_chunks = max(1, math.ceil(target_future_len / self.output_chunk_length))

        step_outputs: List[torch.Tensor] = []
        for b in range(batch_size):
            b_past_cov = past_cov[b : b + 1] if past_cov is not None else None
            b_hist_fut_cov = (
                hist_fut_cov[b : b + 1] if hist_fut_cov is not None else None
            )
            b_fut_cov = fut_cov[b : b + 1] if fut_cov is not None else None
            b_feat_dyn = feat_dyn[b : b + 1] if feat_dyn is not None else None
            b_static_cov = (
                static_cov[b : b + 1] if static_cov is not None else None
            )

            if n_chunks == 1:
                step_out = self._call_propagator(
                    past_target=cur_context,
                    past_cov=b_past_cov,
                    hist_fut_cov=b_hist_fut_cov,
                    fut_cov=b_fut_cov,
                    static_cov=b_static_cov,
                    future_target=None,
                )
                step_outputs.append(step_out)

                step_sample = self.prop_sample(step_out.clone()).to(
                    device=cur_context.device, dtype=cur_context.dtype
                )
                cur_context = torch.cat([cur_context, step_sample], dim=1)[
                    :, -self.input_chunk_length :, :
                ]
            else:
                sample_chunks: List[torch.Tensor] = []
                for chunk_idx in range(n_chunks):
                    t_offset = chunk_idx * self.output_chunk_length
                    c_past_cov = (
                        self._slice_or_pad_cov(
                            b_past_cov, t_offset, self.input_chunk_length
                        )
                        if b_past_cov is not None
                        else None
                    )
                    if b_feat_dyn is not None:
                        c_hist_fut_cov = self._slice_or_pad_cov(
                            b_feat_dyn, t_offset, self.input_chunk_length
                        )
                        c_fut_cov = self._slice_or_pad_cov(
                            b_feat_dyn,
                            t_offset + self.input_chunk_length,
                            self.output_chunk_length,
                        )
                    else:
                        c_hist_fut_cov = b_hist_fut_cov
                        c_fut_cov = b_fut_cov

                    chunk_out = self._call_propagator(
                        past_target=cur_context,
                        past_cov=c_past_cov,
                        hist_fut_cov=c_hist_fut_cov,
                        fut_cov=c_fut_cov,
                        static_cov=b_static_cov,
                        future_target=None,
                    )
                    sample_chunks.append(chunk_out)

                    chunk_sample = self.prop_sample(chunk_out.clone()).to(
                        device=cur_context.device, dtype=cur_context.dtype
                    )
                    remaining = target_future_len - t_offset
                    advance_steps = min(self.output_chunk_length, remaining)
                    cur_context = torch.cat(
                        [cur_context, chunk_sample[:, :advance_steps, :]], dim=1
                    )[:, -self.input_chunk_length :, :]

                sample_out = torch.cat(sample_chunks, dim=1)[
                    :, :target_future_len, ...
                ]
                step_outputs.append(sample_out)

        self._rollout_context = cur_context.detach()
        return torch.cat(step_outputs, dim=0)

    def forward(
        self, data: Union[Dict[str, torch.Tensor], torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Execute the propagator forward pass and return ``(prop_sample, past_target, meta)``.

        Parameters
        ----------
        data : dict or torch.Tensor
            Batch of input sequences from :class:`DartsTimeseriesDataset` or tensor.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor, dict)
            - ``prop_sample``: Predicted future trajectory of shape ``(B, T_pred, D)``.
            - ``past_target``: Context sequence tensor of shape ``(B, T_in, D)``.
            - ``meta``: Metadata dictionary containing ``prop_out`` and ``future_target``.
        """
        parsed = self._parse_forward_inputs(data)
        past_target = parsed["past_target"]
        future_target = parsed["future_target"]
        full_seq = parsed["full_seq"]
        train_noise_std = (
            float(getattr(self, "train_input_noise_std", 0.0) or 0.0)
            if self.training
            else 0.0
        )

        if (
            not self.training
            and not getattr(self, "_in_validation", False)
            and self._is_autoregressive()
        ):
            prop_out = self._forward_autoregressive(parsed)
        elif full_seq.shape[1] > self.sequence_length:
            # Multi-chunk teacher-forced stepping across a long sequence
            i = 0
            chunks: List[torch.Tensor] = []
            past_cov = parsed["past_cov"]
            feat_dyn = parsed.get("feat_dyn")
            static_cov = parsed["static_cov"]
            while i + self.sequence_length <= full_seq.shape[1]:
                chunk_in = full_seq[:, i : i + self.input_chunk_length, :]
                if train_noise_std > 0.0:
                    chunk_in = chunk_in + torch.randn_like(chunk_in) * train_noise_std
                chunk_fut = full_seq[
                    :,
                    i + self.input_chunk_length : i + self.sequence_length,
                    :,
                ]
                chunk_past_cov = self._slice_or_pad_cov(
                    past_cov, i, self.input_chunk_length
                )
                chunk_hist_fut_cov = self._slice_or_pad_cov(
                    feat_dyn, i, self.input_chunk_length
                )
                chunk_fut_cov = self._slice_or_pad_cov(
                    feat_dyn, i + self.input_chunk_length, self.output_chunk_length
                )
                chunks.append(
                    self._call_propagator(
                        past_target=chunk_in,
                        past_cov=chunk_past_cov,
                        hist_fut_cov=chunk_hist_fut_cov,
                        fut_cov=chunk_fut_cov,
                        static_cov=static_cov,
                        future_target=chunk_fut,
                    )
                )
                i += self.output_chunk_length

            total_future = full_seq.shape[1] - self.input_chunk_length
            covered = len(chunks) * self.output_chunk_length
            if covered < total_future:
                rem = total_future - covered
                tail_start = full_seq.shape[1] - self.sequence_length
                tail_in = full_seq[:, tail_start : tail_start + self.input_chunk_length, :]
                if train_noise_std > 0.0:
                    tail_in = tail_in + torch.randn_like(tail_in) * train_noise_std
                tail_fut = full_seq[
                    :,
                    tail_start + self.input_chunk_length : full_seq.shape[1],
                    :,
                ]
                tail_out = self._call_propagator(
                    past_target=tail_in,
                    past_cov=self._slice_or_pad_cov(
                        past_cov, tail_start, self.input_chunk_length
                    ),
                    hist_fut_cov=self._slice_or_pad_cov(
                        feat_dyn, tail_start, self.input_chunk_length
                    ),
                    fut_cov=self._slice_or_pad_cov(
                        feat_dyn,
                        tail_start + self.input_chunk_length,
                        self.output_chunk_length,
                    ),
                    static_cov=static_cov,
                    future_target=tail_fut,
                )
                chunks.append(tail_out[:, -rem:])
            prop_out = torch.cat(chunks, dim=1)
        else:
            model_past_target = (
                past_target + torch.randn_like(past_target) * train_noise_std
                if train_noise_std > 0.0
                else past_target
            )
            prop_out = self._call_propagator(
                past_target=model_past_target,
                past_cov=parsed["past_cov"],
                hist_fut_cov=parsed["hist_fut_cov"],
                fut_cov=parsed["fut_cov"],
                static_cov=parsed["static_cov"],
                future_target=future_target,
            )

        if hasattr(self.propagator, "reset_cell_state"):
            self.propagator.reset_cell_state()

        prop_sample = self.prop_sample(prop_out.clone())
        latent_out = past_target
        if self.normIn:
            prop_sample = self._denormalize_tensor(prop_sample)
            latent_out = self._denormalize_tensor(past_target)

        meta: Dict[str, Any] = {
            "prop_out": prop_out,
            "future_target": future_target,
        }
        return prop_sample, latent_out, meta

    # ------------------------------------------------------------------
    # Losses & Metrics
    # ------------------------------------------------------------------

    def loss_prop(
        self,
        inp: Any,
        latent: torch.Tensor,
        output: torch.Tensor,
        labels: torch.Tensor,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the forecasting training/validation loss on future latent predictions.

        Parameters
        ----------
        inp : Any
            Input batch data.
        latent : torch.Tensor
            Past target context tensor.
        output : torch.Tensor
            Sampled point prediction tensor of shape ``(B, T_pred, D)``.
        labels : torch.Tensor
            Batch labels.
        meta : dict
            Metadata dictionary containing ``prop_out`` and ``future_target``.

        Returns
        -------
        tuple of (torch.Tensor, dict)
            Scalar loss tensor and empty auxiliary dictionary.
        """
        prop_out = meta["prop_out"]
        future_target = self._resolve_future_target(output, labels, meta)
        ft_likelihood = getattr(
            getattr(self, "propagator", None), "_finetuning_likelihood", None
        )

        if (
            ft_likelihood is not None
            and prop_out.ndim == 4
            and prop_out.shape[-1] > 1
            and (
                not isinstance(ft_likelihood, QuantileRegression)
                or len(ft_likelihood.quantiles) == prop_out.shape[-1]
            )
        ):
            self._sync_likelihood_tensor(ft_likelihood, prop_out)
            try:
                loss_res = ft_likelihood.compute_loss(prop_out, future_target, None)
            except TypeError:
                loss_res = ft_likelihood.compute_loss(prop_out, future_target)
            if isinstance(loss_res, tuple):
                loss, loss_meta = loss_res
                return loss, loss_meta
            return loss_res, {}
        elif self.likelihood is not None:
            self._sync_likelihood_tensor(self.likelihood, prop_out)
            try:
                loss_res = self.likelihood.compute_loss(prop_out, future_target, None)
            except TypeError:
                loss_res = self.likelihood.compute_loss(prop_out, future_target)
            if isinstance(loss_res, tuple):
                loss, loss_meta = loss_res
                return loss, loss_meta
            return loss_res, {}
        else:
            pred = (
                prop_out.squeeze(-1)
                if (prop_out.ndim == 4 and prop_out.shape[-1] == 1)
                else prop_out
            )
            loss = self.loss_fn(pred, future_target)
        return loss, {}

    def metric_mae_prop(
        self,
        inp: Any,
        latent: torch.Tensor,
        output: torch.Tensor,
        labels: torch.Tensor,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the Mean Absolute Error (MAE) of the sampled future forecast.

        Parameters
        ----------
        inp : Any
            Input batch data.
        latent : torch.Tensor
            Past target context tensor.
        output : torch.Tensor
            Sampled point prediction tensor of shape ``(B, T_pred, D)``.
        labels : torch.Tensor
            Batch labels.
        meta : dict
            Metadata dictionary containing ``future_target``.

        Returns
        -------
        tuple of (torch.Tensor, dict)
            Scalar MAE tensor and empty auxiliary dictionary.
        """
        future_target = self._resolve_future_target(output, labels, meta)
        if self.normIn:
            future_target = self._denormalize_tensor(future_target)
        mae = F.l1_loss(output, future_target, reduction="mean")
        return mae, {}

    # ------------------------------------------------------------------
    # Test Plotter Hooks
    # ------------------------------------------------------------------

    def _prepare_plot_meta(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Denormalize ``future_target`` in metadata when ``self.normIn`` is active."""
        if (
            self.normIn
            and isinstance(meta, dict)
            and isinstance(meta.get("future_target"), torch.Tensor)
        ):
            plot_meta = dict(meta)
            plot_meta["future_target"] = self._denormalize_tensor(
                meta["future_target"]
            )
            return plot_meta
        return meta

    # ------------------------------------------------------------------
    # Standalone Prediction Rollout
    # ------------------------------------------------------------------

    def set_inference_settings(self, **kwargs) -> None:
        """
        Update inference settings for standalone ``predict_step`` propagation.

        Parameters
        ----------
        **kwargs
            Inference configuration keys (``predict_steps``, ``noise_type``,
            ``noise_args``, ``plot_decoded``).
        """
        allowed_keys = {"predict_steps", "noise_type", "noise_args", "plot_decoded"}
        unknown_keys = set(kwargs.keys()) - allowed_keys
        if unknown_keys:
            self.raise_error(
                f"Unknown keys in inference settings: {unknown_keys}. "
                f"Allowed keys are: {allowed_keys}"
            )
        if (
            "predict_steps" in kwargs
            and kwargs["predict_steps"] is not None
            and int(kwargs["predict_steps"]) <= 0
        ):
            self.raise_error(
                f"predict_steps must be a positive integer. "
                f"Got predict_steps={kwargs['predict_steps']}."
            )
        if kwargs.get("noise_type") is not None and self.likelihood is None:
            self.raise_error(
                "Cannot specify noise_type in inference_settings when no likelihood model is used."
            )
        super().set_inference_settings(**kwargs)

    @torch.inference_mode()
    def predict_step(
        self, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> Dict[str, torch.Tensor]:
        """
        Perform autoregressive multi-step prediction for a batch.

        Parameters
        ----------
        batch : tuple
            Batch tuple ``(data, labels)`` from the DataLoader.
        batch_idx : int
            Index of the current batch.
        dataloader_idx : int, optional
            Index of the current DataLoader.

        Returns
        -------
        dict of str to torch.Tensor
            Dictionary containing ``point_prediction`` and ``past_target`` (or full
            ``Latent`` rollout trajectory when ``predict_steps`` is configured in
            ``inference_settings``).
        """
        data, _ = self._batch_split(batch)
        if self.inference_settings.get("predict_steps") is None:
            point_pred, past_target, meta = self(data)
            result = {
                "point_prediction": point_pred,
                "past_target": past_target,
            }
            if meta.get("future_target") is not None:
                fut = meta["future_target"]
                if self.normIn:
                    fut = self._denormalize_tensor(fut)
                result["future_target"] = fut
            return result

        parsed = self._parse_forward_inputs(data)
        predict_steps = int(self.inference_settings["predict_steps"])
        param = next(self.propagator.parameters(), None)
        target_device = (
            param.device if param is not None else parsed["past_target"].device
        )
        target_dtype = (
            param.dtype
            if (param is not None and param.is_floating_point())
            else parsed["past_target"].dtype
        )

        def _align_first(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            return t[0:1].to(device=target_device, dtype=target_dtype)

        inp = parsed["past_target"][0:1, : self.input_chunk_length, :].to(
            device=target_device, dtype=target_dtype
        )
        static_cov = _align_first(parsed["static_cov"])
        past_cov = _align_first(parsed["past_cov"])
        feat_dyn = _align_first(parsed.get("feat_dyn"))
        latent_prediction = inp.squeeze(0)

        n_propagations = max(
            0,
            math.ceil(
                max(0, predict_steps - self.input_chunk_length)
                / self.output_chunk_length
            ),
        )
        pbar = tqdm(
            total=predict_steps,
            leave=False,
            desc="Autoregressive Propagation",
            ncols=80,
        )
        for step_idx in range(n_propagations):
            t_offset = step_idx * self.output_chunk_length
            raw_step = self._call_propagator(
                past_target=inp,
                past_cov=self._slice_or_pad_cov(
                    past_cov, t_offset, self.input_chunk_length
                ),
                hist_fut_cov=self._slice_or_pad_cov(
                    feat_dyn, t_offset, self.input_chunk_length
                ),
                fut_cov=self._slice_or_pad_cov(
                    feat_dyn,
                    t_offset + self.input_chunk_length,
                    self.output_chunk_length,
                ),
                static_cov=static_cov,
            )
            step_pred = self.prop_sample(raw_step).to(
                device=inp.device, dtype=inp.dtype
            )
            inp = torch.cat([inp, step_pred], dim=1)[
                :, -self.input_chunk_length :, :
            ]
            step_2d = step_pred.squeeze(0)
            latent_prediction = torch.cat([latent_prediction, step_2d], dim=0)
            pbar.update(step_2d.size(0))
        pbar.close()

        latent_prediction = latent_prediction[:predict_steps, :]
        if self.normIn:
            latent_prediction = self._denormalize_tensor(latent_prediction)
        return {"Latent": latent_prediction}
