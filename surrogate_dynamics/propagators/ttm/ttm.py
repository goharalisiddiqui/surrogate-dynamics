"""TinyTimeMixer (TTM) foundation model propagator for surrogate-dynamics."""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from collective_encoder.common.registry import get_module
from surrogate_dynamics.finetuning import apply_lora_to_module
from surrogate_dynamics.propagators.base import AutoregressivePropagatorBase
from surrogate_dynamics.propagators.ttm.configuration_tinytimemixer import (
    TinyTimeMixerConfig,
)
from surrogate_dynamics.propagators.ttm.modeling_tinytimemixer import (
    TinyTimeMixerDecoder,
    TinyTimeMixerForPrediction,
    TinyTimeMixerForPredictionHead,
)
from surrogate_dynamics.propagators.ttm.revisions import resolve_ttm_revision

DEFAULT_TTM_LORA_TARGET_MODULES: List[str] = [
    "fc1",
    "fc2",
    "attn_layer",
    "base_forecast_block",
]


class TinyTimeMixer(AutoregressivePropagatorBase):
    """TinyTimeMixer (TTM) time-series foundation model propagator.

    Integrates IBM Granite's :class:`TinyTimeMixerForPrediction` with
    :class:`~surrogate_dynamics.propagators.base.AutoregressivePropagatorBase`,
    supporting zero-shot evaluation, autoregressive rollouts, full fine-tuning,
    frozen-backbone decoder/head fine-tuning, LoRA fine-tuning, and training from
    scratch.

    Parameters
    ----------
    args : dict of str to Any, optional
        Configuration dictionary containing model hyperparameters.
    **kwargs : Any
        Additional keyword arguments forwarded to
        :class:`~surrogate_dynamics.propagators.base.AutoregressivePropagatorBase`.
    """

    _IDENTIFIER = "TTM"
    _IDENTFIER = "TTM"
    _REQUIRED_ARGS = [
        "prediction_length",
        "context_length",
    ]
    _OPTIONAL_ARGS = AutoregressivePropagatorBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update(
        {
            "target_dim": 1,
            "pretrain_weights": "ibm-granite/granite-timeseries-ttm-r2",
            "revision": "auto",
            "prefer_ft": True,
            "prefer_l1": False,
            "allow_context_padding": True,
            "replace_head": False,
            "prediction_type": "autoregressive",
            "lora": False,
            "lora_args": None,
            "freeze_backbone": False,
            # Architecture / config parameters (used when pretrain_weights=None or as overrides)
            "patch_length": None,
            "patch_stride": None,
            "d_model": None,
            "num_layers": None,
            "expansion_factor": None,
            "dropout": None,
            "head_dropout": None,
            "mode": None,
            "decoder_num_layers": None,
            "decoder_d_model": None,
            "decoder_adaptive_patching_levels": None,
            "decoder_raw_residual": None,
            "decoder_mode": None,
            "use_decoder": None,
            "adaptive_patching_levels": None,
            "resolution_prefix_tuning": None,
            "scaling": None,
            "loss": "mse",
            "multi_quantile_head": None,
            "quantile_levels": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
            "cache_dir": None,
            "local_files_only": False,
        }
    )

    _AUTOREGRESSIVE_TYPES = ("autoregressive", "autoregressive_rollout", "rollout")
    _TEACHER_FORCED_TYPES = ("teacher_forced", "teacher-forced", "teacher")
    _LOADING_FROM_CHECKPOINT: bool = False

    @staticmethod
    def extract_args_from_datamodule(datamodule: Any, args: dict) -> dict:
        """Infer ``context_length``, ``prediction_length``, and ``target_dim`` from ``datamodule``.

        Parameters
        ----------
        datamodule : Any
            DataModule instance providing timeseries sequence lengths and feature dimensions.
        args : dict
            User-supplied model arguments dictionary.

        Returns
        -------
        dict
            Copy of ``args`` populated with inferred dimensions where missing.
        """
        out_args = (args or {}).copy()
        if out_args.get("context_length") is None:
            if hasattr(datamodule, "get_context_length"):
                try:
                    out_args["context_length"] = int(datamodule.get_context_length())
                except Exception:
                    pass
            elif getattr(datamodule, "input_chunk_length", None) is not None:
                out_args["context_length"] = int(datamodule.input_chunk_length)

        if out_args.get("prediction_length") is None:
            if hasattr(datamodule, "get_prediction_length"):
                try:
                    out_args["prediction_length"] = int(
                        datamodule.get_prediction_length()
                    )
                except Exception:
                    pass
            elif getattr(datamodule, "output_chunk_length", None) is not None:
                out_args["prediction_length"] = int(datamodule.output_chunk_length)

        any_ds = None
        if hasattr(datamodule, "get_any_dataset"):
            try:
                any_ds = datamodule.get_any_dataset()
            except Exception:
                any_ds = None
        if any_ds is not None:
            if (
                out_args.get("context_length") is None
                and getattr(any_ds, "context_length", None) is not None
            ):
                out_args["context_length"] = int(any_ds.context_length)
            if (
                out_args.get("prediction_length") is None
                and getattr(any_ds, "prediction_length", None) is not None
            ):
                out_args["prediction_length"] = int(any_ds.prediction_length)

            if out_args.get("target_dim") is None and hasattr(
                any_ds, "get_feature_dims"
            ):
                dims = any_ds.get_feature_dims()
                if dims.get("target_dim") is not None:
                    out_args["target_dim"] = int(dims["target_dim"])

        if out_args.get("target_dim") is None and hasattr(
            datamodule, "get_datapoint_shape"
        ):
            try:
                dp_shape = datamodule.get_datapoint_shape()
                if isinstance(dp_shape, (tuple, list)) and len(dp_shape) >= 2:
                    out_args["target_dim"] = int(dp_shape[-1])
            except Exception:
                pass

        return out_args

    def __init__(
        self,
        args: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.save_hyperparameters()
        super().__init__(args, **kwargs)

        if self.normIn:
            self.norm_error()

        self.context_length = int(self.context_length)
        self.prediction_length = int(self.prediction_length)
        self.target_dim = int(self.target_dim or 1)

        self._validate_prediction_type()
        self._validate_lora_config()
        self._rollout_context: Optional[torch.Tensor] = None
        self._in_validation: bool = False

        self._init_propagator()

        if self.likelihood is not None:
            l_args = dict(self.likelihood_args or {})
            if getattr(self.propagator.config, "multi_quantile_head", False):
                if "quantiles" not in l_args:
                    l_args.setdefault(
                        "quantiles", list(self.propagator.config.quantile_levels)
                    )
            self.set_likelihood(self.likelihood, l_args)

        self.losses = {
            "loss_prop": self.loss_prop,
        }
        self.metrics = {
            "mae_prop": self.metric_mae_prop,
        }
        self.test_metrics = self.metrics.copy()

    @classmethod
    def load_from_checkpoint(cls, *args: Any, **kwargs: Any) -> "TinyTimeMixer":
        """Load a :class:`TinyTimeMixer` checkpoint while permitting test-time overrides."""
        cls._LOADING_FROM_CHECKPOINT = True
        try:
            return super().load_from_checkpoint(*args, **kwargs)
        finally:
            cls._LOADING_FROM_CHECKPOINT = False

    def on_fit_start(self) -> None:
        """Validate length compatibility and ensure teacher-forced mode during fine-tuning."""
        super().on_fit_start()
        is_finetuning = bool(
            self.lora or self.lora_args is not None or self.freeze_backbone
        )
        if is_finetuning and self._is_autoregressive():
            self.raise_error(
                "Autoregressive rollout (prediction_type='autoregressive') cannot be "
                "used during fine-tuning. Please set prediction_type='teacher_forced' "
                "when fine-tuning."
            )

    def _validate_prediction_type(self) -> None:
        """Validate that ``self.prediction_type`` is a supported forecasting mode."""
        pred_type = str(self.prediction_type).strip().lower()
        valid = self._AUTOREGRESSIVE_TYPES + self._TEACHER_FORCED_TYPES
        if pred_type not in valid:
            self.raise_error(
                f"Invalid prediction_type='{self.prediction_type}'. "
                f"Expected one of {valid}."
            )
        self.prediction_type = pred_type

    def _is_autoregressive(self) -> bool:
        """Return ``True`` if configured for autoregressive rollout."""
        return str(self.prediction_type).strip().lower() in self._AUTOREGRESSIVE_TYPES

    def _validate_lora_config(self) -> None:
        """Validate that LoRA or backbone freezing is only used with ``pretrain_weights``."""
        is_finetuning = bool(
            self.lora or self.lora_args is not None or self.freeze_backbone
        )
        if is_finetuning and self.pretrain_weights is None:
            self.raise_error(
                "LoRA fine-tuning (lora=True / lora_args) and freeze_backbone can "
                "only be used when loading a pretrained model ('pretrain_weights' "
                "must be specified)."
            )
        if (
            is_finetuning
            and self._is_autoregressive()
            and not getattr(self, "_LOADING_FROM_CHECKPOINT", False)
        ):
            self.raise_error(
                "Autoregressive rollout (prediction_type='autoregressive') cannot be "
                "used during fine-tuning. Please set prediction_type='teacher_forced' "
                "when fine-tuning."
            )

    def _build_config_overrides(self) -> Dict[str, Any]:
        """Collect explicit user overrides for :class:`TinyTimeMixerConfig`."""
        override_keys = (
            "dropout",
            "head_dropout",
            "mode",
            "decoder_num_layers",
            "decoder_d_model",
            "decoder_adaptive_patching_levels",
            "decoder_raw_residual",
            "decoder_mode",
            "use_decoder",
            "scaling",
            "loss",
            "multi_quantile_head",
        )
        overrides: Dict[str, Any] = {}
        for k in override_keys:
            val = getattr(self, k, None)
            if val is not None:
                overrides[k] = val
        if self.quantile_levels is not None:
            overrides["quantile_levels"] = list(self.quantile_levels)
        return overrides

    def _init_propagator(self) -> None:
        """Initialize :attr:`propagator` from Hugging Face Hub or from scratch."""
        pretrained_ckpt = self.pretrain_weights
        if pretrained_ckpt is not None:
            resolved_rev = resolve_ttm_revision(
                str(pretrained_ckpt),
                context_length=self.context_length,
                prediction_length=self.prediction_length,
                revision=self.revision,
                prefer_ft=bool(self.prefer_ft),
                prefer_l1=bool(self.prefer_l1),
            )
            self.resolved_revision = resolved_rev
            try:
                base_cfg = TinyTimeMixerConfig.from_pretrained(
                    pretrained_ckpt,
                    revision=resolved_rev,
                    cache_dir=self.cache_dir,
                    local_files_only=bool(self.local_files_only),
                )
            except Exception as e:
                self.raise_error(
                    f"Failed to load TinyTimeMixerConfig from '{pretrained_ckpt}' "
                    f"(revision={resolved_rev!r}): {e}"
                )

            pretrained_ctx = int(base_cfg.context_length)
            pretrained_pred = int(base_cfg.prediction_length)

            if self.context_length > pretrained_ctx:
                self.raise_error(
                    f"Configured context_length ({self.context_length}) exceeds the "
                    f"pretrained TTM checkpoint context_length ({pretrained_ctx}) for "
                    f"'{pretrained_ckpt}' (revision={resolved_rev!r}). Choose a larger "
                    f"TTM revision or reduce context_length."
                )
            if self.context_length < pretrained_ctx and not self.allow_context_padding:
                self.raise_error(
                    f"Configured context_length ({self.context_length}) is shorter than "
                    f"pretrained TTM checkpoint context_length ({pretrained_ctx}) and "
                    f"allow_context_padding=False."
                )

            overrides = self._build_config_overrides()
            # If channel-mixing is requested in backbone or decoder, set num_input_channels = target_dim
            eff_mode = overrides.get("mode", base_cfg.mode)
            eff_dec_mode = overrides.get("decoder_mode", base_cfg.decoder_mode)
            if eff_mode == "mix_channel" or eff_dec_mode == "mix_channel":
                overrides["num_input_channels"] = int(self.target_dim)

            need_new_head = bool(self.replace_head) or (
                self.prediction_length > pretrained_pred
            )
            if not need_new_head and self.prediction_length <= pretrained_pred:
                overrides["prediction_filter_length"] = int(self.prediction_length)
            else:
                overrides["prediction_length"] = int(self.prediction_length)
                overrides["prediction_filter_length"] = None

            cfg = TinyTimeMixerConfig.from_dict(base_cfg.to_dict(), **overrides)
            try:
                self.propagator = TinyTimeMixerForPrediction.from_pretrained(
                    pretrained_ckpt,
                    config=cfg,
                    revision=resolved_rev,
                    cache_dir=self.cache_dir,
                    local_files_only=bool(self.local_files_only),
                    strict=False,
                    ignore_mismatched_sizes=True,
                )
            except Exception as e:
                self.raise_error(
                    f"Error occurred while loading pre-trained TTM weights from "
                    f"'{pretrained_ckpt}' (revision={resolved_rev!r}): {e}"
                )

            if need_new_head:
                self.propagator.head = TinyTimeMixerForPredictionHead(
                    config=self.propagator.config,
                    distribution_output=self.propagator.distribution_output,
                )

            self.pretrained_context_length = int(self.propagator.config.context_length)
            self.pretrained_prediction_length = int(
                self.propagator.config.prediction_length
            )
        else:
            # Initialize from scratch for exact (context_length, prediction_length)
            patch_len = int(
                self.patch_length
                if self.patch_length is not None
                else min(8, max(1, self.context_length))
            )
            patch_str = int(
                self.patch_stride if self.patch_stride is not None else patch_len
            )
            d_model = int(self.d_model if self.d_model is not None else 16)
            dec_d_model = int(
                self.decoder_d_model
                if self.decoder_d_model is not None
                else max(8, d_model // 2)
            )
            num_layers = int(self.num_layers if self.num_layers is not None else 3)
            dec_layers = int(
                self.decoder_num_layers if self.decoder_num_layers is not None else 2
            )
            ap_levels = int(
                self.adaptive_patching_levels
                if self.adaptive_patching_levels is not None
                else 0
            )

            cfg_kwargs: Dict[str, Any] = {
                "context_length": int(self.context_length),
                "prediction_length": int(self.prediction_length),
                "patch_length": patch_len,
                "patch_stride": patch_str,
                "num_input_channels": int(self.target_dim),
                "d_model": d_model,
                "decoder_d_model": dec_d_model,
                "num_layers": num_layers,
                "decoder_num_layers": dec_layers,
                "adaptive_patching_levels": ap_levels,
                "expansion_factor": int(
                    self.expansion_factor if self.expansion_factor is not None else 2
                ),
                "dropout": float(self.dropout if self.dropout is not None else 0.2),
                "head_dropout": float(
                    self.head_dropout if self.head_dropout is not None else 0.2
                ),
                "mode": str(self.mode if self.mode is not None else "common_channel"),
                "decoder_mode": str(
                    self.decoder_mode
                    if self.decoder_mode is not None
                    else "common_channel"
                ),
                "use_decoder": bool(
                    self.use_decoder if self.use_decoder is not None else True
                ),
                "scaling": self.scaling if self.scaling is not None else "std",
                "loss": str(self.loss if self.loss is not None else "mse"),
                "multi_quantile_head": bool(
                    self.multi_quantile_head
                    if self.multi_quantile_head is not None
                    else False
                ),
                "quantile_levels": list(self.quantile_levels),
                "resolution_prefix_tuning": bool(
                    self.resolution_prefix_tuning
                    if self.resolution_prefix_tuning is not None
                    else False
                ),
            }
            cfg = TinyTimeMixerConfig(**cfg_kwargs)
            self.propagator = TinyTimeMixerForPrediction(cfg)
            self.pretrained_context_length = int(self.context_length)
            self.pretrained_prediction_length = int(self.prediction_length)
            self.resolved_revision = None

        self._apply_lora_or_freeze()

    def _apply_lora_or_freeze(self) -> None:
        """Apply LoRA adapters or freeze the TTM backbone according to configuration."""
        if self.lora:
            lora_cfg = dict(self.lora_args or {})
            target_modules = lora_cfg.get(
                "target_modules", DEFAULT_TTM_LORA_TARGET_MODULES
            )
            trainable_modules = lora_cfg.get("trainable_modules", None)
            summary = apply_lora_to_module(
                self.propagator,
                r=int(lora_cfg.get("r", 8)),
                alpha=float(lora_cfg.get("alpha", 16.0)),
                dropout=float(lora_cfg.get("dropout", 0.0)),
                target_modules=target_modules,
                trainable_modules=trainable_modules,
            )
            self.lora_summary = summary
            self.log_info(
                f"Applied LoRA to TinyTimeMixer: wrapped {len(summary['replaced_layers'])} "
                f"Linear layers (r={lora_cfg.get('r', 8)}, alpha={lora_cfg.get('alpha', 16.0)}), "
                f"unfrozen modules={summary['unfrozen_modules']}, "
                f"trainable params={summary['trainable_params']:,} / "
                f"{summary['total_params']:,} ({summary['trainable_pct']:.2f}%)."
            )
        elif self.freeze_backbone:
            for param in self.propagator.backbone.parameters():
                param.requires_grad = False
            trainable_params = sum(
                p.numel() for p in self.propagator.parameters() if p.requires_grad
            )
            total_params = sum(p.numel() for p in self.propagator.parameters())
            self.log_info(
                f"Froze TinyTimeMixer backbone: trainable params="
                f"{trainable_params:,} / {total_params:,}."
            )

    def _get_train_params(self) -> List[torch.nn.Parameter]:
        """Return all trainable parameters (``requires_grad=True``) for optimization."""
        params_from_losses = []
        for loss in self.losses.values():
            if hasattr(loss, "parameters"):
                params_from_losses.extend(loss.parameters())
        all_params = list(self.parameters()) + params_from_losses
        trainable_params = [p for p in all_params if p.requires_grad]
        if len(trainable_params) == 0:
            self.raise_error(
                "TinyTimeMixer has no trainable parameters (all parameters have "
                "requires_grad=False)."
            )
        return trainable_params

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def norm_error(self) -> None:
        """Raise an error if external ``normIn=True`` normalization is enabled."""
        self.raise_error(
            "TinyTimeMixer does not support external normalization (normIn=True). "
            "Use 'scaling: \"std\"' or 'scaling: \"mean\"' in the model configuration instead."
        )

    def get_norm_len(self) -> int:
        """Return feature dimension for normalization metadata."""
        return int(getattr(self, "target_dim", 1) or 1)

    def set_norm(self, datamodule: Any = None) -> None:
        """Disallow external normalization."""
        self.norm_error()

    def _normalize(self, x: Any) -> Any:
        """Disallow external normalization."""
        self.norm_error()

    def _denormalize(self, x: Any) -> Any:
        """Disallow external denormalization."""
        self.norm_error()

    # ------------------------------------------------------------------
    # Context & Horizon Getters
    # ------------------------------------------------------------------

    def get_context_length(self) -> int:
        """Return the required past context length."""
        return int(self.context_length)

    def get_prediction_length(self) -> int:
        """Return the prediction horizon length."""
        return int(self.prediction_length)

    def get_latent(self, data: Any) -> torch.Tensor:
        """Extract the context window ``past_target`` as the latent representation."""
        parsed = self._parse_forward_inputs(data)
        return parsed["past_target"]

    # ------------------------------------------------------------------
    # Input Parsing & TTM Forward Execution
    # ------------------------------------------------------------------

    def _parse_forward_inputs(
        self,
        data: Union[Dict[str, torch.Tensor], torch.Tensor],
        past_observed_target: Optional[torch.Tensor] = None,
        past_is_pad: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Normalize input representation from a ``DartsTimeseriesDataset`` dict or tensor."""
        if isinstance(data, dict):
            past_t = data["past_target"]
            return {
                "past_target": torch.nan_to_num(past_t, nan=0.0),
                "past_observed_target": data.get(
                    "past_observed_target",
                    ~torch.isnan(past_t),
                ),
                "past_is_pad": data.get(
                    "past_is_pad",
                    torch.zeros(
                        past_t.shape[:2],
                        dtype=torch.bool,
                        device=past_t.device,
                    ),
                ),
                "future_target": (
                    torch.nan_to_num(data["future_target"], nan=0.0)
                    if data.get("future_target") is not None
                    else None
                ),
                "future_observed_target": data.get("future_observed_target", None),
                "future_is_pad": data.get("future_is_pad", None),
            }

        if isinstance(data, torch.Tensor):
            seq_tensor = data
            if seq_tensor.ndim == 2:
                seq_tensor = seq_tensor.unsqueeze(-1)
            if past_observed_target is not None and past_is_pad is not None:
                return {
                    "past_target": torch.nan_to_num(seq_tensor, nan=0.0),
                    "past_observed_target": past_observed_target,
                    "past_is_pad": past_is_pad,
                    "future_target": None,
                    "future_observed_target": None,
                    "future_is_pad": None,
                }
            past_t = seq_tensor[:, : self.context_length, :]
            fut_t = (
                seq_tensor[
                    :,
                    self.context_length : self.context_length + self.prediction_length,
                    :,
                ]
                if seq_tensor.shape[1] > self.context_length
                else None
            )
            past_obs = ~torch.isnan(past_t)
            fut_obs = ~torch.isnan(fut_t) if fut_t is not None else None
            past_pad = torch.zeros(
                past_t.shape[:2], dtype=torch.bool, device=past_t.device
            )
            fut_pad = (
                torch.zeros(fut_t.shape[:2], dtype=torch.bool, device=fut_t.device)
                if fut_t is not None
                else None
            )
            return {
                "past_target": torch.nan_to_num(past_t, nan=0.0),
                "past_observed_target": past_obs,
                "past_is_pad": past_pad,
                "future_target": (
                    torch.nan_to_num(fut_t, nan=0.0) if fut_t is not None else None
                ),
                "future_observed_target": fut_obs,
                "future_is_pad": fut_pad,
            }

        self.raise_error(
            f"Unsupported input type for TinyTimeMixer.forward: {type(data)}. "
            "Expected a dict of tensors from DartsTimeseriesDataset or a torch.Tensor."
        )

    def _prepare_ttm_context(
        self,
        past_target: torch.Tensor,
        past_observed_target: Optional[torch.Tensor] = None,
        past_is_pad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare ``(past_values, past_observed_mask)`` matching ``pretrained_context_length``.

        If the input sequence length ``T`` is shorter than
        ``self.pretrained_context_length``, left-pads ``past_values`` with zeros and
        marks the padded prefix with ``0`` in ``past_observed_mask`` so that TTM's
        internal scaler computes exact normalization statistics over the observed steps.
        """
        param_dtype = self.propagator.dtype
        device = self.propagator.device

        past_values = past_target.to(device=device, dtype=param_dtype)
        B, T, C = past_values.shape

        if past_observed_target is not None:
            obs_mask = past_observed_target.to(device=device, dtype=torch.bool)
        else:
            obs_mask = ~torch.isnan(past_values)

        if past_is_pad is not None:
            pad_mask = past_is_pad.to(device=device, dtype=torch.bool).unsqueeze(-1)
            obs_mask = obs_mask & (~pad_mask)

        obs_mask_float = obs_mask.to(dtype=param_dtype)
        past_values = torch.nan_to_num(past_values, nan=0.0) * obs_mask_float

        req_ctx = int(self.pretrained_context_length)
        if T > req_ctx:
            past_values = past_values[:, -req_ctx:, :]
            obs_mask_float = obs_mask_float[:, -req_ctx:, :]
        elif T < req_ctx:
            pad_len = req_ctx - T
            pad_vals = torch.zeros((B, pad_len, C), device=device, dtype=param_dtype)
            pad_obs = torch.zeros((B, pad_len, C), device=device, dtype=param_dtype)
            past_values = torch.cat([pad_vals, past_values], dim=1)
            obs_mask_float = torch.cat([pad_obs, obs_mask_float], dim=1)

        return past_values, obs_mask_float

    def _forward_ttm_step(
        self,
        past_target: torch.Tensor,
        past_observed_target: Optional[torch.Tensor] = None,
        past_is_pad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run one forward pass through :attr:`propagator`.

        Returns
        -------
        point_pred : torch.Tensor
            Point prediction tensor of shape ``(B, prediction_length, C)``.
        quantile_preds_btcq : torch.Tensor or None
            Quantile predictions of shape ``(B, prediction_length, C, Q)`` when
            ``multi_quantile_head`` is enabled, otherwise ``None``.
        """
        past_values, past_observed_mask = self._prepare_ttm_context(
            past_target,
            past_observed_target=past_observed_target,
            past_is_pad=past_is_pad,
        )

        freq_token = None
        if getattr(self.propagator.config, "resolution_prefix_tuning", False):
            freq_token = torch.zeros(
                (past_values.shape[0],),
                device=past_values.device,
                dtype=torch.long,
            )

        out = self.propagator(
            past_values=past_values,
            past_observed_mask=past_observed_mask,
            freq_token=freq_token,
            return_loss=False,
            return_dict=True,
        )

        point_pred = out.prediction_outputs[:, : self.prediction_length, :]
        q_btcq = None
        if out.quantile_outputs is not None:
            # out.quantile_outputs has shape (B, Q, T_pred, C)
            q_slice = out.quantile_outputs[:, :, : self.prediction_length, :]
            q_btcq = rearrange(q_slice, "b q t c -> b t c q")

        return point_pred, q_btcq

    # ------------------------------------------------------------------
    # AutoregressivePropagatorBase Contract
    # ------------------------------------------------------------------

    def _rollout_step(self, context: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Execute one forecasting step on ``context`` for :meth:`rollout`.

        Returns
        -------
        torch.Tensor
            Raw step output of shape ``(B, prediction_length, C, Q)`` when quantiles
            are available or ``(B, prediction_length, C)`` for deterministic point output.
        """
        cur_obs = ~torch.isnan(context)
        cur_pad = torch.zeros(
            context.shape[:2],
            dtype=torch.bool,
            device=context.device,
        )
        point_pred, q_btcq = self._forward_ttm_step(
            past_target=context,
            past_observed_target=cur_obs,
            past_is_pad=cur_pad,
        )
        if q_btcq is not None:
            return q_btcq
        return point_pred

    def _default_point_prediction(self, raw: torch.Tensor) -> torch.Tensor:
        """Extract deterministic point forecast from ``_rollout_step`` output."""
        if raw.ndim == 4:
            q_levels = list(self.propagator.config.quantile_levels)
            if 0.5 in q_levels:
                med_idx = q_levels.index(0.5)
            else:
                med_idx = len(q_levels) // 2
            return raw[..., med_idx]
        return raw

    def set_likelihood(
        self,
        likelihood: Union[str, Dict[str, Any], Any],
        likelihood_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Override or set likelihood, defaulting quantiles when multi-quantile head is active."""
        l_args = dict(likelihood_args or {})
        if hasattr(self, "propagator") and getattr(
            self.propagator.config, "multi_quantile_head", False
        ):
            if "quantiles" not in l_args:
                l_args.setdefault(
                    "quantiles", list(self.propagator.config.quantile_levels)
                )
        super().set_likelihood(likelihood, l_args)

    def _forward_autoregressive(
        self,
        parsed: Dict[str, Optional[torch.Tensor]],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Execute an autoregressive rollout across the batch of sequence windows."""
        past_target = parsed["past_target"]
        batch_size = past_target.shape[0]
        cur_context = (
            self._rollout_context.to(
                device=past_target.device, dtype=past_target.dtype
            )
            if self._rollout_context is not None
            else past_target[0:1]
        )

        step_points: List[torch.Tensor] = []
        step_quantiles: List[torch.Tensor] = []

        for _ in range(batch_size):
            step_raw = self._rollout_step(cur_context)
            step_point = self._sample_next(step_raw).to(
                device=cur_context.device, dtype=cur_context.dtype
            )
            step_points.append(step_point)
            if step_raw.ndim == 4:
                step_quantiles.append(step_raw)
            cur_context = torch.cat([cur_context, step_point], dim=1)[
                :, -self.context_length :, :
            ]

        self._rollout_context = cur_context.detach()
        point_preds = torch.cat(step_points, dim=0)
        q_btcq = torch.cat(step_quantiles, dim=0) if step_quantiles else None
        return point_preds, q_btcq

    def forward(
        self,
        data: Union[Dict[str, torch.Tensor], torch.Tensor],
        past_observed_target: Optional[torch.Tensor] = None,
        past_is_pad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Execute the TinyTimeMixer forward pass and return ``(point_pred, past_target, meta)``."""
        parsed = self._parse_forward_inputs(
            data,
            past_observed_target=past_observed_target,
            past_is_pad=past_is_pad,
        )

        if (
            not self.training
            and not getattr(self, "_in_validation", False)
            and self._is_autoregressive()
        ):
            point_pred, q_btcq = self._forward_autoregressive(parsed)
        else:
            point_pred, q_btcq = self._forward_ttm_step(
                past_target=parsed["past_target"],
                past_observed_target=parsed["past_observed_target"],
                past_is_pad=parsed["past_is_pad"],
            )

        meta: Dict[str, Any] = {
            "quantile_preds": (
                rearrange(q_btcq, "b t c q -> b q t c") if q_btcq is not None else None
            ),
            "quantile_preds_btcq": q_btcq,
            "future_target": parsed["future_target"],
            "future_observed_target": parsed["future_observed_target"],
            "future_is_pad": parsed["future_is_pad"],
        }
        return point_pred, parsed["past_target"], meta

    # ------------------------------------------------------------------
    # Losses & Metrics
    # ------------------------------------------------------------------

    def _resolve_future_target(
        self,
        output: torch.Tensor,
        labels: Optional[torch.Tensor],
        meta: Dict[str, Any],
    ) -> torch.Tensor:
        """Resolve ground-truth future target tensor from ``meta`` or ``labels``."""
        future_target = meta.get("future_target")
        if future_target is not None:
            return future_target.to(device=output.device, dtype=output.dtype)
        if labels is not None and labels.numel() == output.numel():
            return labels.to(device=output.device, dtype=output.dtype).view_as(output)
        self.raise_error(
            "TinyTimeMixer requires 'future_target' in the input batch (via "
            "DartsTimeseriesDataset with prediction_length > 0) or matching target "
            "labels to compute loss/metrics."
        )

    def loss_prop(
        self,
        inp: Any,
        latent: torch.Tensor,
        output: torch.Tensor,
        labels: torch.Tensor,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute training/validation forecasting loss (MSE, MAE, Huber, or Pinball)."""
        future_target = self._resolve_future_target(output, labels, meta)
        q_btcq = meta.get("quantile_preds_btcq")

        loss_name = str(self.loss or "mse").strip().lower()
        mask = meta.get("future_observed_target")
        if mask is not None:
            mask = mask.to(device=output.device, dtype=output.dtype)
            fut_pad = meta.get("future_is_pad")
            if fut_pad is not None:
                mask = mask * (~fut_pad.to(device=output.device)).unsqueeze(-1).to(
                    output.dtype
                )

        if q_btcq is not None and loss_name == "pinball":
            q_levels = torch.tensor(
                self.propagator.config.quantile_levels,
                device=q_btcq.device,
                dtype=q_btcq.dtype,
            ).view(1, 1, 1, -1)
            errors = future_target.to(dtype=q_btcq.dtype).unsqueeze(-1) - q_btcq
            pinball = torch.maximum(q_levels * errors, (q_levels - 1.0) * errors)
            if mask is not None:
                pinball = pinball * mask.unsqueeze(-1)
                denom = (mask.sum() * q_btcq.shape[-1]).clamp_min(1.0)
                loss = pinball.sum() / denom
            else:
                loss = pinball.mean()
            return loss, {}

        if loss_name == "mae":
            elem_loss = torch.abs(output - future_target)
        elif loss_name == "huber":
            delta = float(getattr(self.propagator.config, "huber_delta", 1.0))
            elem_loss = F.huber_loss(
                output, future_target, reduction="none", delta=delta
            )
        elif loss_name == "pinball":
            q = float(getattr(self.propagator.config, "quantile", 0.5))
            err = future_target - output
            elem_loss = torch.maximum(q * err, (q - 1.0) * err)
        else:
            elem_loss = (output - future_target) ** 2

        if mask is not None:
            loss = (elem_loss * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            loss = elem_loss.mean()

        return loss, {}

    def metric_mae_prop(
        self,
        inp: Any,
        latent: torch.Tensor,
        output: torch.Tensor,
        labels: torch.Tensor,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute the Mean Absolute Error (MAE) of the point forecast."""
        future_target = self._resolve_future_target(output, labels, meta)
        abs_err = torch.abs(output - future_target)

        mask = meta.get("future_observed_target")
        if mask is not None:
            mask = mask.to(device=output.device, dtype=output.dtype)
            fut_pad = meta.get("future_is_pad")
            if fut_pad is not None:
                mask = mask * (~fut_pad.to(device=output.device)).unsqueeze(-1).to(
                    output.dtype
                )
            mae = (abs_err * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            mae = abs_err.mean()

        return mae, {}

    # ------------------------------------------------------------------
    # Validation & Test Plotter Hooks
    # ------------------------------------------------------------------

    def on_validation_epoch_start(self) -> None:
        """Mark validation stage active and reset autoregressive rollout context."""
        self._in_validation = True
        self._rollout_context = None

    def on_validation_epoch_end(self) -> None:
        """Mark validation stage complete and reset autoregressive rollout context."""
        self._in_validation = False
        self._rollout_context = None

    def _plot_test_start(self) -> None:
        """Initialize test plotters prior to evaluation."""
        self._rollout_context = None
        dm = self._resolve_datamodule()
        if (
            self._is_autoregressive()
            and dm is not None
            and getattr(dm, "sequential", True) is False
        ):
            self.log_warn(
                "Autoregressive rollout (prediction_type='autoregressive') is running "
                "on a DataModule with sequential=False: rollout predictions are "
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
        for name, args in self.test_plotters:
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
        """Format sequence predictions, latents, and future horizon labels for test plotters."""
        dm = self._resolve_datamodule(datamodule)
        label_names = dm.get_label_names() if dm is not None else []
        n_labels = len(label_names)
        seq_len = int(self.context_length + self.prediction_length)

        if isinstance(labels, torch.Tensor) and n_labels > 0:
            batch_size = labels.shape[0]
            if (
                labels.ndim == 3
                and labels.shape[1] >= self.context_length + self.prediction_length
            ):
                future_labels = labels[
                    :,
                    self.context_length : self.context_length + self.prediction_length,
                    :,
                ]
                labels = future_labels.reshape(-1, n_labels)
            elif labels.ndim == 2 and labels.shape[1] == seq_len * n_labels:
                labels_3d = labels.reshape(batch_size, seq_len, n_labels)
                future_labels = labels_3d[
                    :,
                    self.context_length : self.context_length + self.prediction_length,
                    :,
                ]
                labels = future_labels.reshape(-1, n_labels)
            elif (
                labels.ndim == 2
                and labels.shape[1] == self.prediction_length * n_labels
            ):
                labels = labels.reshape(-1, n_labels)

        if isinstance(output, torch.Tensor) and output.ndim == 3:
            output = output.reshape(-1, output.shape[-1])
        if isinstance(latent, torch.Tensor) and latent.ndim == 3:
            latent = latent.reshape(-1, latent.shape[-1])

        super()._plot_test_batch(inp, latent, output, labels, meta, datamodule=dm)

    def _plot_test_finish(self) -> None:
        """Finalize test plotters and reset autoregressive rollout state."""
        self._rollout_context = None
        super()._plot_test_finish()

    @torch.inference_mode()
    def predict_step(
        self, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> Dict[str, torch.Tensor]:
        """Execute a PyTorch Lightning prediction step."""
        data, _ = self._batch_split(batch)
        point_pred, past_target, meta = self(data)
        result: Dict[str, torch.Tensor] = {
            "point_prediction": point_pred,
            "past_target": past_target,
        }
        if meta.get("quantile_preds") is not None:
            result["quantile_predictions"] = meta["quantile_preds"]
        if meta.get("future_target") is not None:
            result["future_target"] = meta["future_target"]
        return result
