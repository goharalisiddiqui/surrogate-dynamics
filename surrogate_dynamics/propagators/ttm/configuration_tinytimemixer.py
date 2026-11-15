# Copyright contributors to the TSFM project
# Adapted for standalone PyTorch execution in surrogate-dynamics without requiring transformers.
"""TinyTimeMixer model configuration."""

import copy
import json
import os
from typing import Any, Dict, Optional, Union

from huggingface_hub import hf_hub_download


class TinyTimeMixerConfig:
    """Configuration class to store the configuration of a :class:`TinyTimeMixerModel`.

    Instantiating a configuration with the defaults yields a configuration
    matching the TinyTimeMixer architecture. Can also be loaded directly from a
    local directory or Hugging Face Hub repository via :meth:`from_pretrained`.

    Parameters
    ----------
    context_length : int, optional
        The context/history length for the input sequence. Default is ``64``.
    patch_length : int, optional
        The patch length for the input sequence. Default is ``8``.
    num_input_channels : int, optional
        Number of input variates (``1`` for univariate / channel-independent).
        Default is ``1``.
    prediction_length : int, optional
        Number of time steps to forecast (forecast horizon). Default is ``16``.
    patch_stride : int, optional
        Stride between patches. Must equal ``patch_length`` in TTM. Default is ``8``.
    d_model : int, optional
        Hidden feature size of the backbone. Default is ``16``.
    expansion_factor : int, optional
        MLP expansion factor in mixer blocks. Default is ``2``.
    num_layers : int, optional
        Number of mixer layers per adaptive patching level. Default is ``3``.
    dropout : float, optional
        Dropout probability in the backbone. Default is ``0.2``.
    mode : str, optional
        Channel mode in the backbone (``"common_channel"`` or ``"mix_channel"``).
        Default is ``"common_channel"``.
    gated_attn : bool, optional
        Whether to enable gated attention inside mixer blocks. Default is ``True``.
    norm_mlp : str, optional
        Normalization layer type (``"LayerNorm"`` or ``"BatchNorm"``).
        Default is ``"LayerNorm"``.
    scaling : str or bool or None, optional
        Input scaling mode: ``"std"``, ``"mean"``, ``True`` (alias for ``"mean"``),
        or ``None`` / ``False`` (no scaling). Default is ``"std"``.
    loss : str or None, optional
        Training loss identifier: ``"mse"``, ``"mae"``, ``"pinball"``, ``"huber"``,
        or ``"nll"``. Default is ``"mse"``.
    adaptive_patching_levels : int, optional
        Number of adaptive patching levels in the encoder backbone. Default is ``0``.
    resolution_prefix_tuning : bool, optional
        Whether resolution prefix tuning is enabled. Default is ``False``.
    decoder_num_layers : int, optional
        Number of layers in the decoder. Default is ``8``.
    decoder_d_model : int, optional
        Hidden feature dimension of the decoder. Default is ``8``.
    decoder_adaptive_patching_levels : int, optional
        Adaptive patching levels in the decoder. Default is ``0``.
    decoder_raw_residual : bool, optional
        Whether to merge raw patch embeddings with encoder output in the decoder.
        Default is ``False``.
    decoder_mode : str, optional
        Channel mode in the decoder (``"common_channel"`` or ``"mix_channel"``).
        Default is ``"common_channel"``.
    use_decoder : bool, optional
        Whether to include the decoder module before the forecast head.
        Default is ``True``.
    prediction_filter_length : int or None, optional
        Optional target horizon slice ``<= prediction_length`` used to truncate
        predictions and compute loss on a shorter horizon. Default is ``None``.
    **kwargs : Any
        Additional configuration attributes stored on the instance.
    """

    model_type = "tinytimemixer"
    attribute_map = {
        "hidden_size": "d_model",
        "num_hidden_layers": "num_layers",
    }

    def __init__(
        self,
        # Time series specific configuration
        context_length: int = 64,
        patch_length: int = 8,
        num_input_channels: int = 1,
        prediction_length: int = 16,
        patch_stride: int = 8,
        prediction_channel_indices: Optional[list] = None,
        exogenous_channel_indices: Optional[list] = None,
        # General model configuration
        d_model: int = 16,
        expansion_factor: int = 2,
        num_layers: int = 3,
        dropout: float = 0.2,
        mode: str = "common_channel",
        gated_attn: bool = True,
        norm_mlp: str = "LayerNorm",
        self_attn: bool = False,
        self_attn_heads: int = 1,
        use_positional_encoding: bool = False,
        positional_encoding_type: str = "sincos",
        scaling: Optional[Union[str, bool]] = "std",
        loss: Optional[str] = "mse",
        init_std: float = 0.02,
        post_init: bool = False,
        norm_eps: float = 1e-5,
        adaptive_patching_levels: int = 0,
        resolution_prefix_tuning: bool = False,
        frequency_token_vocab_size: int = 5,
        # General head configuration
        head_dropout: float = 0.2,
        distribution_output: str = "student_t",
        num_parallel_samples: int = 100,
        # decoder parameters
        decoder_num_layers: int = 8,
        decoder_d_model: int = 8,
        decoder_adaptive_patching_levels: int = 0,
        decoder_raw_residual: bool = False,
        decoder_mode: str = "common_channel",
        use_decoder: bool = True,
        # forecast channel mixing with exog support
        enable_forecast_channel_mixing: bool = False,
        fcm_gated_attn: bool = True,
        fcm_context_length: int = 1,
        fcm_use_mixer: bool = False,
        fcm_mix_layers: int = 2,
        fcm_prepend_past: bool = True,
        fcm_prepend_past_offset: Optional[int] = None,
        # static categorical
        categorical_vocab_size_list: Optional[list] = None,
        # prediction length filtering
        prediction_filter_length: Optional[int] = None,
        # initialization parameters
        init_linear: str = "pytorch",
        init_embed: str = "pytorch",
        quantile: float = 0.5,
        huber_delta: float = 1,
        # masked prediction
        mask_value: int = 0,
        # r3 params
        multi_scale: bool = False,
        register_tokens: int = 0,
        fft_length: int = 0,
        use_fft_embedding: bool = True,
        multi_quantile_head: bool = False,
        point_extra_weight: Optional[int] = 0,
        residual_context_length: Optional[int] = None,
        trend_patch_length: Optional[int] = None,
        trend_patch_stride: Optional[int] = None,
        trend_d_model: Optional[int] = None,
        trend_decoder_d_model: Optional[int] = None,
        trend_num_layers: Optional[int] = None,
        trend_decoder_num_layers: Optional[int] = None,
        trend_register_tokens: Optional[int] = None,
        trend_fft_length: Optional[int] = None,
        trend_multi_scale: Optional[bool] = None,
        trend_adaptive_patching_levels: Optional[int] = None,
        trend_head_d_model: Optional[int] = None,
        trend_loss_weight: Optional[float] = 1,
        residual_loss_weight: Optional[float] = 1,
        joint_loss_weight: Optional[float] = 1,
        forecast_loss_type: Optional[str] = "joint",
        decompose: bool = False,
        light_mode: bool = False,
        mq_hidden: int = 8,
        mq_kernel_size: int = 3,
        mq_eps: float = 1e-6,
        mq_use_decoder_pool: bool = False,
        mq_q50_type: str = "median",
        mq_cond_path: str = "pool",
        mq_cond_mode: str = "add",
        mq_decoder_d_model: int = 8,
        mq_use_positional: bool = False,
        combine_quantiles_via_variance: bool = False,
        quantile_levels: Optional[list] = None,
        penalize_large_width_ratio: float = 0.0,
        width_penalty_mode: str = "boundary",
        enable_base_norm_always: bool = False,
        return_dict: bool = True,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> None:
        if quantile_levels is None:
            quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        self.num_input_channels = num_input_channels
        self.context_length = context_length
        self.patch_length = patch_length
        self.expansion_factor = expansion_factor
        self.num_layers = num_layers
        self.dropout = dropout
        self.mode = mode
        self.gated_attn = gated_attn
        self.norm_mlp = norm_mlp
        self.scaling = scaling
        self.head_dropout = head_dropout

        self.patch_last = True
        self.use_positional_encoding = use_positional_encoding
        self.positional_encoding_type = positional_encoding_type
        self.prediction_length = prediction_length
        self.prediction_channel_indices = prediction_channel_indices
        self.self_attn = self_attn
        self.self_attn_heads = self_attn_heads
        self.init_std = init_std
        self.post_init = post_init
        self.distribution_output = distribution_output
        self.loss = loss
        self.num_parallel_samples = num_parallel_samples
        self.norm_eps = norm_eps

        self.use_decoder = use_decoder

        self.adaptive_patching_levels = adaptive_patching_levels
        self.resolution_prefix_tuning = resolution_prefix_tuning
        self.exogenous_channel_indices = exogenous_channel_indices
        self.decoder_num_layers = decoder_num_layers
        self.decoder_adaptive_patching_levels = decoder_adaptive_patching_levels
        self.decoder_raw_residual = decoder_raw_residual
        self.decoder_mode = decoder_mode
        self.fcm_gated_attn = fcm_gated_attn
        self.fcm_context_length = fcm_context_length
        self.fcm_use_mixer = fcm_use_mixer
        self.fcm_mix_layers = fcm_mix_layers
        self.fcm_prepend_past = fcm_prepend_past
        self.fcm_prepend_past_offset = fcm_prepend_past_offset
        self.enable_forecast_channel_mixing = enable_forecast_channel_mixing
        self.frequency_token_vocab_size = frequency_token_vocab_size

        self.d_model = d_model
        self.patch_stride = patch_stride
        self.decoder_d_model = decoder_d_model
        self.categorical_vocab_size_list = categorical_vocab_size_list
        self.init_processing = False
        self.prediction_filter_length = prediction_filter_length
        self.init_linear = init_linear
        self.init_embed = init_embed
        self.quantile = quantile
        self.huber_delta = huber_delta
        self.mask_value = mask_value
        self.masked_context_length = None

        # r3 params
        self.multi_scale = multi_scale
        self.register_tokens = register_tokens
        self.fft_length = fft_length
        self.use_fft_embedding = use_fft_embedding
        self.multi_quantile_head = multi_quantile_head
        self.point_extra_weight = point_extra_weight
        self.residual_context_length = residual_context_length
        self.trend_patch_length = trend_patch_length
        self.trend_patch_stride = trend_patch_stride
        self.trend_d_model = trend_d_model
        self.trend_decoder_d_model = trend_decoder_d_model
        self.trend_num_layers = trend_num_layers
        self.trend_decoder_num_layers = trend_decoder_num_layers
        self.trend_register_tokens = trend_register_tokens
        self.trend_fft_length = trend_fft_length
        self.trend_loss_weight = trend_loss_weight
        self.trend_multi_scale = trend_multi_scale
        self.trend_adaptive_patching_levels = trend_adaptive_patching_levels
        self.residual_loss_weight = residual_loss_weight
        self.joint_loss_weight = joint_loss_weight
        self.forecast_loss_type = forecast_loss_type
        self.trend_head_d_model = trend_head_d_model
        self.decompose = decompose
        self.light_mode = light_mode

        self.mq_hidden = int(mq_hidden)
        self.mq_kernel_size = int(mq_kernel_size)
        self.mq_eps = float(mq_eps)
        self.mq_use_decoder_pool = mq_use_decoder_pool
        self.mq_q50_type = mq_q50_type
        self.mq_cond_path = mq_cond_path
        self.mq_cond_mode = mq_cond_mode
        self.mq_decoder_d_model = mq_decoder_d_model
        self.mq_use_positional = mq_use_positional
        self.combine_quantiles_via_variance = combine_quantiles_via_variance
        self.quantile_levels = list(quantile_levels)

        self.penalize_large_width_ratio = penalize_large_width_ratio
        self.width_penalty_mode = width_penalty_mode
        self.enable_base_norm_always = enable_base_norm_always

        self.return_dict = return_dict
        self.output_hidden_states = output_hidden_states
        self.use_return_dict = return_dict

        for key, value in kwargs.items():
            setattr(self, key, value)

    def compute_total_num_patches_multiscale(self) -> int:
        """Compute total number of patches across all valid downsampled scales ``2^i``.

        Returns
        -------
        int
            Total number of patches across all valid multiscale levels.
        """
        sequence_length = self.context_length
        patch_length = self.patch_length
        total_patches = 0
        i = 0

        while True:
            factor = 2**i
            downsampled_len = sequence_length // factor
            if downsampled_len < patch_length:
                break
            num_patches = downsampled_len // patch_length
            total_patches += num_patches
            i += 1

        return total_patches

    def check_and_init_preprocessing(self) -> None:
        """Validate configuration parameters and compute ``self.num_patches``.

        Raises
        ------
        ValueError
            If ``patch_length != patch_stride``, ``prediction_filter_length`` is out
            of bounds, or incompatible options are combined.
        """
        self.init_processing = True

        if self.patch_length != self.patch_stride:
            raise ValueError("patch_length should be same as patch_stride")

        if not hasattr(self, "num_patches") or self.num_patches is None:
            if self.multi_scale:
                if self.masked_context_length is not None:
                    raise ValueError(
                        "masked_context_length should be disabled when multi_scale is on"
                    )
                self.num_patches = self.compute_total_num_patches_multiscale()
            else:
                context_length = (
                    self.masked_context_length
                    if self.masked_context_length is not None
                    else self.context_length
                )
                self.num_patches = (
                    max(context_length, self.patch_length) - self.patch_length
                ) // self.patch_stride + 1

            if self.resolution_prefix_tuning:
                self.num_patches += 1

            if self.register_tokens > 0:
                self.num_patches += self.register_tokens

            if self.fft_length > 0:
                if getattr(self, "get_one_freq_emb", False):
                    self.num_patches += 1
                else:
                    self.num_patches += self.fft_length

        if self.prediction_filter_length is not None:
            if (
                self.prediction_filter_length > self.prediction_length
                or self.prediction_filter_length <= 0
            ):
                raise ValueError(
                    "prediction_filter_length should be positive and less than or equal to prediction_length"
                )

        if self.loss == "nll" and self.enable_forecast_channel_mixing:
            raise ValueError(
                "Distribution head cannot be enabled when enable_forecast_channel_mixing is set to True"
            )

        if self.prediction_channel_indices is not None:
            self.prediction_channel_indices = sorted(self.prediction_channel_indices)

        if self.exogenous_channel_indices is not None:
            self.exogenous_channel_indices = sorted(self.exogenous_channel_indices)

        if (
            self.exogenous_channel_indices is not None
            and self.prediction_channel_indices is None
        ):
            self.prediction_channel_indices = sorted(
                set(range(self.num_input_channels))
                - set(self.exogenous_channel_indices)
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this configuration instance to a Python dictionary.

        Returns
        -------
        Dict[str, Any]
            Deep copy of the configuration attributes.
        """
        return copy.deepcopy(self.__dict__)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any], **kwargs: Any) -> "TinyTimeMixerConfig":
        """Instantiate a :class:`TinyTimeMixerConfig` from a dictionary.

        Parameters
        ----------
        config_dict : Dict[str, Any]
            Dictionary of configuration attributes.
        **kwargs : Any
            Additional keyword overrides.

        Returns
        -------
        TinyTimeMixerConfig
            Instantiated configuration object.
        """
        merged = dict(config_dict)
        merged.update(kwargs)
        # Reset precomputed num_patches if context_length/patch_length/patch_stride were overridden
        if any(
            k in kwargs
            for k in (
                "context_length",
                "patch_length",
                "patch_stride",
                "resolution_prefix_tuning",
                "register_tokens",
                "fft_length",
                "multi_scale",
            )
        ):
            merged.pop("num_patches", None)
        return cls(**merged)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike],
        revision: Optional[str] = None,
        cache_dir: Optional[Union[str, os.PathLike]] = None,
        local_files_only: bool = False,
        **kwargs: Any,
    ) -> "TinyTimeMixerConfig":
        """Load a :class:`TinyTimeMixerConfig` from a local directory/file or Hugging Face Hub.

        Parameters
        ----------
        pretrained_model_name_or_path : str or os.PathLike
            Local directory, path to ``config.json``, or Hugging Face Hub repository ID.
        revision : str, optional
            Git revision (branch, tag, or commit hash) on Hugging Face Hub.
        cache_dir : str or os.PathLike, optional
            Directory for caching downloaded files.
        local_files_only : bool, optional
            Whether to avoid network requests and only inspect local files.
        **kwargs : Any
            Configuration parameter overrides.

        Returns
        -------
        TinyTimeMixerConfig
            Loaded and initialized configuration.
        """
        path_str = os.fspath(pretrained_model_name_or_path)
        if os.path.isfile(path_str):
            config_file = path_str
        elif os.path.isdir(path_str):
            config_file = os.path.join(path_str, "config.json")
            if not os.path.isfile(config_file):
                raise FileNotFoundError(
                    f"Could not find config.json in local directory '{path_str}'."
                )
        else:
            config_file = hf_hub_download(
                repo_id=path_str,
                filename="config.json",
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )

        with open(config_file, "r", encoding="utf-8") as f:
            config_dict = json.load(f)

        return cls.from_dict(config_dict, **kwargs)
