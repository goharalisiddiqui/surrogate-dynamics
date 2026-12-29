# `surrogate_dynamics.propagators`

Autoregressive time-series forecasting models (propagators) for learning and rolling out low-dimensional collective-variable (CV) / latent dynamics. All active propagators inherit from [`AutoregressivePropagatorBase`](base.py) (which subclasses `collective_encoder.models.neural_nets.base.CENetBase`) and are registered under the `"models"` plugin kind in [`__init__.py`](__init__.py).

---

## Registered Modules

| Identifier / Alias | Class | Source File | Summary |
| :--- | :--- | :--- | :--- |
| *(abstract)* | `AutoregressivePropagatorBase` | [`base.py`](base.py) | Unified autoregressive rollout engine (`rollout()`), likelihood switching (`set_likelihood()`), and DataModule context/prediction length validation. |
| `DARTS` | `DartsForecastingModel` | [`darts.py`](darts.py) | Generic wrapper for any Darts `TorchForecastingModel` or pretrained Darts `FoundationModel` (`TimesFM2p5Model`, `TimesFM3Model`, `Chronos2Model`, `PatchTSTFMModel`, `TFTModel`, `TiDEModel`, `NBEATSModel`, `TCNModel`, etc.), with LoRA fine-tuning, `train_input_noise_std`, and automatic foundation-quantile synchronization. |
| `MOIRAI2` | `Moirai2` | [`moirai2/moirai2.py`](moirai2/moirai2.py) | Salesforce **Moirai 2.0** (`Salesforce/moirai-2.0-R-*`) universal multi-quantile time-series foundation model with native multivariate variate-attention, LoRA fine-tuning, and from-scratch training. See also [`moirai2/README.md`](moirai2/README.md). |
| `TTM`, `TINYTIMEMIXER` | `TinyTimeMixer` | [`ttm/ttm.py`](ttm/ttm.py) | IBM Granite **TinyTimeMixer** (`ibm-granite/granite-timeseries-ttm-r2` / `r3` / `r1`) lightweight MLP-Mixer foundation model with automatic Hub revision resolution, zero-shot evaluation, context padding, LoRA / frozen-backbone fine-tuning, and multi-quantile head support. |

---

## Shared Base: `AutoregressivePropagatorBase`

Defined in [`base.py`](base.py). Inherits from `collective_encoder.models.neural_nets.base.CENetBase`.

### Key Capabilities
- **Length validation (`validate_datamodule_lengths`)**:
  - During `train`, `test`, or `teacher_forced` prediction: enforces exact match between DataModule and model `context_length` and `prediction_length`.
  - During `autoregressive` `predict`: requires `datamodule.get_context_length() >= model.get_context_length()` and allows arbitrary `predict_steps`.
- **Autoregressive rollout (`rollout`)**: Normalizes the warmup context (when `normIn: True`), iteratively calls `_rollout_step()` + `_sample_next()` (sampling via `self.likelihood` if active, else `_default_point_prediction()`), slides the context window, denormalizes, and streams chunks into test plotters via `on_chunk`.

### `AutoregressivePropagatorBase` Optional Arguments (Shared by All Propagators)

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `likelihood` | `str \| dict \| TorchLikelihood \| None` | `None` | Likelihood model identifier (e.g., `"Quantile"`, `"ModifiedQuantile"`, `"Gaussian"`, `"ModifiedGaussian"`), dict spec `{"type": ..., "args": ...}`, or instance resolved via [`surrogate_dynamics.likelihoods`](../likelihoods/README.md). |
| `likelihood_args` | `dict \| None` | `None` | Arguments forwarded to `likelihood_resolver` (e.g., `quantiles`, `noise: {type: ..., args: ...}`). |
| `prediction_type` | `str` | `"autoregressive"` | Evaluation mode: `"autoregressive"` (aliases: `"autoregressive_rollout"`, `"rollout"`) or `"teacher_forced"` (aliases: `"teacher-forced"`, `"teacher"`). **Must be `"teacher_forced"` when fine-tuning with `lora` or `freeze_backbone`.** |
| `predict_steps` | `int \| None` | `None` | Optional default rollout horizon length. |
| `inference_settings` | `dict \| None` | `None` | Runtime inference settings dictionary (see propagator-specific keys below). |

---

## 1. `DartsForecastingModel` (`DARTS`)

Defined in [`darts.py`](darts.py).

Dynamically imports any forecasting class from `darts.models.forecasting` by `darts_model_name`, infers dimensions (`target_dim`, covariates, chunk lengths) from the DataModule via `extract_args_from_datamodule()`, and exposes its inner Darts `PLForecastingModule` as `self.propagator`.

Supports both:
- **Trainable Darts architectures** (`TFTModel`, `TiDEModel`, `NBEATSModel`, `NHiTSModel`, `NLinearModel`, `DLinearModel`, `TCNModel`, `TransformerModel`, `RNNModel`, `TSMixerModel`, etc.) — supports `normIn: True`, covariates, and arbitrary `likelihood` or `loss_fn`.
- **Pretrained Darts `FoundationModel`s** (`TimesFM2p5Model`, `TimesFM3Model`, `Chronos2Model`, `PatchTSTFMModel`) — supports zero-shot evaluation, LoRA fine-tuning (`lora: True`), `freeze_backbone: True`, and automatic `user_quantile_indices` synchronization in `set_likelihood()` (including TimesFM 2.5's `+1` mean-channel index offset).

### Configuration Usage

```yaml
# Example A: Fine-tuning TimesFM 2.5 with LoRA + training input noise
model_type: DARTS
model_args:
    darts_model_name: TimesFM2p5Model
    darts_model_args:
        input_chunk_length: 128
        output_chunk_length: 16
        enable_finetuning: True
    prediction_type: teacher_forced
    train_input_noise_std: 0.02
    lora: True
    lora_args:
        r: 16
        alpha: 32.0
        dropout: 0.05
        target_modules: [qkv_proj, out]
        trainable_modules: [output_projection_quantiles, output_projection_point]

# Example B: Training a Multivariate Temporal Fusion Transformer (TFT) from scratch
model_type: DARTS
model_args:
    darts_model_name: TFTModel
    darts_model_args:
        input_chunk_length: 128
        output_chunk_length: 16
        hidden_size: 128
        lstm_layers: 2
        num_attention_heads: 4
        dropout: 0.1
        add_relative_index: True
    likelihood: Quantile
    likelihood_args:
        quantiles: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    prediction_type: teacher_forced
    train_input_noise_std: 0.02
```

### Required Arguments

| Option | Type | Description |
| :--- | :--- | :--- |
| `darts_model_name` | `str` | Exact class name of the forecasting model in `darts.models.forecasting` (e.g., `"TimesFM2p5Model"`, `"TFTModel"`, `"TiDEModel"`). |

### `DartsForecastingModel`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `darts_model_args` | `dict \| None` | `None` *(defaults to `{}`)* | Keyword arguments forwarded to `darts_model_name(**kwargs)` (e.g., `input_chunk_length`, `output_chunk_length`, `hidden_size`, `enable_finetuning`, etc.). `input_chunk_length` and `output_chunk_length` are auto-inferred from the DataModule if omitted. |
| `target_dim` | `int \| None` | `None` | Target / latent channel dimensionality (auto-inferred from DataModule). |
| `feat_dynamic_real_dim` | `int` | `0` | Future + past known dynamic covariate dimensionality (auto-inferred from `DartsTimeseriesDataset`). |
| `past_feat_dynamic_real_dim` | `int` | `0` | Past-only dynamic covariate dimensionality (auto-inferred from `DartsTimeseriesDataset`). |
| `static_covariates_dim` | `int` | `0` | Static covariate dimensionality, e.g., species ID or one-hot encoding (auto-inferred from `DartsTimeseriesDataset` / `AtomisticDarts`). |
| `long_sequence_length` | `int \| None` | `None` | Total sequence length per sample (auto-inferred from `datamodule.sequence_length`). |
| `loss_fn` | `nn.Module \| None` | `None` *(defaults to `nn.MSELoss()`)* | Deterministic point-forecast loss used when `likelihood` is `None`. Ignored if `likelihood` is set. |
| `lora` | `bool` | `False` | Enable LoRA fine-tuning (only valid for Darts `FoundationModel` subclasses; auto-sets `enable_finetuning: True` and requires `prediction_type: teacher_forced`). See [`finetuning/README.md`](../finetuning/README.md). |
| `lora_args` | `dict \| None` | `None` | LoRA hyperparameters (`r`, `alpha`, `dropout`, `target_modules`, `trainable_modules`). Non-empty dict implicitly enables LoRA. |
| `freeze_backbone` | `bool` | `False` | Freeze pretrained `FoundationModel` backbone and train only projection/output heads (only when `lora: False`). |
| `train_input_noise_std` | `float` | `0.0` | Standard deviation of zero-mean Gaussian noise added to `past_target` **during training only** (leaving `future_target` clean) to mitigate autoregressive exposure bias / drift. |

### `inference_settings` Keys (`DartsForecastingModel.set_inference_settings`)

| Key | Type | Description |
| :--- | :--- | :--- |
| `predict_steps` | `int` | Total steps for Lightning `predict_step` rollout (must be a positive integer). |
| `noise_type` | `str \| None` | Noise strategy override forwarded to `likelihood.sample()` (requires active `likelihood`). |
| `noise_args` | `dict` | Arguments for `noise_type`. |
| `plot_decoded` | `bool` | Flag passed to downstream inference helpers. |

---

## 2. `Moirai2` (`MOIRAI2`)

Defined in [`moirai2/moirai2.py`](moirai2/moirai2.py). Detailed LoRA layer dimensions, presets, and Apache-2.0 attribution are documented in [`moirai2/README.md`](moirai2/README.md).

Wraps `Moirai2Module` (`Salesforce/moirai-2.0-R-small`, etc.) with native internal scaling (`scaling: True`; **external `normIn: True` is disallowed** and raises an error) and native multi-quantile outputs (`quantile_levels`). When `likelihood` is set without explicit `quantiles`, it automatically synchronizes `quantiles` to `propagator.quantile_levels`.

### Configuration Usage

```yaml
model_type: MOIRAI2
model_args:
    pretrain_weights: "Salesforce/moirai-2.0-R-small"
    context_length: 64
    prediction_length: 16
    target_dim: 32
    prediction_type: teacher_forced
    lora: True
    lora_args:
        r: 8
        alpha: 16.0
        dropout: 0.05
        target_modules: [q_proj, k_proj, v_proj, out_proj]
        trainable_modules: [in_proj, out_proj]
```

### Required Arguments

All three are auto-inferred from the DataModule by `extract_args_from_datamodule()` when omitted in YAML:

| Option | Type | Description |
| :--- | :--- | :--- |
| `context_length` | `int` | Input context window length. |
| `prediction_length` | `int` | Forecast horizon length per evaluation step. |
| `target_dim` | `int` | Number of target channels (latent dimensionality). |

### `Moirai2`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `pretrain_weights` | `str \| None` | `None` | HuggingFace repo ID (e.g., `"Salesforce/moirai-2.0-R-small"`) or local checkpoint directory. **Required** when `lora: True`, `lora_args` is set, or `freeze_backbone: True`. When `None`, trains from scratch and requires `hidden_dim`, `ff_dim`, `num_layers`, `patch_size`, and `max_seq_length`. |
| `feat_dynamic_real_dim` | `int` | `0` | Known future + past dynamic covariate dimensionality (auto-inferred from DataModule). |
| `past_feat_dynamic_real_dim` | `int` | `0` | Past-only dynamic covariate dimensionality (auto-inferred from DataModule). |
| `hidden_dim` | `int \| None` | `None` | Transformer `d_model` (required when `pretrain_weights` is `None`). |
| `ff_dim` | `int \| None` | `None` | Feed-forward hidden dimension `d_ff` (required when `pretrain_weights` is `None`). |
| `num_layers` | `int \| None` | `None` | Number of Transformer encoder layers (required when `pretrain_weights` is `None`). |
| `patch_size` | `int \| None` | `None` | Patch length (required when `pretrain_weights` is `None`). |
| `max_seq_length` | `int \| None` | `None` | Maximum packed sequence length `max_seq_len` (required when `pretrain_weights` is `None`). |
| `dropout_p` | `float` | `0.0` | Transformer residual/FFN dropout (from-scratch init). |
| `dropout_attn_p` | `float` | `0.0` | Attention dropout (from-scratch init). |
| `scaling` | `bool` | `True` | Enable Moirai2's internal packed instance scaler (from-scratch init; use instead of `normIn`). |
| `num_predict_token` | `int` | `1` | Number of future patches predicted per forward pass (from-scratch init). |
| `quantile_levels` | `tuple[float, ...]` | `(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)` | Quantile levels predicted by `Moirai2Module` (from-scratch init). |
| `prediction_type` | `str` | `"autoregressive"` | `"autoregressive"` or `"teacher_forced"` (must be `"teacher_forced"` when fine-tuning). |
| `lora` | `bool` | `False` | Enable LoRA fine-tuning on `Moirai2Module`. See [`moirai2/README.md`](moirai2/README.md). |
| `lora_args` | `dict \| None` | `None` | LoRA config (`r`, `alpha`, `dropout`, `target_modules`, `trainable_modules`). Non-empty dict implicitly enables LoRA. |
| `freeze_backbone` | `bool` | `False` | Freeze `propagator.encoder` and train only `in_proj`/`out_proj` (when `lora: False`). |
| `cache_dir` | `str \| None` | `None` | Custom HuggingFace Hub cache directory forwarded to `Moirai2Module.from_pretrained`. |
| `local_files_only` | `bool` | `False` | Restrict HuggingFace Hub loading strictly to local cached files (offline HPC mode). |

---

## 3. `TinyTimeMixer` (`TTM` / `TINYTIMEMIXER`)

Defined in [`ttm/ttm.py`](ttm/ttm.py) with Hub revision catalog in [`ttm/revisions.py`](ttm/revisions.py).

Wraps IBM Granite's `TinyTimeMixerForPrediction`. Uses internal scaling (`scaling: "std"` or `"mean"`; **external `normIn: True` is disallowed**). When `pretrain_weights` is set and `revision: "auto"`, `resolve_ttm_revision()` selects the smallest compatible pretrained `(context_length, prediction_length)` branch across `ibm-granite/granite-timeseries-ttm-r2`, `ibm-granite/granite-timeseries-ttm-r3`, `ibm-granite/granite-timeseries-ttm-r1`, and `ibm-research/ttm-research-r2`. If `context_length` is shorter than the checkpoint's native context and `allow_context_padding: True`, inputs are left-padded with masked zeros so internal scaling remains exact.

### Configuration Usage

```yaml
model_type: TTM
model_args:
    pretrain_weights: "ibm-granite/granite-timeseries-ttm-r2"
    revision: auto
    context_length: 128
    prediction_length: 16
    target_dim: 32
    allow_context_padding: True
    prediction_type: teacher_forced
    decoder_mode: mix_channel      # Enable cross-channel mixing in decoder
    lora: True
    lora_args:
        r: 8
        alpha: 16.0
        target_modules: [fc1, fc2, attn_layer, base_forecast_block]
```

### Required Arguments

Both are auto-inferred from the DataModule by `extract_args_from_datamodule()` when omitted:

| Option | Type | Description |
| :--- | :--- | :--- |
| `context_length` | `int` | Input context window length (must be $\le$ pretrained checkpoint context length when using `pretrain_weights`). |
| `prediction_length` | `int` | Forecast horizon length per evaluation step. |

### `TinyTimeMixer`-Specific Optional Arguments

#### Pretraining, Revision & Fine-Tuning Options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `target_dim` | `int` | `1` | Number of input/target channels (auto-inferred from DataModule). |
| `pretrain_weights` | `str \| None` | `"ibm-granite/granite-timeseries-ttm-r2"` | HuggingFace repo ID or local directory path. Set to `null` to initialize TTM from scratch. |
| `revision` | `str \| None` | `"auto"` | HuggingFace branch/revision name, or `"auto"` to resolve via `TTM_REVISION_CATALOG` (e.g., `"52-16-ft-r2.1"`, `"512-96-ft-r2.1"`, `"512-96-dec-512-r3"`). |
| `prefer_ft` | `bool` | `True` | When `revision: "auto"`, prefer fine-tuned (`ft`) r2.1 revisions over base revisions of the same shape. |
| `prefer_l1` | `bool` | `False` | When `revision: "auto"`, prefer L1-loss (`l1`) revisions. |
| `allow_context_padding` | `bool` | `True` | Allow `context_length < pretrained_context_length` by left-padding with masked zeros (`past_observed_mask = 0`). Raises `ValueError` if `False`. |
| `replace_head` | `bool` | `False` | Force re-initialization of `TinyTimeMixerForPredictionHead` (automatically triggered if `prediction_length > pretrained_prediction_length`). |
| `prediction_type` | `str` | `"autoregressive"` | `"autoregressive"` or `"teacher_forced"` (must be `"teacher_forced"` when fine-tuning). |
| `lora` | `bool` | `False` | Enable LoRA fine-tuning (requires `pretrain_weights`; defaults `target_modules` to `["fc1", "fc2", "attn_layer", "base_forecast_block"]`). |
| `lora_args` | `dict \| None` | `None` | LoRA hyperparameters (`r`, `alpha`, `dropout`, `target_modules`, `trainable_modules`). |
| `freeze_backbone` | `bool` | `False` | Freeze `propagator.backbone` and train only decoder + head (when `lora: False`). |
| `cache_dir` | `str \| None` | `None` | Custom HuggingFace Hub cache directory. |
| `local_files_only` | `bool` | `False` | Restrict HuggingFace loading strictly to local cached files (offline mode). |

#### Architecture & `TinyTimeMixerConfig` Override Options

Used when initializing from scratch (`pretrain_weights: null`) or as explicit config overrides when loading a pretrained checkpoint (`None` keeps the checkpoint's default, or the from-scratch fallback noted below):

| Option | Type | Default (`_OPTIONAL_ARGS` / From-Scratch Fallback) | Description |
| :--- | :--- | :--- | :--- |
| `patch_length` | `int \| None` | `None` / `min(8, max(1, context_length // 2))` | Patch size along the time axis (always strictly `< context_length` when `context_length > 1`). |
| `patch_stride` | `int \| None` | `None` / `patch_length` | Stride between consecutive patches. |
| `d_model` | `int \| None` | `None` / `16` | Encoder hidden dimension. |
| `num_layers` | `int \| None` | `None` / `3` | Number of encoder TTM mixer layers. |
| `expansion_factor` | `int \| None` | `None` / `2` | MLP hidden expansion factor in mixer blocks. |
| `dropout` | `float \| None` | `None` / `0.2` | Backbone/decoder dropout probability. |
| `head_dropout` | `float \| None` | `None` / `0.2` | Prediction head dropout probability. |
| `mode` | `str \| None` | `None` / `"common_channel"` | Backbone channel handling: `"common_channel"` (channel-independent) or `"mix_channel"` (cross-channel mixing; auto-sets `num_input_channels = target_dim`). |
| `decoder_num_layers` | `int \| None` | `None` / `2` | Number of TTM decoder layers. |
| `decoder_d_model` | `int \| None` | `None` / `max(8, d_model // 2)` | Decoder hidden dimension. |
| `decoder_adaptive_patching_levels` | `int \| None` | `None` / `0` | Adaptive patching levels inside the decoder. |
| `decoder_raw_residual` | `bool \| None` | `None` / `False` | Add raw input residual connection into the decoder. |
| `decoder_mode` | `str \| None` | `None` / `"common_channel"` | Decoder channel handling: `"common_channel"` or `"mix_channel"` (recommended for coupled multivariate CVs). |
| `use_decoder` | `bool \| None` | `None` / `True` | Whether to include the TTM decoder before the forecast head. |
| `adaptive_patching_levels` | `int \| None` | `None` / `0` | Multi-resolution adaptive patching levels in the encoder. |
| `resolution_prefix_tuning` | `bool \| None` | `None` / `False` | Enable frequency/resolution prefix token tuning (`freq_token`). |
| `scaling` | `str \| bool \| None` | `None` / `"std"` | Internal instance normalization mode (`"std"`, `"mean"`, or `False`/None). |
| `loss` | `str` | `"mse"` | Built-in TTM loss (`"mse"`, `"mae"`, `"pinball"`, etc.). |
| `multi_quantile_head` | `bool \| None` | `None` / `False` | Enable multi-quantile forecast head predicting `quantile_levels` (routes training loss through quantile/pinball loss and stays trainable when `lora: True`; compatible with `ModifiedQuantile` likelihood). |
| `quantile_levels` | `tuple[float, ...]` | `(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)` | Quantile levels predicted when `multi_quantile_head: True`. |

---

## Inherited Options (`CENetBase`)

All propagators inherit optimizer, learning rate, warmup, and scheduler options from `collective_encoder.models.neural_nets.base.CENetBase` (usually configured at the top level of the trainer YAML and forwarded automatically into `model_args`):

| Option | Type | Default | Inherited From | Description |
| :--- | :--- | :--- | :--- | :--- |
| `lrate` | `float` | `0.001` | `CENetBase` | Initial learning rate for the optimizer. |
| `weight_decay` | `float` | `0.0` | `CENetBase` | L2 / decoupled weight decay (applied only to $\ge 2$-D non-norm, non-embedding weight matrices across all `AutoregressivePropagatorBase` propagators). |
| `optimizer` | `str` | `"Adam"` | `CENetBase` | PyTorch optimizer name (e.g., `"Adam"`, `"AdamW"`, `"SGD"`). |
| `optimizer_args` | `dict \| None` | `None` | `CENetBase` | Additional keyword arguments forwarded to the optimizer constructor (e.g., `betas`, `eps`). |
| `lr_warmup` | `bool` | `False` | `CENetBase` | Enable linear/configured learning-rate warmup before the main scheduler. |
| `lr_warmup_args` | `dict \| None` | `None` | `CENetBase` | Warmup schedule parameters (e.g., `epochs`, `start_factor`). |
| `lr_scheduler` | `str \| None` | `None` | `CENetBase` | PyTorch LR scheduler name (e.g., `"ReduceLROnPlateau"`, `"CosineAnnealingLR"`). |
| `lr_scheduler_args` | `dict \| None` | `None` | `CENetBase` | Keyword arguments forwarded to `lr_scheduler` (e.g., `factor`, `patience`, `min_lr`, `T_max`). |

---

## Registering a New Propagator

1. Subclass `AutoregressivePropagatorBase`, set `_IDENTIFIER`, `_REQUIRED_ARGS`, and `_OPTIONAL_ARGS`, and implement `get_context_length()`, `get_prediction_length()`, `_rollout_step()`, `_default_point_prediction()`, `forward()`, `get_latent()`, and `extract_args_from_datamodule()`.
2. Register the identifier in [`surrogate_dynamics/propagators/__init__.py`](__init__.py) under `_BUILTINS` (kind `"models"`).
