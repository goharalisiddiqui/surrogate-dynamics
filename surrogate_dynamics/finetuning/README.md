# `surrogate_dynamics.finetuning`

Parameter-Efficient Fine-Tuning (PEFT) utilities for adapting pretrained time-series foundation models (`DARTS` foundation models such as TimesFM 2.5 / TimesFM 3 / Chronos-2 / PatchTST-FM, `MOIRAI2`, and `TTM`) to molecular dynamics trajectories with minimal trainable parameters.

---

## Implemented Components

| Component | Kind | Source File | Summary |
| :--- | :--- | :--- | :--- |
| `LoRALinear` | `torch.nn.Module` | [`lora.py`](lora.py) | Wraps and freezes a pretrained `nn.Linear` layer ($W_0, b_0$) and adds a trainable low-rank update $\frac{\alpha}{r} B (A (\mathrm{dropout}(x)))$, with `.merge()` / `.unmerge()` for zero-overhead inference. |
| `apply_lora_to_module` | function | [`lora.py`](lora.py) | Freezes all weights of a module, replaces matching `nn.Linear` layers in-place with `LoRALinear`, optionally unfreezes full-rank submodules (`trainable_modules`), and returns a parameter summary dict. |
| `DEFAULT_LORA_TARGET_MODULES` | `list[str]` | [`lora.py`](lora.py) | Default projection layer names targeted when `target_modules` is omitted: `["q_proj", "k_proj", "v_proj", "out_proj", "query_proj", "key_proj", "value_proj", "qkv_proj", "out"]`. |

---

## Configuration Usage

LoRA is configured directly inside `model_args` for any supported propagator (`DARTS` with a `FoundationModel`, `MOIRAI2`, or `TTM`). During fine-tuning, **`prediction_type` must be set to `teacher_forced`** because training batches are shuffled across windows.

```yaml
model_type: DARTS   # or MOIRAI2, TTM
model_args:
    darts_model_name: TimesFM2p5Model
    darts_model_args:
        input_chunk_length: 128
        output_chunk_length: 16
        enable_finetuning: True
    prediction_type: teacher_forced

    # Parameter-Efficient Fine-Tuning
    lora: True
    lora_args:
        r: 16
        alpha: 32.0
        dropout: 0.05
        target_modules:
            - qkv_proj
            - out
        trainable_modules:
            - output_projection_quantiles
            - output_projection_point
```

Alternatively, to freeze the pretrained backbone and train only its input/output heads without LoRA adapters:

```yaml
model_args:
    # ...
    prediction_type: teacher_forced
    lora: False
    freeze_backbone: True
```

---

## `lora_args` Exhaustive Option Reference

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `r` | `int` | `8` | Positive integer LoRA rank $r$. Determines adapter dimensions $A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ (Kaiming-uniform init) and $B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$ (zero init, so $\Delta W = 0$ at step 0). |
| `alpha` | `float` | `16.0` | Scaling numerator $\alpha$. The adapter output is scaled by $\alpha / r$ (commonly set to $2 \times r$). |
| `dropout` | `float` | `0.0` | Dropout probability in `[0.0, 1.0)` applied to the input of the LoRA branch before multiplying by $A$. |
| `target_modules` | `str \| list[str] \| None` | `DEFAULT_LORA_TARGET_MODULES` *(or model-specific default in `TTM`)* | Leaf names, dotted module suffixes (e.g., `"self_attn.q_proj"`), or exact paths of `nn.Linear` layers to wrap with `LoRALinear`. Special wildcards `"all"`, `"all_linear"`, or `"*"` wrap **every** `nn.Linear` layer in the module. Raises `ValueError` if zero layers match. |
| `trainable_modules` | `str \| list[str] \| None` | `None` | Optional module name(s) or dotted suffixes whose **full original weights** are unfrozen (`requires_grad = True`) alongside LoRA adapters (e.g., `["in_proj", "out_proj"]` for `MOIRAI2`, or `["output_projection_quantiles"]` for TimesFM 2.5). Any `LoRALinear.base_layer` inside a matched parent module remains strictly frozen. |

---

## Propagator-Specific Defaults & Notes

| Propagator | Valid For | Default `target_modules` | `freeze_backbone: True` Keeps Trainable |
| :--- | :--- | :--- | :--- |
| `DARTS` | Pretrained Darts `FoundationModel` subclasses (`TimesFM2p5Model`, `TimesFM3Model`, `Chronos2Model`, `PatchTSTFMModel`, etc.); automatically sets `enable_finetuning: True` | `DEFAULT_LORA_TARGET_MODULES` (`["q_proj", "k_proj", "v_proj", "out_proj", "query_proj", "key_proj", "value_proj", "qkv_proj", "out"]`) | `pre_transformer_resblock`, `output_head`, `tokenizer`, `output_projection_point`, `output_projection_quantiles` (whichever exist on the foundation module). |
| `MOIRAI2` | Only when `pretrain_weights` is set | `DEFAULT_LORA_TARGET_MODULES` (matches `q_proj`, `k_proj`, `v_proj`, `out_proj` in `Moirai2Module`) | All parameters outside `propagator.encoder` (`in_proj`, `out_proj`, norms). See [`propagators/moirai2/README.md`](../propagators/moirai2/README.md) for detailed layer dimensions and presets. |
| `TTM` | Only when `pretrain_weights` is set | `["fc1", "fc2", "attn_layer", "base_forecast_block"]` (`DEFAULT_TTM_LORA_TARGET_MODULES`) | All parameters outside `propagator.backbone` (decoder and prediction head). |

---

## Programmatic Usage (`LoRALinear` & `apply_lora_to_module`)

### `LoRALinear(base_layer, r=8, alpha=16.0, dropout=0.0)`
- **`base_layer`** (`nn.Linear`, required): Linear layer to freeze and wrap.
- **`r`** (`int`, default `8`): Rank ($> 0$).
- **`alpha`** (`float`, default `16.0`): Scaling factor.
- **`dropout`** (`float`, default `0.0`): Dropout in `[0.0, 1.0)`.
- **Methods**:
  - `reset_lora_parameters()`: Re-initializes `lora_A` (Kaiming uniform) and `lora_B` (zeros).
  - `merge()`: Folds $\frac{\alpha}{r} B A$ into `base_layer.weight` in-place for zero-overhead inference and persists the merged flag in a registered `_merged` state-dict buffer so checkpoint reloads never double-apply the adapter.
  - `unmerge()`: Subtracts $\frac{\alpha}{r} B A$ from `base_layer.weight` to resume adapter training.

### `apply_lora_to_module(module, r=8, alpha=16.0, dropout=0.0, target_modules=None, trainable_modules=None)`
Skips any submodule descending from an already-wrapped `LoRALinear` (preventing double-wrapping of `base_layer`) and returns a summary `dict` containing:
- `replaced_layers` (`list[str]`): Dotted paths of wrapped `nn.Linear` layers.
- `unfrozen_modules` (`list[str]`): Dotted paths of modules unfrozen via `trainable_modules`.
- `trainable_params` (`int`), `total_params` (`int`), `trainable_pct` (`float`).
