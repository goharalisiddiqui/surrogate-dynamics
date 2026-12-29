# Moirai2 Propagator (`MOIRAI2`)

The `MOIRAI2` propagator wraps the pretrained **Moirai 2.0** (`Salesforce/moirai-2.0-R-*`) universal time-series forecasting foundation model for learning and propagating low-dimensional collective variable (CV) dynamics.

---

## Fine-Tuning Pretrained `Moirai2` Models with LoRA

Pretrained `Moirai2` checkpoints can be adapted to molecular dynamics trajectories using **Low-Rank Adaptation (LoRA)** via [`surrogate_dynamics.finetuning.lora`](../../finetuning/lora.py).

### 1. Model Arguments for Fine-Tuning

Under `model_args` in your training YAML configuration:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `pretrain_weights` | `str` | `None` | HuggingFace repo ID (e.g. `"Salesforce/moirai-2.0-R-small"`) or path to a local checkpoint. **Required** when `lora: True`, `lora_args` is provided, or `freeze_backbone: True`. |
| `prediction_type` | `str` | `"autoregressive"` | Defaults to `"autoregressive"` for evaluation; **must** be set to `"teacher_forced"` during fine-tuning. Using `"autoregressive"` during training raises a `ValueError` because training `DataLoader` batches are shuffled (`shuffle=True`) and `Moirai2` computes causal multi-quantile losses within each `(context_length + prediction_length)` window. |
| `lora` | `bool` | `False` | Enable LoRA fine-tuning on the pretrained `Moirai2Module` backbone. |
| `lora_args` | `dict` | `None` | Dictionary configuring LoRA hyperparameters, `target_modules`, and `trainable_modules` (implicitly enables `lora: True` if non-empty). |
| `freeze_backbone` | `bool` | `False` | When `True` (and `lora: False`), freezes the Transformer `encoder` and only trains `in_proj` and `out_proj`. |
| `cache_dir` | `str \| None` | `None` | Custom HuggingFace Hub cache directory forwarded to `Moirai2Module.from_pretrained`. |
| `local_files_only` | `bool` | `False` | Restrict HuggingFace Hub loading strictly to local cached files (offline HPC mode). |

---

### 2. `lora_args` Reference

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `r` | `int` | `8` | Rank $r$ of the low-rank update matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$. Larger $r$ increases capacity ($r = 4, 8, 16$). |
| `alpha` | `float` | `16.0` | Scaling factor $\alpha$; the low-rank update is scaled by $\alpha / r$. Typically set to $2 \times r$. |
| `dropout` | `float` | `0.0` | Dropout probability applied to the input of the LoRA branch before multiplying by $A$. |
| `target_modules` | `List[str]` | `DEFAULT_LORA_TARGET_MODULES` (`["q_proj", "k_proj", "v_proj", "out_proj", "query_proj", "key_proj", "value_proj", "qkv_proj", "out"]`) | Names (or suffixes) of `nn.Linear` submodules to wrap with [`LoRALinear`](../../finetuning/lora.py). In `Moirai2Module` this matches `q_proj`, `k_proj`, `v_proj`, and `out_proj`. Their pretrained weight $W_0$ is frozen and only the low-rank adapter matrices $B A$ are trained. |
| `trainable_modules` | `List[str]` | `[]` | Names (or suffixes) of submodules whose **full original parameters** are unfrozen (`requires_grad = True`) and trained directly with full-rank gradients alongside the LoRA adapters. Any submodule already wrapped as `LoRALinear` is automatically skipped so its frozen base weight is never unfrozen. |

---

### 3. `Moirai2Module` Architecture: Choosing `target_modules` vs. `trainable_modules`

Unlike standard HuggingFace NLP models (which name projections `q`, `v` or `c_attn`), `Moirai2Module` (`Salesforce/moirai-2.0-R-small`, **11,534,664** total parameters, `d_model=384`, 6 layers) is organized into three main stages:

#### A. Candidate `nn.Linear` Layers for `target_modules` (Low-Rank Adapted)

| Component | Module Path in `Moirai2Module` | Leaf Name (`target_modules`) | Dimensions (`in -> out`) | LoRA Params (`r=8`, 6 layers) | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Input Patch Head** | `in_proj.{hidden,output,residual}_layer` | `hidden_layer`, `output_layer`, `residual_layer` | `32 -> 384`, `384 -> 384` | `13,824` (`0.12%`) | Embeds raw input patches `[scaled_target, mask]` into `d_model` |
| **Grouped-Query Attention** | `encoder.layers.*.self_attn.{q,k,v,out}_proj` | `q_proj`, `k_proj`, `v_proj`, `out_proj` | `384 -> 384` (x4 per layer) | `147,456` (`1.28%`) | Controls temporal & cross-variate attention routing (**Default**) |
| **SwiGLU Feed-Forward** | `encoder.layers.*.ffn.{fc1,fc_gate,fc2}` | `fc1`, `fc_gate`, `fc2` | `384 -> 1024`, `1024 -> 384` | `245,760` (`2.13%`) | Non-linear feature transformation per token |
| **Output Quantile Head** | `out_proj.{hidden,output,residual}_layer` | `hidden_layer`, `output_layer`, `residual_layer` | `384 -> 384`, `384 -> 144` | `18,688` (`0.16%`) | Maps Transformer states to multi-step quantile predictions |

#### B. Candidate Modules for `trainable_modules` (Fully Unfrozen)

| Module Name | Class | Full Params (`%` of model) | When to Include in `trainable_modules` |
| :--- | :--- | :--- | :--- |
| `in_proj` | `ResidualBlock` | `160,896` (`1.39%`) | Unfreezes the entire input patch projection head (`32 -> 384`) for full-rank adaptation. |
| `out_proj` | `ResidualBlock` | `603,648` (`5.23%`) | Unfreezes the entire multi-quantile output projection head (`384 -> 144`) for full-rank adaptation. |
| `var_attn_bias` | `BinaryAttentionBias` | `72` (`<0.001%`) | Learned `nn.Embedding` bias distinguishing same-CV vs. cross-CV attention across the 6 layers. Cheap and effective for coupled multidimensional CVs. |
| `norm1`, `norm2`, `q_norm`, `k_norm`, `norm` | `RMSNorm` | `5,760` (`0.05%`) | Pre-norm and Q/K normalization scale parameters across the Transformer. |

#### C. Recommended Presets

1. **Pure Attention LoRA (Default, Lowest Overfitting Risk — `1.28%` trainable)**:
   - `target_modules: ["q_proj", "k_proj", "v_proj", "out_proj"]`
   - `trainable_modules: []`
2. **Attention + SwiGLU FFN LoRA (Higher Backbone Expressivity — `3.41%` trainable)**:
   - `target_modules: ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2", "fc_gate"]`
   - `trainable_modules: []`
3. **Attention LoRA + Full Input/Output Head Tuning (`7.91%` trainable)**:
   - `target_modules: ["q_proj", "k_proj", "v_proj", "out_proj"]`
   - `trainable_modules: ["in_proj", "out_proj"]`
   - *(Alternatively, to adapt `in_proj` and `out_proj` via LoRA instead of full unfreezing, add `"hidden_layer"`, `"output_layer"`, `"residual_layer"` to `target_modules` and leave `trainable_modules: []`, which uses only `0.28%` extra parameters.)*

---

### 4. Example Fine-Tuning Configuration

See [`ala2/configs/32_moira_finetuning.yaml`](../../../../ala2/configs/32_moira_finetuning.yaml) for a complete example on Alanine Dipeptide (`large_3`):

```yaml
debug: False
outpath: ./ala2/forecast/moirai_lora
outfolder: run
overwrite: False
nexp: 1
output_to_file: True
save_checkpoint: True
save_serial_model: False

# Trainer Settings
nepochs: 200
lrate: 0.0005
weight_decay: 0.0
nogpu: False

lr_scheduler: ReduceLROnPlateau
lr_scheduler_args:
    factor: 0.5
    patience: 10
    cooldown: 5
    min_lr: 0.00000001

# DataModule
load_datamodule: ./ala2/dmods/forecast/large_3

# Model Settings (Moirai2 with LoRA Fine-Tuning)
model_type: MOIRAI2
model_args:
    pretrain_weights: "Salesforce/moirai-2.0-R-small"
    context_length: 16
    prediction_length: 8
    target_dim: 32
    prediction_type: teacher_forced

    # LoRA Fine-Tuning Settings (only valid when pretrain_weights is specified)
    lora: True
    lora_args:
        r: 8
        alpha: 16.0
        dropout: 0.05
        target_modules:
            - q_proj
            - k_proj
            - v_proj
            - out_proj
        trainable_modules:
            - in_proj
            - out_proj
```

Run fine-tuning with:
```bash
surrogate-dynamics-train --config ala2/configs/32_moira_finetuning.yaml
```

---

## Attribution & License

*NOTE*: All code in this folder are copied from the [uni2ts](https://github.com/SalesforceAIResearch/uni2ts) repository at [this](https://github.com/SalesforceAIResearch/uni2ts/commit/cfd46d4510ed8896f263116f32928eede05b0a75) commit. The original license is included below.


Copyright (c) 2024, Salesforce, Inc.
SPDX-License-Identifier: Apache-2

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
