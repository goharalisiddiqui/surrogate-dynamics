# `surrogate_dynamics.configs`

Default and debug YAML configuration templates merged by the four `surrogate-dynamics` CLI entry points:

| CLI Command | Underlying Runner | Default Config | Debug Override (`--debug`) |
| :--- | :--- | :--- | :--- |
| `surrogate-dynamics-prepare --config <cfg.yaml> [--debug]` | [`prepare_dmod.py`](../prepare_dmod.py) (`collective_encoder.prepare_dmod`) | *(uses `collective_encoder` dmod defaults)* | *(uses `collective_encoder` dmod debug)* |
| `surrogate-dynamics-train --config <cfg.yaml> [--debug]` | [`trainer.py`](../trainer.py) (`collective_encoder.trainer`) | *(uses `collective_encoder` trainer defaults)* | *(uses `collective_encoder` trainer debug)* |
| `surrogate-dynamics-test --config <cfg.yaml> [--debug]` | [`tester.py`](../tester.py) (`collective_encoder.tester`) | *(uses `collective_encoder` tester defaults)* | *(uses `collective_encoder` tester debug)* |
| `surrogate-dynamics-predict --config <cfg.yaml> [--debug]` | [`predictor.py`](../predictor.py) | [`predictor/defaults.yaml`](predictor/defaults.yaml) | [`predictor/debug.yaml`](predictor/debug.yaml) |

Every run recursively merges `defaults.yaml` <- `<user_config.yaml>` <- `debug.yaml` (when `--debug` or `debug: True` is set), creates `<outpath>/<outfolder>_<nexp>/`, copies `run_config.yaml`, and logs to `run.log` (plus `out.txt` when `output_to_file: True`).

---

## 1. Common Top-Level Run Lifecycle Options (All Stages)

| Option | Type | Default | Required | Description |
| :--- | :--- | :--- | :--- | :--- |
| `outpath` | `str` | `./dmods` (`dmod`) / `./train_runs` (`trainer`) / *(required in `predictor`)* | Yes | Parent directory where `<outfolder>_<nexp>` is created. |
| `outfolder` | `str` | `ver` (`dmod`) / `run` (`trainer`, `predictor`) | Yes | Run directory name prefix. |
| `nexp` | `int` | `1` | Yes | Experiment integer suffix (`<outfolder>_<nexp>`). |
| `overwrite` | `bool` | `False` | Yes | Allow overwriting an existing `<outfolder>_<nexp>` directory. |
| `output_to_file` | `bool` | `False` | Yes (`dmod`/`trainer`) | Redirect stdout/stderr to `<run_dir>/out.txt`. |
| `debug` | `bool` | `False` | No | Apply `debug.yaml` overrides (equivalent to passing `--debug` on the CLI). |

---

## 2. DataModule Preparation (`dmod/defaults.yaml`)

Used with `surrogate-dynamics-prepare` to build and save `<run_dir>/datamodule.pth` and run `data_analysers`.

```yaml
outpath: ./md17/dmods/forecast
outfolder: ver
nexp: 1
overwrite: False
output_to_file: True

datamodule_type: HETEROGENEOUS_ATOMISTIC_TRAJECTORY
datamodule_args:
    train_size: 10000
    validation_size: 1000
    test_size: 1000
    batch_size: 128
    context_length: 128
    prediction_length: 16
    # See surrogate_dynamics/datamodules/README.md for full options
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `precision` | `str` | `"fp64"` | Tensor precision used when constructing and saving `datamodule.pth`: `"fp64"` (64-bit), `"fp32"` (32-bit, ~2× smaller disk/RAM), or `"bf16"` (stores tensors in `float32` for `bf16-mixed` training). |
| `datamodule_type` | `str` | *(required)* | Registered DataModule identifier (see [`datamodules/README.md`](../datamodules/README.md)). |
| `datamodule_args` | `dict` | `{}` | Configuration dictionary for the DataModule, its datareader(s), dataset, labeler, and `data_analysers`. |
| `load_datamodule` | `str \| None` | `None` | Optional path to an existing prepared DataModule directory (e.g., to re-run `data_analysers` on an existing `datamodule.pth`). |

---

## 3. Training & Fine-Tuning (`trainer/defaults.yaml`)

Used with `surrogate-dynamics-train` to train a propagator from scratch or fine-tune a pretrained foundation model (e.g., LoRA on `TimesFM2p5Model`, `MOIRAI2`, or `TTM`).

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `nepochs` | `int` | `50` | Maximum number of training epochs. |
| `precision` | `str` | `"fp64"` | Numerical training precision: `"fp64"` (64-bit, Lightning `"64-true"`), `"fp32"` (32-bit, Lightning `"32-true"`, enables TF32 Tensor Cores on CUDA), or `"bf16"` (Lightning `"bf16-mixed"` with FP32 master weights & AdamW states + BF16 autocast compute; `"bf16-true"` is also accepted explicitly). |
| `accumulate_grad_batches` | `int \| dict[int, int]` | `1` | Number of micro-batches to accumulate gradients over before each optimizer step (or a PyTorch Lightning `{start_epoch: factor}` schedule dict). `EMACallback` automatically updates once per optimizer step. |
| `lrate` | `float` | `0.001` | Initial learning rate forwarded into `model_args`. |
| `weight_decay` | `float` | `0.0` | Optimizer weight decay forwarded into `model_args`. |
| `optimizer` | `str` | `"Adam"` | Optimizer name (from `CENetBase`, e.g., `"Adam"`, `"AdamW"`). |
| `optimizer_args` | `dict \| None` | `None` | Extra optimizer keyword arguments. |
| `lr_scheduler` | `str \| None` | `null` | PyTorch learning rate scheduler name (e.g., `"ReduceLROnPlateau"`, `"CosineAnnealingLR"`). |
| `lr_scheduler_args` | `dict \| None` | `None` | Arguments forwarded to `lr_scheduler`. |
| `lr_warmup` | `bool` | `False` | Enable learning-rate warmup. |
| `lr_warmup_args` | `dict \| None` | `None` | Warmup configuration dictionary (`epochs`, `start_factor`). |
| `ema` | `bool` | `False` | Enable Exponential Moving Average (`EMACallback`) of model weights during training and validation checkpointing. |
| `ema_args` | `dict \| None` | `None` | Keyword arguments forwarded to `EMACallback` (e.g., `decay`). |
| `gradient_clip` | `bool` | `False` | Enable gradient clipping in PyTorch Lightning `Trainer`. |
| `gradient_clip_args` | `dict \| None` | `None` | Gradient clipping settings (`val`, `algorithm`). |
| `early_stopping` | `bool` | `True` | Enable `EarlyStopping` monitoring `val_loss` when validation data is non-empty. |
| `early_stopping_args` | `dict \| None` | `None` | Early stopping parameters (`patience`, `min_delta`). |
| `logger` | `str \| None` | `"csv"` | Experiment logger (`"csv"` for local `CSVPlotLogger`, or `"wandb"` for `WandbLogger` + `CSVPlotLogger`). |
| `logger_args` | `dict \| None` | `None` | Keyword arguments forwarded to the configured logger (e.g., `project`, `entity` for `"wandb"`). |
| `seed` | `int \| None` | `None` | Optional random seed applied for reproducible training runs. |
| `normIn` | `bool` | `False` | Enable DataModule-based input normalization inside the model *(must be `False` for `MOIRAI2` and `TTM`, which use internal scaling)*. |
| `nogpu` | `bool` | `False` | Force CPU execution even if CUDA GPUs are available. |
| `export_latent` | `bool` | `False` | Export latent arrays after training. |
| `save_metatomic` | `bool` | `False` | Export a metatomic TorchScript model after training when supported by the dataset. |
| `load_datamodule` | `str \| None` | `None` | Path to a prepared DataModule run directory containing `datamodule.pth`. When set, only `batch_size`, `val_batch_size`, `test_batch_size`, `num_workers`, `persistent_workers`, `lag`, and `symmetric_lag` may be overridden in `datamodule_args`. |
| `model_type` *(alias: `network_type`)* | `str` | *(required)* | Registered propagator identifier (`DARTS`, `MOIRAI2`, `TTM`; see [`propagators/README.md`](../propagators/README.md)). |
| `model_args` *(alias: `network_args`)* | `dict` | `{}` | Model configuration dictionary. |
| `test_plotters` | `list[dict] \| dict \| None` | `None` | Optional test plotters executed after training finishes (see [`testplotters/README.md`](../testplotters/README.md)). |

---

## 4. Long-Trajectory Autoregressive Prediction (`predictor/defaults.yaml`)

Used with `surrogate-dynamics-predict` ([`predictor.py`](../predictor.py)) to run arbitrary-length free-running autoregressive rollouts starting from a warmup window in `load_datamodule`, stream rollout chunks to `test_plotters`, and save `prediction.npy`, `warmup.npy`, `metrics.yaml`, and resolved `run_config.yaml` inside `<run_dir>`.

```yaml
outpath: ./md17/forecast/timesfm_lora/run_2/predict_runs
outfolder: malonaldehyde
nexp: 1
overwrite: False
output_to_file: True

load_model: ./md17/forecast/timesfm_lora/run_2
load_datamodule: ./md17/dmods/forecast/malonaldehyde_2

predict_steps: 10000
include_warmup: False

likelihood: ModifiedQuantile
likelihood_args:
    noise:
        type: variance_by_dimension_mean
        args:
            mu_data_file: auto
            variance_mode: diff
            scale_factor: 0.5
            use_median: True

test_plotters:
    - tester_type: GEOMETRY_DISTRIBUTION
      tester_args:
          reference_split: predict
          reference_mode: both
          plot_per_element: True
```

### Predictor-Specific Options (`predictor/defaults.yaml`)

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `load_datamodule` | `str` | *(required)* | Path to a prepared DataModule directory supplying the initial warmup context window (prioritizes `predict_data`, falling back to `test_data` -> `val_data` -> `train_data`) and optional reference geometry. |
| `load_model` *(alias: `load_network`)* | `str \| None` | `null` | Path to a trained run directory (auto-resolves `checkpoints/{best,saved,last,*.ckpt}`) or explicit `.ckpt` file. If `null`, instantiates a fresh/zero-shot model from `model_type` + `model_args`. |
| `model_type` *(alias: `network_type`)* | `str \| None` | `null` | Model identifier used when `load_model` is `null` (or if `run_config.yaml` is absent). |
| `model_args` *(alias: `network_args`)* | `dict` | `{}` | Model arguments for zero-shot instantiation or non-`normIn` overrides merged onto a loaded checkpoint's `args`. (`prediction_type` is automatically forced to `"autoregressive"`.) |
| `predict_steps` | `int` | `1000` | Total number of future rollout steps to generate (also checks `inference_args.predict_steps` if omitted). |
| `include_warmup` | `bool` | `False` | If `True`, prepends the initial `context_length` warmup frames to `prediction.npy` and passes them to `test_plotters`. |
| `nogpu` | `bool` | `False` | Force CPU execution even when CUDA GPUs are available. When `False` (default), automatically moves the loaded model to CUDA if available. |
| `precision` | `str \| None` | `null` | Inference precision: `"fp64"`, `"fp32"`, or `"bf16"` (runs rollout under `torch.autocast(..., dtype=torch.bfloat16)` with FP32 weights; `"bf16-true"` is also accepted). When `null`, inherits `precision` from `load_model`'s `run_config.yaml` (defaulting to `"fp64"`). |
| `likelihood` | `str \| dict \| None` | `null` | Optional inference-time likelihood override applied via `model.set_likelihood()` without retraining (see [`likelihoods/README.md`](../likelihoods/README.md)). |
| `likelihood_args` | `dict \| None` | `null` | Arguments for `likelihood`. Supports `mu_data_file: "auto"` (and `var_data_file: "auto"`) to compute per-dimension variance automatically from `load_datamodule`. |
| `inference_settings` | `dict` | `{}` | Optional runtime inference settings forwarded to `model.set_inference_settings(**inference_settings)`. |
| `test_plotters` | `list[dict] \| dict \| None` | `null` | Test plotters run on the generated rollout. Must **not** specify `labels_selection`, `decoded_values` with `source_dict: "labels"`, or `labels:*` references (validated before execution). |

---

## 5. Debug Mode Overrides (`debug.yaml`)

Passing `--debug` (or `debug: True`) applies fast smoke-test overrides (`dmod` and `trainer` use `collective_encoder`'s built-in `debug.yaml` files; `predictor` uses `surrogate_dynamics/configs/predictor/debug.yaml`):
- **`predictor/debug.yaml`**: `outfolder: "debug_predictor"`, `nexp: 0`, `overwrite: true`, `output_to_file: false`, `predict_steps: 100`.
