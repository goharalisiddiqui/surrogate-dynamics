# Surrogate Dynamics (`surrogate_dynamics`)

A modular PyTorch and PyTorch Lightning framework built on top of `collective-encoder` for learning, fine-tuning, and rolling out probabilistic time-series surrogate models of molecular dynamics (MD) trajectories and general time-series datasets.

---

## Core Workflow

1. **Encode (via `collective-encoder`)**: Train a structural encoder-decoder (e.g., `BGE` / Bond Graph Encoder) to compress 3-D atomic conformations into compact latent representations.
2. **Prepare (`surrogate-dynamics-prepare`)**: Build contiguous latent or time-series sequence datasets (`ATOMISTIC_DARTS`, `DARTS_TIMESERIES`, `TIMESERIES`), save `datamodule.pth`, and inspect data diagnostics (`TIMESERIES` data analyser).
3. **Train / Fine-Tune (`surrogate-dynamics-train`)**: Train multivariate propagators (`DARTS` models like `TFTModel`, `TiDEModel`) or LoRA-finetune pretrained time-series foundation models (`TimesFM2p5Model`, `MOIRAI2`, `TTM`).
4. **Test (`surrogate-dynamics-test`)**: Evaluate windowed forecast accuracy and decode latent predictions back into physical/topological observables.
5. **Predict (`surrogate-dynamics-predict`)**: Run arbitrary-length free-running autoregressive rollouts with configurable probabilistic likelihoods/thermostat noise (`ModifiedQuantile`, `ModifiedGaussian`, per-dimension variance sampling) and evaluate long-trajectory physical fidelity (`GEOMETRY_DISTRIBUTION`, `MSM`, `TRANSFER_OPERATOR`, `INTERNAL_ENERGY`).

---

## Module Documentation Index

Every module folder under [`surrogate_dynamics/`](surrogate_dynamics/) contains a dedicated `README.md` detailing all implemented types, YAML config examples, and exhaustive option tables:

| Module | Documentation | Description |
| :--- | :--- | :--- |
| **`configs`** | [`surrogate_dynamics/configs/README.md`](surrogate_dynamics/configs/README.md) | Top-level CLI configuration defaults and debug overrides for `prepare`, `train`, `test`, and `predict`. |
| **`dataanalysers`** | [`surrogate_dynamics/dataanalysers/README.md`](surrogate_dynamics/dataanalysers/README.md) | `TimeseriesDataAnalyser` (`TIMESERIES`): trajectory plots, histograms, per-element topological distributions, and multi-species latent diagnostics. |
| **`datamodules`** | [`surrogate_dynamics/datamodules/README.md`](surrogate_dynamics/datamodules/README.md) | `TIMESERIES`, `UNIVARIATE_TIMESERIES`, `MULTIVARIATE_TIMESERIES`, `ATOMISTIC_TRAJECTORY`, and `HETEROGENEOUS_ATOMISTIC_TRAJECTORY` DataModules. |
| **`datareaders`** | [`surrogate_dynamics/datareaders/README.md`](surrogate_dynamics/datareaders/README.md) | `HuggingfaceReaderBase` and `GiftEvalReader` (`GIFT-EVAL`, `GIFT-EVAL-PRETRAIN`) streaming/caching readers. |
| **`datasets`** | [`surrogate_dynamics/datasets/README.md`](surrogate_dynamics/datasets/README.md) | `TimeseriesDataset` (`TIMESERIES`), `DartsTimeseriesDataset` (`DARTS_TIMESERIES`), and `AtomisticDarts` (`ATOMISTIC_DARTS`). |
| **`finetuning`** | [`surrogate_dynamics/finetuning/README.md`](surrogate_dynamics/finetuning/README.md) | Parameter-efficient fine-tuning (`LoRALinear`, `apply_lora_to_module`, `lora_args`, and `freeze_backbone`). |
| **`likelihoods`** | [`surrogate_dynamics/likelihoods/README.md`](surrogate_dynamics/likelihoods/README.md) | `ModifiedGaussianLikelihood`, `ModifiedQuantileRegression`, standard Darts likelihoods, inference noise strategies, and automatic per-dimension variance stats. |
| **`propagators`** | [`surrogate_dynamics/propagators/README.md`](surrogate_dynamics/propagators/README.md) | `AutoregressivePropagatorBase`, `DartsForecastingModel` (`DARTS`), `Moirai2` (`MOIRAI2`; also see [`propagators/moirai2/README.md`](surrogate_dynamics/propagators/moirai2/README.md)), and `TinyTimeMixer` (`TTM`). |
| **`testplotters`** | [`surrogate_dynamics/testplotters/README.md`](surrogate_dynamics/testplotters/README.md) | `TimeseriesSimplePlotter` (`SIMPLE`/`TIMESERIES`), `MSMPlotter` (`MSM`), `TransferOperatorPlotter` (`TRANSFER_OPERATOR`), `InternalEnergyPlotter` (`INTERNAL_ENERGY`), and `GeometryDistributionPlotter` (`GEOMETRY_DISTRIBUTION`). |

---

## CLI Entry Points

Defined in [`pyproject.toml`](pyproject.toml) and [`surrogate_dynamics/cli.py`](surrogate_dynamics/cli.py):

```bash
# Prepare and analyse a time-series / atomistic trajectory DataModule
surrogate-dynamics-prepare --config path/to/dmod_config.yaml [--debug]

# Train or LoRA-finetune a propagator model
surrogate-dynamics-train --config path/to/train_config.yaml [--debug]

# Evaluate a model on a test split with test_plotters
surrogate-dynamics-test --config path/to/test_config.yaml [--debug]

# Generate long autoregressive rollouts and run distribution/kinetic evaluators
surrogate-dynamics-predict --config path/to/predict_config.yaml [--debug]
```

---

## Installation & Requirements

Requires Python `>=3.12,<3.14` and `collective-encoder`. Install in editable mode from the repository root:

```bash
pip install -e .                 # Core installation
pip install -e ".[dev]"          # Development, testing & linting tools
pip install -e ".[openmm,umap]"  # Optional OpenMM internal energy & UMAP extras
```

Core dependencies (see [`pyproject.toml`](pyproject.toml)): `collective-encoder`, `darts==0.48.1`, `datasets`, `huggingface_hub`, `einops`, `jaxtyping`, `safetensors`, `torch`, `pytorch-lightning`.

---

## License

MIT License (see [`pyproject.toml`](pyproject.toml)). Vendored Moirai 2.0 components under [`surrogate_dynamics/propagators/moirai2/`](surrogate_dynamics/propagators/moirai2/README.md) and IBM Granite TinyTimeMixer components under [`surrogate_dynamics/propagators/ttm/`](surrogate_dynamics/propagators/ttm/__init__.py) retain their original Apache-2.0 licenses.
