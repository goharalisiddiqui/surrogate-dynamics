# `surrogate_dynamics.likelihoods`

Probabilistic likelihood models and inference-time stochastic sampling strategies for time-series propagators. Defines the `"likelihoods"` plugin kind in `collective_encoder.common.registry` (base class: `darts.utils.likelihood_models.torch.TorchLikelihood`) and registers both custom `surrogate_dynamics` likelihoods (with configurable rollout noise/thermostat injection) and all standard Darts likelihoods in [`__init__.py`](__init__.py).

---

## Registered Modules

### 1. Custom `surrogate_dynamics` Likelihoods (With Configurable Noise Injection)

| Identifier / Aliases | Class | Source File | Resolver Defaults (`_DEFAULT_ARGS`) | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `Gaussian`, `GAUSSIAN`, `ModifiedGaussian`, `MODIFIED_GAUSSIAN`, `ModifiedGaussianLikelihood` | `ModifiedGaussianLikelihood` | [`modified_gaussian.py`](modified_gaussian.py) | `prior_mu: None`, `prior_sigma: None`, `beta_nll: 0.0` | Extends Darts `GaussianLikelihood` with inference noise sampling strategies (`fixed_variance`, `scaled_variance`, `variance_by_dimension_mean`, `variance_by_dimension_sample`). |
| `Quantile`, `QUANTILE`, `ModifiedQuantile`, `MODIFIED_QUANTILE`, `ModifiedQuantileRegression` | `ModifiedQuantileRegression` | [`modified_quantile.py`](modified_quantile.py) | `quantiles: [0.1, 0.5, 0.9]` *(auto-synced to foundation model quantiles on `DARTS`/`MOIRAI2`/`TTM` when omitted)* | Extends Darts `QuantileRegression` with inverse-CDF sampling and noise/spread strategies (`fixed_variance`, `scaled_variance`/`scaled_spread`, `variance_by_dimension_mean`, `variance_by_dimension_sample`). |

### 2. Standard Darts Likelihoods (Registered in [`__init__.py`](__init__.py) & [`resolver.py`](resolver.py))

All standard `darts.utils.likelihood_models` classes can also be selected directly by name (or class name):

| Identifiers / Aliases | Darts Class | Resolver Defaults |
| :--- | :--- | :--- |
| `DARTS_GAUSSIAN`, `GaussianLikelihood` | `GaussianLikelihood` | Darts defaults |
| `DARTS_QUANTILE`, `QuantileRegression` | `QuantileRegression` | Darts defaults |
| `Laplace`, `LAPLACE`, `LaplaceLikelihood` | `LaplaceLikelihood` | `prior_mu: None, prior_b: None` |
| `LogNormal`, `LOGNORMAL`, `LogNormalLikelihood` | `LogNormalLikelihood` | `prior_mu: None, prior_sigma: None` |
| `Bernoulli`, `BernoulliLikelihood` | `BernoulliLikelihood` | Darts defaults |
| `Beta`, `BetaLikelihood` | `BetaLikelihood` | Darts defaults |
| `Cauchy`, `CauchyLikelihood` | `CauchyLikelihood` | Darts defaults |
| `ContinuousBernoulli`, `ContinuousBernoulliLikelihood` | `ContinuousBernoulliLikelihood` | Darts defaults |
| `Dirichlet`, `DirichletLikelihood` | `DirichletLikelihood` | Darts defaults |
| `Exponential`, `ExponentialLikelihood` | `ExponentialLikelihood` | Darts defaults |
| `Gamma`, `GammaLikelihood` | `GammaLikelihood` | Darts defaults |
| `Geometric`, `GeometricLikelihood` | `GeometricLikelihood` | Darts defaults |
| `Gumbel`, `GumbelLikelihood` | `GumbelLikelihood` | Darts defaults |
| `HalfNormal`, `HalfNormalLikelihood` | `HalfNormalLikelihood` | Darts defaults |
| `NegativeBinomial`, `NegativeBinomialLikelihood` | `NegativeBinomialLikelihood` | Darts defaults |
| `Poisson`, `PoissonLikelihood` | `PoissonLikelihood` | Darts defaults |
| `Weibull`, `WeibullLikelihood` | `WeibullLikelihood` | Darts defaults |

### 3. Resolution & Variance Utilities

| Utility | Source File | Summary |
| :--- | :--- | :--- |
| `likelihood_resolver` (`LikelihoodResolver`) | [`resolver.py`](resolver.py) | Instantiates a `TorchLikelihood` from a string identifier (case-insensitive), a dict `{"type": ..., "args": ...}`, or an existing instance. |
| `compute_per_dimension_variance`, `extract_trajectories_from_datamodule` | [`variance_stats.py`](variance_stats.py) | Computes per-dimension variance vectors (`mu_var`, `var_of_var`) from a DataModule split (`mode: "diff" | "marginal" | "window_mean"`) and persists `.npy` files for anisotropic rollout noise. |

---

## Configuration Usage

Likelihoods can be configured in two places:
1. **During training/testing** under `model_args`:
   ```yaml
   model_type: DARTS
   model_args:
       darts_model_name: TFTModel
       darts_model_args:
           input_chunk_length: 128
           output_chunk_length: 16
       likelihood: Quantile
       likelihood_args:
           quantiles: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
   ```
2. **At prediction / rollout time (`surrogate-dynamics-predict`)** at the top level of the predictor YAML (overrides the checkpoint's likelihood without retraining, and automatically synchronizes `user_quantile_indices` on Darts foundation models like TimesFM 2.5):
   ```yaml
   # Example A: Quantile inverse-CDF sampling with scaled quantile spread
   likelihood: ModifiedQuantile
   likelihood_args:
       quantiles: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
       noise:
           type: scaled_spread
           args:
               scale_factor: 1.0

   # Example B: Anisotropic per-dimension innovation noise (auto-computed from datamodule)
   likelihood: ModifiedQuantile
   likelihood_args:
       noise:
           type: variance_by_dimension_mean
           args:
               mu_data_file: auto       # auto-computed & saved to <run_dir>/dim_variance_mu.npy
               variance_mode: diff      # "diff" | "marginal" | "window_mean"
               split: auto              # "auto" | "predict" | "train" | "val" | "test"
               scale_factor: 0.5
               use_median: True
   ```

---

## 1. `ModifiedGaussianLikelihood` (`Gaussian` / `ModifiedGaussian`)

Defined in [`modified_gaussian.py`](modified_gaussian.py). Inherits from `darts.utils.likelihood_models.GaussianLikelihood`.

### Constructor / `likelihood_args` Options

| Option | Type | Default (`__init__` / Resolver) | Description |
| :--- | :--- | :--- | :--- |
| `prior_mu` | `float \| Tensor \| None` | `None` | Prior mean for Gaussian regularization (`None` disables KL prior). |
| `prior_sigma` | `float \| Tensor \| None` | `None` | Prior standard deviation for Gaussian regularization (`None` disables KL prior). |
| `prior_strength` | `float` | `1.0` | Weight of the prior regularization term in NLL loss when `prior_mu`/`prior_sigma` are set. |
| `beta_nll` | `float` | `0.0` | $\beta$-NLL exponent weighting the gradient by $\sigma^{2\beta}$ (`0.0` = standard NLL, `0.5` = balanced, `1.0` = MSE-like gradient weighting). |
| `noise` | `dict \| None` | `None` | Optional inference-time sampling config `{"type": "<strategy>", "args": {...}}`. When `None`, samples from $\mathcal{N}(\mu, \sigma)$. |

---

## 2. `ModifiedQuantileRegression` (`Quantile` / `ModifiedQuantile`)

Defined in [`modified_quantile.py`](modified_quantile.py). Inherits from `darts.utils.likelihood_models.QuantileRegression`.

### Constructor / `likelihood_args` Options

| Option | Type | Default (`__init__` / Resolver) | Description |
| :--- | :--- | :--- | :--- |
| `quantiles` | `list[float] \| None` | Darts default / `[0.1, 0.5, 0.9]` | Monotonically increasing quantile levels in `(0, 1)` (typically centered around `0.5`). On Darts foundation models (`TimesFM2p5Model`, `TimesFM3Model`, `Chronos2Model`, `PatchTSTFMModel`), `Moirai2`, and multi-quantile `TTM`, omitting `quantiles` automatically selects the model's full pretrained quantile set. |
| `noise` | `dict \| None` | `None` | Optional inference-time sampling config `{"type": "<strategy>", "args": {...}}`. When `None`, samples via `_sample_quantiles()` (dtype-preserving uniform inverse-CDF interpolation with 1-quantile support). |

---

## 3. Inference Noise Sampling Strategies (`likelihood_args.noise`)

Both `ModifiedGaussianLikelihood` and `ModifiedQuantileRegression` accept `noise: {type: <strategy>, args: {...}}`.

| `noise.type` | Supported By | Formula / Behavior | `noise.args` Options |
| :--- | :--- | :--- | :--- |
| `fixed_variance` | `Gaussian`, `Quantile` | Draws $\mathcal{N}(\text{base}, \sqrt{\text{variance}})$. For `Gaussian`, $\text{base}=\mu$. For `Quantile`, $\text{base}$ is the median quantile if `use_median: True`, else an inverse-CDF sample. | **`variance`** (`float`, **required**): Constant isotropic variance.<br>`use_median` (`bool`, default `False`, `Quantile` only): Add noise to $q_{0.5}$ instead of inverse-CDF sample. |
| `scaled_variance` *(alias: `scaled_spread` on `Quantile`)* | `Gaussian`, `Quantile` | For `Gaussian`: $\mathcal{N}(\mu, \sigma \cdot \text{scale\_factor})$.<br>For `Quantile`: scales all quantile offsets around the median by `scale_factor` ($q'_k = q_{0.5} + (q_k - q_{0.5})\cdot s$) and samples via inverse-CDF interpolation. | **`scale_factor`** (`float`, **required**): Multiplicative scale applied to predicted std / quantile spread. |
| `variance_by_dimension_mean` | `Gaussian`, `Quantile` | Loads a 1-D `(D,)` per-dimension variance vector `mu_data` from `mu_data_file`, multiplies by `scale_factor` (`scale_factor=0.0` adds zero noise), clips $\ge 0$, and samples $\mathcal{N}(\text{base}, \sqrt{\text{var}_d})$. | **`mu_data_file`** (`str`, **required**; supports `"auto"` or `null` in `surrogate-dynamics-predict`): Path to `(D,)` `.npy` variance file.<br>`scale_factor` (`float`, default `1.0`): Global multiplier on per-dimension variance (`0.0` disables added noise).<br>`use_median` (`bool`, default `False`, `Quantile` only).<br>`variance_mode` (`str`, default `"diff"`, `predict` `"auto"` only): `"diff"`, `"marginal"`, or `"window_mean"`.<br>`split` (`str`, default `"auto"`, `predict` `"auto"` only): DataModule split used for variance stats. |
| `variance_by_dimension_sample` | `Gaussian`, `Quantile` | Draws a random per-dimension variance $\tilde{v}_d \sim \mathcal{N}(\mu_{v,d}, \sqrt{\mathrm{var}_{v,d}}) \cdot \text{scale\_factor}$ (clipped $\ge 0$; `scale_factor=0.0` adds zero noise) from `mu_data_file` and `var_data_file` (cached in memory by path + mtime), then samples $\mathcal{N}(\text{base}, \sqrt{\tilde{v}_d})$. | **`mu_data_file`** (`str`, **required**; supports `"auto"` in `predict`): Path to `(D,)` mean variance `.npy`.<br>**`var_data_file`** (`str`, **required**; supports `"auto"` in `predict`): Path to `(D,)` variance-of-variance `.npy`.<br>`scale_factor` (`float`, default `1.0`).<br>`seed` (`int`, optional): Optional seed for isolated NumPy RNG.<br>`use_median` (`bool`, default `False`, `Quantile` only).<br>`variance_mode`, `split` (for `"auto"` in `predict`). |

---

## 4. Per-Dimension Variance Computation (`variance_stats.py`)

When `mu_data_file: "auto"` (or omitted) is used in `surrogate-dynamics-predict`, `_prepare_likelihood_args_for_prediction()` calls `compute_per_dimension_variance()` automatically, rescales by `model.Range` if `normIn: True`, and saves `dim_variance_mu.npy` (and `dim_variance_var.npy` for `variance_by_dimension_sample`) inside the prediction run directory.

### `compute_per_dimension_variance()` Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `datamodule` | `BaseDataModule` | *(required)* | DataModule providing reference trajectory windows. |
| `mode` | `str` | `"diff"` | `"diff"`: 1-step innovation variance $\mathrm{Var}(z_{t+1,d} - z_{t,d})$ computed strictly inside contiguous windows (recommended for rollouts).<br>`"marginal"`: global marginal variance $\mathrm{Var}(z_{t,d})$.<br>`"window_mean"`: mean of per-window variances. |
| `split` | `str` | `"auto"` | Split to inspect (`"auto"`, `"predict"`, `"train"`, `"val"`, `"test"`). |
| `split_priority` | `Sequence[str]` | `("predict", "train", "val", "test")` | Lookup order when `split="auto"`. |
| `norm_range` | `array-like \| None` | `None` | Optional feature scale vector; divides `mu_var` by `norm_range**2` and `var_of_var` by `norm_range**4`. |
| `min_variance` | `float` | `1e-8` | Numerical lower bound on `mu_var`. |
| `save_path` | `str \| None` | `None` | Optional `.npy` path to save `mu_var`. |
| `save_var_path` | `str \| None` | `None` | Optional `.npy` path to save `var_of_var`. |

---

## Inherited Options

`ModifiedGaussianLikelihood` and `ModifiedQuantileRegression` inherit directly from Darts `TorchLikelihood` subclasses (`GaussianLikelihood` and `QuantileRegression`) rather than `CEModule`, so all supported constructor options are listed directly in Sections 1 and 2 above.

---

## Registering a New Likelihood

1. Subclass `darts.utils.likelihood_models.torch.TorchLikelihood` (or `GaussianLikelihood` / `QuantileRegression`), define `_IDENTIFIER`, and implement `compute_loss()` / `sample()`.
2. Register the identifier (and any aliases) in [`surrogate_dynamics/likelihoods/__init__.py`](__init__.py) under `_BUILTINS` and add optional default constructor kwargs in [`resolver.py`](resolver.py) under `_DEFAULT_ARGS`.
