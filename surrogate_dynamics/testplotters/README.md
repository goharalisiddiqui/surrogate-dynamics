# `surrogate_dynamics.testplotters`

Test plotters evaluate trained or zero-shot time-series propagators during `surrogate-dynamics-test` (one-step / windowed evaluation) and `surrogate-dynamics-predict` (long free-running autoregressive rollouts). They decode latent trajectories back into physical/topological observables, compute quantitative accuracy and thermodynamic/kinetic metrics, and render diagnostic plots. All plotters are registered under the `"testplotters"` plugin kind in [`__init__.py`](__init__.py).

---

## Registered Modules

| Identifier / Aliases | Class | Source File | Base Class | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `SIMPLE`, `TIMESERIES` | `TimeseriesSimplePlotter` | [`simple.py`](simple.py) | `collective_encoder.testplotters.simple.SimplePlotter` | Decodes latent trajectories (via `decoded_values` blocks or `pred_selection`), computes 2-D scatter plots, correlations, and species-stratified plots (`plots_species_cb`). |
| `MSM` | `MSMPlotter` | [`msm.py`](msm.py) | `TimeseriesSimplePlotter` | Estimates 2-D Free Energy Surfaces (FES) via Gaussian KDE, locates local minima via multi-start BFGS, matches reference minima via Hungarian assignment, and builds Markov State Model transition & MFPT matrices. |
| `TRANSFER_OPERATOR`, `IMPLIED_TIMESCALES` | `TransferOperatorPlotter` | [`transfer_operator.py`](transfer_operator.py) | `collective_encoder.testplotters.base.BaseTestPlotter` | Estimates the linear Koopman/transfer operator $K(\tau) = C_0^{-1} C_\tau$ directly in latent space, plotting the complex eigenvalue spectrum and implied relaxation timescales $t_i = -\tau / \ln|\lambda_i|$. |
| `INTERNAL_ENERGY`, `MD_ENERGY` | `InternalEnergyPlotter` | [`md_energy.py`](md_energy.py) | `TimeseriesSimplePlotter` | Parameterizes solute topology with OpenMM ForceFields (`amber03`, `charmm36`, `amber14`, etc.) and computes harmonic bond, harmonic angle, and periodic torsion internal energies from decoded `BGE`/`BGE_V2` coordinates. |
| `GEOMETRY_DISTRIBUTION`, `DISTRIBUTION_COMPARISON` | `GeometryDistributionPlotter` | [`geometry_distribution.py`](geometry_distribution.py) | `TimeseriesSimplePlotter` | Evaluates long autoregressive rollouts by comparing decoded bond, angle, and dihedral marginal distributions against reference MD frames (pooled + per-element Wasserstein-1, circular W1, JSD, JS-similarity, KS for bonds/angles & circular Kuiper for dihedrals, temporal drift, automorphism alignment, multi-species stratification, and one-view dashboard). |

---

## Configuration Usage

Test plotters are configured under `test_plotters` in `test` or `predict` YAML configs (either as a list of `{tester_type, tester_args}` dicts or a dict `{NAME: args}`):

```yaml
# Example 1: Decoding predictions + ground-truth targets during test evaluation
test_plotters:
    - tester_type: TIMESERIES
      tester_args:
          embedding_model: ./md17/encoder_training/run_14
          decode_batch_size: 512
          decoded_values:
              - source_dict: pred
                selection:
                    pred_bonds: bond_dist
                    pred_angles: angle
                    pred_dih_cos: dihedral_cos
                    pred_dih_sin: dihedral_sin
              - source_dict: meta
                source_key: future_target
                selection:
                    true_bonds: bond_dist
                    true_angles: angle
          plots_2dscatter_cb:
              - x: true_bonds
                y: pred_bonds
                name: true_vs_pred_bonds

# Example 2: Long-rollout molecular geometry evaluation during surrogate-dynamics-predict
test_plotters:
    - tester_type: GEOMETRY_DISTRIBUTION
      tester_args:
          reference_split: predict
          reference_mode: both
          n_bins: 60
          n_drift_windows: 3
          plot_per_element: True
          per_element_layout: grid
          per_element_ncols: 4
          deduplicate_pairs: True
          align_automorphisms: True
          save_metrics_json: True
```

> **Prediction constraint**: During `surrogate-dynamics-predict`, ground-truth future labels do not exist. `validate_plotters_for_prediction()` raises a `ValueError` if any plotter sets `labels_selection` or references `labels:*` keys. Use `pred_selection`, `latents_selection`, `decoded_values` (with `source_dict: pred`), or `GEOMETRY_DISTRIBUTION` instead.

---

## 1. `TimeseriesSimplePlotter` (`SIMPLE` / `TIMESERIES`)

Defined in [`simple.py`](simple.py). Inherits from `collective_encoder.testplotters.simple.SimplePlotter`.

Automatically extracts `embedding_model` from `datamodule` if not explicitly passed, decodes latent trajectories in mini-batches (`decode_batch_size`), forwards `species_id` to multi-species decoders automatically, and supports multiple decoding sources via `decoded_values`.

### `TimeseriesSimplePlotter`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `embedding_model` | `nn.Module \| str \| Path \| None` | `None` | Default trained encoder-decoder model or `collective-encoder` run directory used to decode latent vectors via `get_decoded()` (or `model()`). Falls back to `datamodule`'s dataset `embedding_model` / `embedding_layer` when `None`. |
| `decoded_values` | `list[dict] \| None` | `None` | List of decoding block specifications allowing arbitrary containers (`pred`, `meta`, `latent`, `labels`, `data`) to be decoded and added into `self.vals` (see nested schema below). |
| `decode_selection` | `dict \| None` | `None` | Legacy alias for `pred_selection` applied to decoded `pred`. |
| `decode_batch_size` | `int` | `512` | Default chunk size (frames per forward pass) when decoding latents through `embedding_model`. |
| `datamodule` | `BaseDataModule \| None` | `None` | Active DataModule instance (automatically injected by `trainer`/`tester`/`predictor` for compatibility checks, species names, and fallback `embedding_model` lookup). |
| `plots_species_cb` | `list[dict] \| None` | `None` | List of species-level distribution / stratified plot specs (see nested schema below). |

### Nested Schema: `decoded_values` Entries

| Key | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `source_dict` | `str` | Yes | Container to decode from: `"pred"`, `"meta"`, `"latent"`, `"labels"`, or `"data"`. |
| `source_key` | `str \| None` | When source is a `dict` | Key inside `source_dict` (e.g., `"future_target"` inside `"meta"`). Must be omitted or `None` when `source_dict` is already a tensor/array (such as `"pred"`). |
| `selection` | `dict` | Yes | Selection mapping `{output_var_name: decoded_key_or_index}` parsed via `BasePlotter._parse_selection()`. Output variable names must be unique across blocks. |
| `embedding_model` | `nn.Module \| str \| Path \| None` | No | Optional per-block decoder overriding the plotter default. |
| `decode_batch_size` | `int` | No | Optional per-block chunk size overriding `decode_batch_size`. |

### Nested Schema: `plots_species_cb` Entries

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | `str` | `"species_plot"` | Output image and metric name prefix. |
| `type` | `str` | `"count"` | Plot kind: `"count"` / `"distribution"` / `"bar"` (species counts & fractions) or stratified variable plots: `"stratified"` / `"boxplot"`, `"violin"`, `"hist"` / `"histogram"`. |
| `species_key` | `str` | `"species_id"` | Key used to extract integer species IDs from `vals`, `labels`, `meta`, or `data`. |
| `variable` / `label` / `y` | `str` | *(required for stratified)* | Name of variable in `self.vals` to stratify across species. |
| `species_names` | `dict \| list \| None` | `None` | Optional display-name overrides for integer species IDs (auto-resolved from `datamodule.get_species_names()` when omitted). |
| `title` | `str` | *(auto)* | Custom figure title. |
| `bins` | `int` | `30` | Histogram bin count (for `type: "hist"`). |
| `density` | `bool` | `True` | Plot density instead of raw counts (for `type: "hist"`). |

---

## 2. `MSMPlotter` (`MSM`)

Defined in [`msm.py`](msm.py). Inherits from `TimeseriesSimplePlotter`.

Evaluates 2-D conformational landscapes (e.g., Ramachandran $(\Phi, \Psi)$): fits a 2-D Gaussian KDE (`rtol=1e-4`), plots the Free Energy Surface $F(x, y) = -k_B T \ln P(x, y)$, seeds multi-start BFGS from discrete grid local minima with positive-curvature and density verification to discover metastable basins, optionally matches them to `reference_minima` using the Hungarian algorithm (`minima_recall`, `minima_mean_dist`, sorting matched states in canonical reference order while retaining all remaining discovered basins), and computes transition counts, reversible or directed transition probability matrix, and Mean First Passage Time (MFPT) matrix while preserving 3-D `(N, T, ...)` sequence boundaries.

### `MSMPlotter`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `x` | `str \| None` | `None` | Name of the first 2-D coordinate in `self.vals` (used when `msm_plots` is not provided). |
| `y` | `str \| None` | `None` | Name of the second 2-D coordinate in `self.vals`. |
| `msm_plots` | `list[dict] \| None` | `None` | List of coordinate pairs `[{"name": "...", "x": "...", "y": "..."}]` to run FES + MSM analysis on multiple pairs (e.g., predicted vs. true). Falls back to `(x, y)`, `plots_2dscatter_cb`, or the first two keys of `vals`. |
| `periodic` | `bool` | `True` | Treat `(x, y)` as periodic angles in $[-\pi, \pi]$ for KDE grid bounds, BFGS wrapping, minima clustering, and Hungarian distances. |
| `kbt` | `float` | `0.415` | Thermal energy $k_B T$ (in kJ/mol) scaling the Free Energy Surface. |
| `kde_sigma` | `float` | `0.2` | Bandwidth for `sklearn.neighbors.KernelDensity(kernel="gaussian", rtol=1e-4)`. |
| `kde_bin_x` | `int` | `200` | Number of evaluation grid points along X. |
| `kde_bin_y` | `int` | `200` | Number of evaluation grid points along Y. |
| `n_BFGS_runs` | `int` | `100` | Number of BFGS optimizations (seeded from FES grid local minima first, then random restarts) to discover local FES minima. |
| `minima_tolerance` | `float` | `0.1` | Distance threshold (radians if periodic) for clustering discovered minima and counting reference matches. |
| `lag` | `int` | `1` | Lag time (in trajectory steps) for transition matrix and MFPT estimation. |
| `reference_minima` | `str \| list \| ndarray \| None` | `None` | Reference minima positions: `"ALA2"` (built-in 12 Alanine Dipeptide minima), a custom `(M, 2)` coordinate array/list, or `None` (default) to disable reference matching. |
| `n_minima_compare` | `int` | `3` | Number of leading reference minima compared against discovered minima for recall metrics (denominator is always `min(n_minima_compare, len(reference_minima))`). |
| `reversible` | `bool` | `True` | Symmetrize the transition count matrix as `0.5 * (C + C.T)` to enforce detailed balance for equilibrium transition probabilities and MFPTs; set `False` to use directed transition counts `C`. |
| `random_seed` | `int \| None` | `None` | Optional seed for the RNG used in multi-start BFGS initial guesses (`np.random.default_rng(random_seed)`). |

---

## 3. `TransferOperatorPlotter` (`TRANSFER_OPERATOR` / `IMPLIED_TIMESCALES`)

Defined in [`transfer_operator.py`](transfer_operator.py). Inherits directly from `BaseTestPlotter` (no decoder required).

Estimates the linear transfer (Koopman) matrix $K(\tau) = C_0^{-1} C_\tau$ (or reversible TICA-like symmetrized operator when `reversible: True`) on accumulated latent predictions (preserving 3-D `(N, T, D)` chunk boundaries and falling back to `latent`), saves `eigenvalues`, `eigenvectors`, and `implied_timescales`, records scalar metrics `its_mode_1..n_modes` and `spectral_gap` (deduplicating complex conjugate pairs and flagging negative real eigenvalues $\lambda < 0$ and unstable modes $|\lambda| > 1$ as `NaN`), and plots the complex unit-circle spectrum, implied timescales bar chart, and optional ITS-vs-lag convergence curves.

### `TransferOperatorPlotter`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `lag` | `int` | `1` | Primary lag time $\tau$ (in frames) for transfer operator estimation. |
| `lags` | `list[int] \| None` | `None` | Optional list of lag times to plot implied timescale convergence (`implied_timescales_vs_lag.png`). |
| `n_modes` | `int` | `5` | Maximum number of slowest relaxation modes displayed and logged as metrics. |
| `center_data` | `bool` | `False` | Mean-center the trajectory across time before estimating the transfer operator (preserving NaN lag spacing). |
| `skip_stationary_mode` | `bool` | `True` | Exclude the trivial constant stationary eigenvalue $\lambda_0 \approx 1$ when computing implied timescales $t_i = -\tau / \ln|\lambda_i|$ on uncentered trajectories. When `center_data: True`, the constant mode is already removed by mean-centering, so genuine slow modes ($|\lambda_i| > 0.99$) are preserved. Unstable modes ($|\lambda_i| > 1$) and negative real eigenvalues ($\lambda_i < 0$) are flagged as `NaN` with a warning. |
| `regularization` | `float` | `0.0` | Optional Tikhonov / SVD ridge regularization strength $\alpha \ge 0$ scaled to normalized covariance $C_0$ (i.e., $N \alpha$ in unnormalized SVD form). |
| `reversible` | `bool` | `False` | When `True`, computes the TICA-like symmetrized transfer operator using $C_0^{\mathrm{sym}} = \frac{1}{2}(X_t^T X_t + X_{t+\tau}^T X_{t+\tau})/N$ and $C_\tau^{\mathrm{sym}} = \frac{1}{2}(C_\tau + C_\tau^T)$, yielding strictly real eigenvalues. |

---

## 4. `InternalEnergyPlotter` (`INTERNAL_ENERGY` / `MD_ENERGY`)

Defined in [`md_energy.py`](md_energy.py). Inherits from `TimeseriesSimplePlotter`.

Strict compatibility requirements:
- **DataModule**: `ATOMISTIC_TRAJECTORY` (`_COMPATIBLE_DATAMODULES = ["ATOMISTIC_TRAJECTORY"]`).
- **Embedding Model**: `BGE` or `BGE_V2` (`BondGraphEncoderDecoder`, exposing `decoder_net.{bond_index, angle_index, torsion_index}`).

Parameterizes the solute with OpenMM `ForceField` (lazy-imported via optional extra `surrogate-dynamics[openmm]`), deduplicates bidirectional bond/angle/torsion edge pairs so each physical energy term is counted once, computes harmonic bond, harmonic angle, and periodic torsion energies (kJ/mol), logs `mean_total_energy`, `std_total_energy`, `median_total_energy`, `mean_bond_energy`, `mean_angle_energy`, `mean_dihedral_energy`, and plots `predicted_energies.png`, `energy_components.png`, and `energy_distribution.png`.

### `InternalEnergyPlotter`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `datamodule` | `AtomisticTrajectoryDataModule \| None` | `None` | Active atomistic trajectory DataModule (injected automatically during test/predict; required at runtime to obtain molecular topology via `datamodule.datareader`). |
| `forcefield` | `str \| list[str]` | `"amber03"` | OpenMM force field alias (`"amber03"`, `"amber99sb"`, `"amber99sbildn"`, `"amber14"`, `"amber14-all"`, `"charmm"`, `"charmm36"`, `"amoeba2018"`) or explicit OpenMM `.xml` filename(s). |
| `include_dihedrals` | `bool` | `False` | Include periodic torsion energies in the total internal energy sum and component plot. |
| `distance_unit` | `str` | `"angstrom"` | Unit of decoded `bond_dist` values (`"angstrom"` / `"angstroms"` / `"a"`, converted to nm internally, or `"nm"`). |

---

## 5. `GeometryDistributionPlotter` (`GEOMETRY_DISTRIBUTION` / `DISTRIBUTION_COMPARISON`)

Defined in [`geometry_distribution.py`](geometry_distribution.py). Inherits from `TimeseriesSimplePlotter`.

Primary evaluator for long-rollout molecular trajectories: decodes the rollout into `bonds`, `angles`, and `dihedrals`, compares marginal distributions against reference MD trajectories, computes pooled and per-element Wasserstein-1 (and exact branch-cut-invariant circular Wasserstein-1 for dihedrals), Jensen-Shannon divergence (JSD) & JS similarity ($1 - \sqrt{\mathrm{JSD}/\ln 2}$), KS statistic/similarity for bonds/angles and rotation-invariant circular Kuiper statistic/similarity for dihedrals, temporal rollout drift across `n_drift_windows` segments, optional global graph-automorphism alignment (stratified per species when multiple species are present), per-element overlays, and a one-view summary dashboard.

### `GeometryDistributionPlotter`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `reference_split` | `str` | `"auto"` | DataModule split supplying reference frames: `"auto"` (first non-empty of `predict` -> `test` -> `val` -> `train`), `"predict"`, `"test"`, `"val"`, or `"train"`. |
| `reference_mode` | `str` | `"raw_topology"` | Reference coordinate source:<br>- `"raw_topology"`: Raw MD `TOPOLOGY` labels via `dict_label_slices` (falls back to `"decoded_latent"` if unavailable).<br>- `"decoded_latent"`: Real reference latents decoded through `embedding_model` (isolates pure forecaster error).<br>- `"both"`: Evaluates and plots against both baselines. |
| `n_bins` | `int` | `60` | Number of histogram bins used for JSD computation and distribution overlays. |
| `n_drift_windows` | `int` | `3` | Number of contiguous time segments (e.g., Early / Mid / Late) used to measure rollout distribution drift over time. |
| `max_reference_frames` | `int` | `15000` | Maximum number of reference frames subsampled and decoded in `"decoded_latent"` mode (`0` disables cap). |
| `save_metrics_json` | `bool` | `True` | Save all pooled, per-element, aggregated, and drift metrics to `geometry_distribution_metrics.json` inside the plotter output directory. |
| `plot_per_element` | `bool` | `True` | Generate per-element Reference vs. Rollout overlays and the one-view evaluation summary dashboard. |
| `per_element_layout` | `str` | `"grid"` | Layout for per-element overlays: `"grid"` (`per_element_<coord>_overlay.png`), `"files"` (individual PNGs under `per_element/<coord>/`), or `"both"`. |
| `per_element_ncols` | `int` | `4` | Maximum subplot columns in `"grid"` / `"both"` per-element layouts. |
| `deduplicate_pairs` | `bool` | `True` | Deduplicate symmetric directed atom tuples (e.g., `(i, j)` / `(j, i)`) using topology metadata from `embedding_model`. |
| `align_automorphisms` | `bool` | `True` | Find the single best global molecular graph automorphism $\pi \in \mathrm{Aut}(G)$ minimizing aggregate per-element Wasserstein-1 distance before computing per-element metrics (resolves arbitrary symmetry-equivalent atom indexing in decoded graphs). |

---

## Inherited Options (`BaseTestPlotter` / `BasePlotter`)

Available on all test plotters above (`SimplePlotter` adds no extra keys beyond `BaseTestPlotter`):

| Option | Type | Default | Inherited From | Description |
| :--- | :--- | :--- | :--- | :--- |
| `data_selection` | `dict \| None` | `None` | `BaseTestPlotter` | Selection mapping applied to accumulated `data` inputs. |
| `labels_selection` | `dict \| None` | `None` | `BaseTestPlotter` | Selection mapping applied to accumulated ground-truth `labels` *(disallowed in `surrogate-dynamics-predict`)*. |
| `latents_selection` | `dict \| None` | `None` | `BaseTestPlotter` | Selection mapping applied to accumulated `latent` representations. |
| `pred_selection` | `dict \| None` | `None` | `BaseTestPlotter` | Selection mapping applied to accumulated `pred` (decoded first in `TimeseriesSimplePlotter` subclasses). |
| `meta_selection` | `dict \| None` | `None` | `BaseTestPlotter` | Selection mapping applied to accumulated `meta` dictionary (e.g., `future_target`). |
| `transformed_values` | `dict \| None` | `None` | `BasePlotter` | Derived variables (such as `cos_sin_to_angle` or arithmetic expressions) computed from `self.vals` prior to plotting. |
| `plots_2dscatter_cb` | `list[dict]` | `[]` | `BasePlotter` | 2-D scatter plot specs (`x`, `y`, optional colorbar `color`, `name`, etc.). |
| `correlations` | `list[dict]` | `[]` | `BasePlotter` | Correlation matrix specs (`x`, `y`, `name`). |
| `logger` | `Logger \| None` | `None` | `BasePlotter` | Optional logger object injected by the runner for saving plots and metrics. |

---

## Registering a New Test Plotter

1. Subclass `TimeseriesSimplePlotter` (if decoding latents) or `BaseTestPlotter`, define `_IDENTIFIER`, optional `_COMPATIBLE_DATAMODULES` / `_COMPATIBLE_EMBEDDINGS`, `_OPTIONAL_ARGS`, and implement `plot()`.
2. Register the identifier (and any aliases) in [`surrogate_dynamics/testplotters/__init__.py`](__init__.py) under `_BUILTINS`.
