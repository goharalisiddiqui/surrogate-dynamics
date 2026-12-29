# `surrogate_dynamics.dataanalysers`

Data analysers inspect and visualize prepared time-series datasets during DataModule preparation (`surrogate-dynamics-prepare`) or standalone analysis runs. All analysers inherit from `collective_encoder.dataanalysers.base.BaseDataAnalyser` (via `SimpleDataAnalyser`) and are registered under the `"dataanalysers"` plugin kind in [`__init__.py`](__init__.py).

---

## Registered Modules

| Identifier | Class | Source File | Compatible Datasets | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `TIMESERIES` | `TimeseriesDataAnalyser` | [`timeseries.py`](timeseries.py) | `TIMESERIES`, `DARTS_TIMESERIES`, `COLVAR`, `ATOMISTIC_DARTS` | Visualizes 3-D `(N, T, D)` and 2-D `(N, D)` datasets: sample trajectories, flattened series, histograms, per-element topological histograms, and multi-species latent diagnostics (autocorrelation, PCA/UMAP embeddings, local PC trajectories, variance spectrum, scale audit). |

---

## Configuration Usage

Data analysers are configured as a list under `datamodule_args.data_analysers` in a `prepare` YAML configuration. Each entry specifies `analyser_type` and `analyser_args`:

```yaml
datamodule_type: HETEROGENEOUS_ATOMISTIC_TRAJECTORY
datamodule_args:
    # ... datamodule settings ...
    data_analysers:
        - analyser_type: TIMESERIES
          analyser_args:
              # Standard time-series plots
              n_samples: 5
              max_features: 8
              plot_trajectories: True
              plot_timeseries: False
              plot_histograms: False

              # Multi-species & latent trajectory diagnostics
              plot_temporal_diagnostics: True
              plot_latent_embedding: True
              plot_species_pc_trajectories: True
              plot_variance_spectrum: True
              plot_scale_audit: True
              embedding_method: pca
              n_pcs: 3
              n_embedding_trajectories: 3
              max_embedding_points: 6000
              species_names:
                  0: aspirin
                  1: benzene

              # Per-element topological histograms (from TOPOLOGY dict labels)
              labels_selection:
                  bonds: bonds
                  angles: angles
                  torsions_cos: cos_torsions
                  torsions_sin: sin_torsions
              plots_hist_cb:
                  - x: bonds
                    name: bonds_hist
                    xlabel: "Bond Length (Å)"
                    bins: 60
                    per_element: True
                    per_element_layout: grid
                    ncols: 4
                    deduplicate_pairs: True
                    species_id: 0
                  - x: torsions
                    name: torsions_hist
                    xlabel: "Dihedral (rad)"
                    angles: True
                    per_element: True
                    species_id: 0
```

---

## `TimeseriesDataAnalyser` (`TIMESERIES`)

Defined in [`timeseries.py`](timeseries.py). Inherits from `collective_encoder.dataanalysers.simple.SimpleDataAnalyser` -> `BaseDataAnalyser` -> `BasePlotter`.

When neither `data_selection` nor `labels_selection` is specified, `TimeseriesDataAnalyser` automatically selects the first `max_features` channels (`feature_0`, ..., `feature_{k-1}`). For `ATOMISTIC_DARTS` datasets with dictionary labels (such as `TOPOLOGY` labels), `parse_data()` unpacks `dict_label_slices` into keyed arrays so `labels_selection` can select keys by name (e.g., `bonds`, `angles`, `cos_torsions`, `sin_torsions`).

### Generated Plots

| Plot Flag | Output File (`<split>` = `train`/`val`/`test`/`predict`) | Description |
| :--- | :--- | :--- |
| `plot_trajectories` | `trajectories_<split>.png` | Plots `n_samples` evenly spaced sequences per selected feature, shading context (`input_chunk_length`) vs. forecast (`output_chunk_length`) windows and chunk boundaries. |
| `plot_timeseries` | `timeseries_<split>.png` | Flattened 1-D scatter overview across all sequences with alternating colors per sequence. |
| `plot_histograms` | `histograms_<split>.png` | Density histograms for all selected variables annotated with mean, std, min, and max. |
| `plot_temporal_diagnostics` | `temporal_diagnostics_<split>.png` | Per-species lag-$\tau$ autocorrelation curve (with horizon marker) and 1-step jump norm boxplot ($\|z_{t+1}-z_t\|_2$) normalized by species spread. |
| `plot_latent_embedding` | `latent_embedding_pca_<split>.png` (+ `_umap_<split>.png`) | 2-D PCA (fitted once on `train` and reused across splits) and optional UMAP colored by species, overlaid with `n_embedding_trajectories` directed trajectory paths per species. |
| `plot_species_pc_trajectories` | `species_pc_trajectories_<split>.png` | Per-species subplots showing top `n_pcs` local principal-component trajectories for `n_samples` representative sequences. |
| `plot_variance_spectrum` | `variance_spectrum_<split>.png` | Cumulative PCA explained variance curves (annotated with $d_{95}, d_{99}$) alongside a per-species, per-dimension standard deviation heatmap. |
| `plot_scale_audit` | `scale_audit_<split>.png` | Per-species sequence count bar chart (with non-finite value count) and frame L2-norm distribution boxplots with `[min, max]` channel ranges. |
| `plots_hist_cb` (`per_element: True`) | `<name>_per_element_<split>.png` and/or `<name>_elements/*.png` | Individual distribution histograms for every unique topological element (bond, angle, dihedral), with circular statistics for angles/dihedrals. |

### Required Arguments

These are automatically injected by `BaseDataModule._analyze_data()` during DataModule preparation and do not need to be set manually in YAML configs:

| Option | Type | Description |
| :--- | :--- | :--- |
| `datamodule_args` | `dict` | Parent DataModule's configuration dictionary (used to resolve `sequence_length`, `input_chunk_length`/`context_length`, `output_chunk_length`/`prediction_length`, `n_seq_per_sample`, and multi-species `datareaders` names). |
| `datamodule_labels_list` | `list[str]` | List of label names exposed by the DataModule's datareader. |

### `TimeseriesDataAnalyser` Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `n_samples` | `int` | `5` | Number of representative sequences plotted in `trajectories_<split>.png` and `species_pc_trajectories_<split>.png`. |
| `max_features` | `int` | `10` | Maximum number of data channels auto-selected when neither `data_selection` nor `labels_selection` is provided. |
| `plot_trajectories` | `bool` | `True` | Enable sample trajectory line plots (`trajectories_<split>.png`). |
| `plot_timeseries` | `bool` | `True` | Enable flattened concatenated time-series scatter plot (`timeseries_<split>.png`). |
| `plot_histograms` | `bool` | `True` | Enable feature/label distribution histograms (`histograms_<split>.png`). *(Overrides `SimpleDataAnalyser`'s default of `False`.)* |
| `plot_temporal_diagnostics` | `bool` | `False` | Enable per-species autocorrelation and 1-step jump norm diagnostics (`temporal_diagnostics_<split>.png`). |
| `plot_latent_embedding` | `bool` | `False` | Enable 2-D PCA (and optional UMAP) latent embedding map with species coloring and trajectory arrows. |
| `plot_species_pc_trajectories` | `bool` | `False` | Enable per-species top local principal-component trajectory subplots. |
| `plot_variance_spectrum` | `bool` | `False` | Enable cumulative PCA variance spectrum and per-species channel-activity std heatmap. |
| `plot_scale_audit` | `bool` | `False` | Enable species balance bar chart and per-species frame L2-norm/range audit. |
| `species_names` | `dict[int, str] \| None` | `None` | Optional mapping overriding display names for integer `species_id`s (auto-discovered from `datamodule_args["datareaders"]` if omitted). |
| `n_pcs` | `int` | `3` | Number of local principal components plotted per species in `species_pc_trajectories`. |
| `n_embedding_trajectories` | `int` | `3` | Number of directed trajectory paths overlaid per species in `latent_embedding_*`. Set to `0` to disable trajectory overlays. |
| `max_embedding_points` | `int` | `6000` | Maximum number of frame points subsampled for scatter/UMAP rendering in `latent_embedding_*`. |
| `embedding_method` | `str` | `"pca"` | Embedding backend(s) for `plot_latent_embedding`: `"pca"` (PCA only) or `"both"` (PCA + UMAP; requires `umap-learn`). |

### Nested Options: `plots_hist_cb` Per-Element Histogram Entries

Each dictionary in `plots_hist_cb` supports standard `SimpleDataAnalyser` histogram fields plus the following `TimeseriesDataAnalyser` per-element extensions:

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `x` / `label` / `variable` | `str` | *(required)* | Selected variable name (from `labels_selection`, `data_selection`, or `transformed_values`) to histogram. |
| `per_element` | `bool` | `False` | When `True`, plots one histogram per column/topological element instead of pooling all elements together. |
| `plot_pooled` | `bool` | `False` | When `per_element: True`, also emit the standard pooled histogram alongside per-element plots. |
| `per_element_layout` | `str` | `"grid"` | Output layout when `per_element: True`: `"grid"` (single multi-panel figure), `"files"` (one PNG per element in `<name>_elements/`), or `"both"`. |
| `ncols` | `int` | `4` | Maximum subplot columns when `per_element_layout` is `"grid"` or `"both"`. |
| `deduplicate_pairs` | `bool` | `True` | Deduplicate undirected/symmetric atom pairs (e.g., `(i, j)` and `(j, i)`) using topology metadata resolved from the dataset's `embedding_model`. |
| `species_id` | `int \| None` | `None` | Optional species ID restricting the per-element histogram rows and topology atom labels to that species in multi-species datasets. |
| `angles` | `bool` | `False` | Treat values as periodic angles/dihedrals in $[-\pi, \pi]$ and compute circular mean and circular standard deviation. |
| `bins` | `int` | `60` | Number of histogram bins per element. |
| `xlabel` | `str` | `var_key` | X-axis label for each subplot. |
| `name` | `str` | `hist_<var_key>` | Base filename prefix for saved plots. |
| `title` | `str` | `"Per-Element Distribution of <xlabel>"` | Figure title prefix. |

### Inherited Options (`SimpleDataAnalyser` / `BaseDataAnalyser` / `BasePlotter`)

| Option | Type | Default | Inherited From | Description |
| :--- | :--- | :--- | :--- | :--- |
| `data_selection` | `dict \| None` | `None` | `BaseDataAnalyser` | Mapping `{name: index_or_slice}` selecting feature columns from `datapoints`. |
| `labels_selection` | `dict \| None` | `None` | `BaseDataAnalyser` | Mapping `{name: key_or_index}` selecting label columns/keys from `labelpoints`. |
| `plots_hist_cb` | `list[dict]` | `[]` | `SimpleDataAnalyser` | List of configured histogram specifications (supports `per_element: True` in `TimeseriesDataAnalyser`). |
| `parallel` | `bool` | `True` | `SimpleDataAnalyser` | Enable parallel plotting where supported by `SimpleDataAnalyser`. |
| `transformed_values` | `dict \| None` | `None` | `BasePlotter` | Derived expressions/transforms computed from selected `vals` before plotting. |
| `plots_2dscatter_cb` | `list[dict]` | `[]` | `BasePlotter` | List of 2-D scatter plot specifications (`x`, `y`, optional colorbar `color`, `name`, etc.). |
| `correlations` | `list[dict]` | `[]` | `BasePlotter` | List of correlation matrix specifications (`x`, `y`, `name`). |
| `logger` | `Logger \| None` | `None` | `BasePlotter` | Optional Lightning/CSV logger instance passed by the runner for saving figures. |

---

## Registering a New Data Analyser

1. Subclass `BaseDataAnalyser` or `TimeseriesDataAnalyser` and set `_IDENTIFIER`, `_COMPATIBLE_DATASET_TYPES`, and `_OPTIONAL_ARGS` (copying/merging the parent's dict).
2. Implement `parse_data()` and/or `plot_vals()`.
3. Register the identifier in [`surrogate_dynamics/dataanalysers/__init__.py`](__init__.py) under `_BUILTINS`.
