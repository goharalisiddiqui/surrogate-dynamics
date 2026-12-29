# `surrogate_dynamics.datasets`

Dataset classes transform raw time-series arrays or atomistic MD trajectories into PyTorch tensors and Darts-compatible forecasting sample dictionaries. All datasets inherit from `collective_encoder.datasets.base.BaseDataset` and `torch.utils.data.Dataset`, and are registered under the `"datasets"` plugin kind in [`__init__.py`](__init__.py).

---

## Registered Modules

| Identifier | Class | Source File | Compatible DataModules | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `TIMESERIES` | `TimeseriesDataset` | [`timeseries.py`](timeseries.py) | `TIMESERIES`, `UNIVARIATE_TIMESERIES`, `MULTIVARIATE_TIMESERIES` | Lightweight 3-D tensor dataset returning `(series, label)` pairs of shape `(sequence_length, n_features)`. |
| `DARTS_TIMESERIES` | `DartsTimeseriesDataset` | [`darts_timeseries.py`](darts_timeseries.py) | `TIMESERIES`, `UNIVARIATE_TIMESERIES`, `MULTIVARIATE_TIMESERIES` | Converts sequences to `darts.TimeSeries`, applies Darts transforms/covariates, imputes missing values, and splits each window into `past_target` + `future_target` sample dicts for propagators. |
| `ATOMISTIC_DARTS` | `AtomisticDarts` | [`atomistic_darts.py`](atomistic_darts.py) | `ATOMISTIC_TRAJECTORY`, `HETEROGENEOUS_ATOMISTIC_TRAJECTORY` | Extracts atomistic per-frame features via any `collective-encoder` coordinate dataset (e.g., `BONDGRAPH`, `POSITIONS`, `SOAP`), encodes frames with a pretrained encoder (batched multi-worker/GPU), reshapes into contiguous `(N, T, D)` latent sequences, attaches species covariates, and wraps them as a `DartsTimeseriesDataset`. |

---

## 1. `TimeseriesDataset` (`TIMESERIES`)

Defined in [`timeseries.py`](timeseries.py).

Stores 3-D numeric arrays of shape `(n_datapoints, sequence_length, n_features)` (2-D inputs `(n_datapoints, sequence_length)` are promoted to `(n_datapoints, sequence_length, 1)`). Each `__getitem__(index)` returns `(series_tensor, label_tensor)`.

### Configuration Usage

```yaml
datamodule_type: MULTIVARIATE_TIMESERIES
datamodule_args:
    dataset_type: TIMESERIES
    dataset_args: {}
```

### Required & Optional Arguments

`TimeseriesDataset` defines no additional required or optional arguments beyond `BaseDataset` (no extra keys).

---

## 2. `DartsTimeseriesDataset` (`DARTS_TIMESERIES`)

Defined in [`darts_timeseries.py`](darts_timeseries.py).

Wraps each sequence in a `darts.TimeSeries`, splits components into targets, future dynamic covariates (`feat_dynamic_real`), and past dynamic covariates (`past_feat_dynamic_real`), applies optional Darts transforms (`diff`, `window_transform`, `add_datetime_attribute`, `add_holidays`, relative index), imputes NaNs via causal mean imputation, and slices each sample into `(sample_dict, label)`.

### Sample Dictionary Keys Returned by `__getitem__`

| Key | Shape | Dtype | Included When |
| :--- | :--- | :--- | :--- |
| `past_target` | `(context_length, target_dim)` | `default_dtype` | Always |
| `past_observed_target` | `(context_length, target_dim)` | `bool` | Always |
| `past_is_pad` | `(context_length,)` | `bool` | Always |
| `future_target` | `(prediction_length * n_seq_per_sample, target_dim)` | `default_dtype` | `prediction_length > 0` |
| `future_observed_target` | `(prediction_length * n_seq_per_sample, target_dim)` | `bool` | `prediction_length > 0` |
| `future_is_pad` | `(prediction_length * n_seq_per_sample,)` | `bool` | `prediction_length > 0` |
| `feat_dynamic_real` | `(context_length + prediction_length * n_seq_per_sample, feat_dynamic_real_dim)` | `default_dtype` | Future dynamic covariates present |
| `observed_feat_dynamic_real` | `(context_length + prediction_length * n_seq_per_sample, feat_dynamic_real_dim)` | `bool` | Future dynamic covariates present |
| `past_feat_dynamic_real` | `(context_length, past_feat_dynamic_real_dim)` | `default_dtype` | Past dynamic covariates present |
| `past_observed_feat_dynamic_real` | `(context_length, past_feat_dynamic_real_dim)` | `bool` | Past dynamic covariates present |
| `static_covariates` | `(static_covariates_dim,)` | `default_dtype` | Static covariates present |
| `species_id` | scalar `()` | `torch.long` | `AtomisticDarts` only (when `ase.Atoms.info["species_id"]` is present) |

### Configuration Usage

```yaml
datamodule_type: MULTIVARIATE_TIMESERIES
datamodule_args:
    dataset_type: DARTS_TIMESERIES
    dataset_args:
        context_length: 64
        prediction_length: 16
        target_components: [0, 1, 2]
        past_feat_dynamic_real_components: [3]
        add_relative_index: False
        impute_missing: True
        fillna_value: 0.0
```

### Required Arguments

| Option | Type | Description |
| :--- | :--- | :--- |
| `context_length` | `int` | Number of historical time steps in `past_target` (non-negative). Auto-populated from DataModule's `context_length` / `input_chunk_length` when omitted in `dataset_args`. |
| `prediction_length` | `int` | Number of forecast horizon steps in `future_target` (non-negative; set to `0` for context-only prediction datasets). Auto-populated from DataModule's `prediction_length` / `output_chunk_length` when omitted. |

### Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `target_components` | `list[int \| str] \| None` | `None` | Column indices or names to select as target channels. When `None`, uses all columns not assigned to `feat_dynamic_real_components` or `past_feat_dynamic_real_components`. |
| `feat_dynamic_real_components` | `list[int \| str] \| None` | `None` | Column indices or names used as known future + past dynamic covariates (`feat_dynamic_real`). |
| `past_feat_dynamic_real_components` | `list[int \| str] \| None` | `None` | Column indices or names used as past-only dynamic covariates (`past_feat_dynamic_real`). |
| `static_covariates` | `array-like \| None` | `None` | Static covariates applied globally (1-D array) or per sample (2-D array of shape `(n_samples, k)`). |
| `freq` | `str \| None` | `None` | Pandas frequency string (e.g., `"H"`, `"15min"`) used to construct a `DatetimeIndex`. Auto-populated from `datareader.raw_data["freq"]` if available. Falls back to `RangeIndex` when `None`. |
| `start` | `str \| None` | `None` | Start timestamp string (defaults to `"2000-01-01"` when `freq` is set). Auto-populated from `datareader.raw_data["start"]` if available. |
| `diff_n` | `int \| None` | `None` | Order of differencing applied via `TimeSeries.diff(n=diff_n, dropna=False)` when `diff_n > 0`. |
| `window_transforms` | `list[dict] \| None` | `None` | Darts `TimeSeries.window_transform(transforms=...)` specs stacked onto `past_feat_dynamic_real`. |
| `datetime_attributes` | `str \| list[str] \| None` | `None` | Calendar attributes added via `TimeSeries.add_datetime_attribute()` onto `feat_dynamic_real` (requires `freq` / `DatetimeIndex`). |
| `country_holidays` | `str \| None` | `None` | Country code passed to `TimeSeries.add_holidays()` and stacked onto `feat_dynamic_real` (requires `freq` / `DatetimeIndex`). |
| `add_relative_index` | `bool` | `False` | If `True`, appends a linear `[0.0, 1.0]` relative time index channel to `feat_dynamic_real`. |
| `impute_missing` | `bool` | `True` | If `True`, imputes `NaN` values in past windows using `CausalMeanImputation`; if `False`, replaces `NaN` with `fillna_value`. |
| `fillna_value` | `float` | `0.0` | Fallback fill value for leading/future `NaN`s and right-padding. |
| `sequence_length` | `int \| None` | `None` | Optional validation guard; if specified, must equal `context_length + prediction_length * n_seq_per_sample`. Auto-populated from `datareader.sequence_length`. |
| `n_seq_per_sample` | `int` | `1` | Number of consecutive forecast chunks of length `prediction_length` included in `future_target` (`future_window_length = prediction_length * n_seq_per_sample`). |
| `keep_raw_timeseries` | `bool` | `False` | When `False` (default), releases the intermediate `darts.TimeSeries` lists once `self.samples` is built (cutting RAM and `datamodule.pth` size roughly in half); `get_timeseries()` reconstructs unpadded `TimeSeries` (preserving column names, covariates, and time index metadata) on demand, and `get_norm_data()` excludes padded/unobserved entries. Set `True` to retain the original `TimeSeries` objects in memory. |

---

## 3. `AtomisticDarts` (`ATOMISTIC_DARTS`)

Defined in [`atomistic_darts.py`](atomistic_darts.py). Inherits from `DartsTimeseriesDataset`.

Bridges atomistic MD trajectories (`ase.Atoms` frame chunks) and Darts time-series forecasting models:
1. Builds an inner coordinate feature dataset from `collective-encoder` (`feature_dataset`, e.g., `BONDGRAPH`, `POSITIONS`, `DISTANCES`, `SOAP`).
2. Loads `embedding_layer` (typically a trained `collective-encoder` run directory, whose `get_latent()` method encodes every frame into a latent vector; defaults to `torch.nn.Flatten(start_dim=1)`). Identical checkpoint paths are automatically deduplicated across train/val/test/predict splits via weak-reference caching so `datamodule.pth` serializes encoder weights once.
3. Encodes all frames in batches (`embed_batch_size`, `embed_num_workers`, `embed_device`) and frees the inner feature dataset unless `keep_feature_dataset: True` (keeping saved `datamodule.pth` files compact).
4. Reshapes embedded frames into `(n_sequences, sequence_length, embedding_dim)`, verifies single-species contiguity within every chunk, encodes `species_id` into `static_covariates` (`"scalar"` or `"onehot"`), and attaches `sample["species_id"]`.
5. Flattens per-frame or dictionary labels (recording `dict_label_slices` for `TimeseriesDataAnalyser`).

### Configuration Usage

```yaml
datamodule_type: HETEROGENEOUS_ATOMISTIC_TRAJECTORY
datamodule_args:
    context_length: 128
    prediction_length: 16
    dataset_type: ATOMISTIC_DARTS
    dataset_args:
        feature_dataset: BONDGRAPH
        feature_dataset_args:
            precompute_graphs: False
        embedding_layer: ./md17/encoder_training/run_14
        species_covariate_encoding: onehot
        num_species: 7
        embed_batch_size: 512
        embed_num_workers: 4
        embed_device: auto
        keep_feature_dataset: False
```

### Required Arguments

Inherits `context_length` and `prediction_length` from `DartsTimeseriesDataset`, plus:

| Option | Type | Description |
| :--- | :--- | :--- |
| `feature_dataset` | `str \| type` | Identifier (e.g., `"POSITIONS"`, `"DISTANCES"`, `"BONDGRAPH"`, `"BONDGRAPH_LATENT"`, `"SOAP"`, `"SOAP_PS"`) or `BaseDataset` subclass from `collective_encoder.datasets` used to featurize each `ase.Atoms` frame. |

### `AtomisticDarts`-Specific Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `feature_dataset_args` | `dict \| None` | `None` | Configuration dictionary forwarded to the inner `feature_dataset`. Note: if the inner dataset supports `precompute_graphs`, `AtomisticDarts` defaults it to `False` to enable lazy batched PyG graph construction. |
| `embedding_layer` | `nn.Module \| str \| Path \| None` | `None` | Pretrained `collective-encoder` run directory (uses `get_latent()`), `.pt`/`.pth`/TorchScript file path, or `nn.Module` mapping each frame's features to a 1-D vector. Defaults to `nn.Flatten(start_dim=1)`. |
| `chunk_length` | `int \| None` | `None` | Effective number of frames per sequence chunk. Auto-computed during `_prepare_dataset()` from datareader `CHUNK` / `COARSE_GRAIN` processors (`math.ceil(chunk_length / cg_window)`). |
| `model_type` | `str \| None` | `None` | Optional override for loading a `collective-encoder` checkpoint when `embedding_layer` is a run directory. |
| `network_type` | `str \| None` | `None` | Optional network identifier override when loading `embedding_layer` from a run directory. |
| `species_covariate_encoding` | `str` | `"scalar"` | How per-sequence `species_id` metadata (when present on `ase.Atoms.info["species_id"]`) is appended to `static_covariates`: `"scalar"` (shape `(N, 1)`) or `"onehot"` / `"one_hot"` / `"one-hot"` (shape `(N, num_species)`). |
| `num_species` | `int \| None` | `None` | Total number of species classes for `"onehot"` encoding. Defaults to `max(species_ids) + 1` if omitted. |
| `embed_batch_size` | `int` | `512` | Batch size used during batched tensor or PyG `DataLoader` frame embedding in `_embed_dataset()`. |
| `embed_num_workers` | `int` | `4` | Number of PyG `DataLoader` worker processes for parallel graph construction during `_embed_dataset()`. |
| `embed_device` | `str` | `"auto"` | Device used to run `embedding_layer` during dataset preparation: `"auto"` (`cuda` if available else `cpu`), `"cuda"`, `"cuda:0"`, `"cpu"`, etc. |
| `keep_feature_dataset` | `bool` | `False` | If `False`, drops `self.feature_dataset_instance` after embedding so serialized `datamodule.pth` files stay small. Set to `True` only if downstream code inspects raw per-frame graphs/features directly. |

### Inherited Options

`AtomisticDarts` inherits all optional arguments from `DartsTimeseriesDataset` (see Section 2 above) and `BaseDataset` (no additional config keys in `BaseDataset._OPTIONAL_ARGS`).

---

## Registering a New Dataset

1. Subclass `BaseDataset` (or `DartsTimeseriesDataset`), set `_IDENTIFIER`, `_REQUIRED_ARGS`, and `_OPTIONAL_ARGS`, and implement `__len__`, `__getitem__`, `get_data`, `get_norm_data`, `get_datapoint_shape`, and `_prepare_dataset`.
2. Register the identifier in [`surrogate_dynamics/datasets/__init__.py`](__init__.py) under `_BUILTINS`.
