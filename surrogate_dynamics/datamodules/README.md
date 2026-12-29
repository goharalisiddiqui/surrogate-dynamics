# `surrogate_dynamics.datamodules`

PyTorch Lightning DataModules manage trajectory/time-series reading, contiguous chunking, train/val/test/predict splitting, feature normalization, DataLoader creation, and data analysis during `surrogate-dynamics-prepare`. All DataModules inherit from `collective_encoder.datamodules.base.BaseDataModule` and `BaseTimeseriesDataModule`, and are registered under the `"datamodules"` plugin kind in [`__init__.py`](__init__.py).

---

## Registered Modules

| Identifier / Aliases | Class | Source File | Compatible Datasets | Summary |
| :--- | :--- | :--- | :--- | :--- |
| *(abstract)* | `BaseTimeseriesDataModule` | [`timeseries/base.py`](timeseries/base.py) | — | Abstract mixin defining `get_context_length()`, `get_prediction_length()`, `get_sequence_length()`, and unified chunk/sequence length resolution. |
| `TIMESERIES` | `TimeseriesDataModule` | [`timeseries/base.py`](timeseries/base.py) | `TIMESERIES`, `DARTS_TIMESERIES` | Base DataModule for 3-D `(N, T, D)` numeric time-series datasets (e.g., `GIFT-EVAL`). |
| `UNIVARIATE_TIMESERIES` | `UnivariateTimeseriesDataModule` | [`timeseries/univariate.py`](timeseries/univariate.py) | `TIMESERIES`, `DARTS_TIMESERIES` | Enforces 1-D feature channels `(N, T, 1)` or extracts a single channel via `feature_index`. |
| `MULTIVARIATE_TIMESERIES` | `MultivariateTimeseriesDataModule` | [`timeseries/multivariate.py`](timeseries/multivariate.py) | `TIMESERIES`, `DARTS_TIMESERIES` | Supports multi-channel time-series `(N, T, D)` with optional subset selection via `feature_indices`. |
| `ATOMISTIC_TRAJECTORY` | `AtomisticTrajectoryDataModule` | [`atomistic_trajectory.py`](atomistic_trajectory.py) | `ATOMISTIC_DARTS` | Single-species atomistic MD trajectory DataModule; automatically injects a `CHUNK` processor of length `sequence_length` into the coordinate datareader. |
| `HETEROGENEOUS_ATOMISTIC_TRAJECTORY` *(aliases: `HETROGENOUS_ATOMISTIC_TRAJECTORY`, `HETRO_ATOMISTIC_TRAJECTORY`)* | `HeterogeneousAtomisticTrajectoryDataModule` | [`heterogeneous_atomistic_trajectory.py`](heterogeneous_atomistic_trajectory.py) | `ATOMISTIC_DARTS` | Multi-species atomistic trajectory DataModule; injects `CHUNK` into every species reader and mixes chunks across species while strictly preserving intra-chunk physical frame contiguity. |

---

## Sequence & Chunk Length Resolution (`BaseTimeseriesDataModule`)

All `surrogate_dynamics` DataModules share `BaseTimeseriesDataModule._resolve_sequence_length()`. You can specify window lengths in any of the following equivalent ways:
- Directly via `sequence_length`, **or**
- Via `input_chunk_length` (alias: `context_length`) + `output_chunk_length` (alias: `prediction_length`) and optional `n_seq_per_sample` (default `1`), in which case:
  $$\text{sequence\_length} = \text{context\_length} + \text{prediction\_length} \times \text{n\_seq\_per\_sample}$$
- Values placed inside `dataset_args` (`context_length`, `prediction_length`) are also automatically discovered and synchronized with the DataModule.

### `BaseTimeseriesDataModule` Optional Arguments (Shared by All DataModules Below)

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `sequence_length` | `int \| None` | `None` | Total time steps per sample sequence. Must match `context_length + prediction_length * n_seq_per_sample` if both are specified. |
| `input_chunk_length` | `int \| None` | `None` | Number of historical context steps per sample (alias for `context_length`). |
| `output_chunk_length` | `int \| None` | `None` | Number of forecast horizon steps per sample (alias for `prediction_length`). |
| `context_length` | `int \| None` | `None` | Alias for `input_chunk_length`. |
| `prediction_length` | `int \| None` | `None` | Alias for `output_chunk_length`. |
| `n_seq_per_sample` | `int` | `1` | Number of forecast output chunks per sequence window (`sequence_length = context_length + prediction_length * n_seq_per_sample`). |

---

## 1. `TimeseriesDataModule` (`TIMESERIES`), `UNIVARIATE_TIMESERIES`, & `MULTIVARIATE_TIMESERIES`

Defined in [`timeseries/base.py`](timeseries/base.py), [`timeseries/univariate.py`](timeseries/univariate.py), and [`timeseries/multivariate.py`](timeseries/multivariate.py).

Compatible datareaders: `GIFT-EVAL`, `GIFT-EVAL-PRETRAIN`. Compatible labelers: `DUMMY`, `FROM_EXTERNAL`, `CONCAT`.

### Configuration Usage

```yaml
datamodule_type: MULTIVARIATE_TIMESERIES
datamodule_args:
    train_size: 3000
    validation_size: 500
    test_size: 500
    batch_size: 64
    val_batch_size: 64
    test_batch_size: 64
    context_length: 64
    prediction_length: 16
    feature_indices: [0, 1, 2, 3]
    datareader_type: GIFT-EVAL
    datareader_args:
        sub_dataset: electricity
    dataset_type: DARTS_TIMESERIES
    dataset_args:
        add_relative_index: False
```

### Required Arguments

| Option | Type | Description |
| :--- | :--- | :--- |
| `train_size` | `int` | Number of training sequences (inherited from `BaseDataModule`; may be `0` only when `predict_size > 0`, since `BaseDataModule` requires `train_size + predict_size > 0`). |
| `datareader_type` | `str` | Registered datareader identifier (e.g., `"GIFT-EVAL"`). |

### Optional Arguments (`TimeseriesDataModule` & Subclasses)

| Option | Type | Default | Applies To | Description |
| :--- | :--- | :--- | :--- | :--- |
| `dataset_type` | `str` | `"TIMESERIES"` | All 3 | Dataset identifier (`"TIMESERIES"` or `"DARTS_TIMESERIES"`). |
| `datareader_args` | `dict \| None` | `None` | All 3 | Arguments forwarded to `datareader_type`. `sequence_length` and `n_datapoints` are auto-injected. |
| `dataset_args` | `dict \| None` | `None` | All 3 | Arguments forwarded to `dataset_type`. |
| `labeler_type` | `str \| None` | `None` | All 3 | Optional labeler identifier (`"DUMMY"`, `"FROM_EXTERNAL"`, `"CONCAT"`). |
| `labeler_args` | `dict \| None` | `None` | All 3 | Arguments forwarded to `labeler_type`. |
| `test_full_dataset` | `bool` | `False` | All 3 | If `True`, sets the test split to all `max_datapoints` sequences (mutually exclusive with `test_size > 0`). |
| `max_datapoints` | `int \| None` | `None` | All 3 | Cap on total datapoints requested from the datareader (`None` uses all available). |
| `non_readability_tolerance` | `float` | `0.02` | All 3 | Allowed fraction of unreadable sequences per split. |
| `data_analysers` | `list[dict] \| None` | `None` | All 3 | List of data analyser configs executed after dataset creation. |
| `feature_index` | `int \| None` | `None` | `UNIVARIATE_TIMESERIES` | Single channel index (supports negative indexing) to extract from a multivariate source. Required if source has `n_features != 1`. |
| `feature_indices` | `list[int] \| None` | `None` | `MULTIVARIATE_TIMESERIES` | Non-empty list of channel indices (supports negative indexing) to retain. `None` keeps all channels. |

---

## 2. `AtomisticTrajectoryDataModule` (`ATOMISTIC_TRAJECTORY`)

Defined in [`atomistic_trajectory.py`](atomistic_trajectory.py). Inherits from `collective_encoder.datamodules.coordinates.CoordinatesDataModule` and `BaseTimeseriesDataModule`.

Loads single-species MD trajectories as contiguous chunks of `sequence_length` consecutive frames. Automatically injects a `CHUNK` processor (`{"type": "CHUNK", "args": {"chunk_length": sequence_length * cg_window}}`) into `datareader_args["processors"]` (scaling automatically by `cg_window` when a `COARSE_GRAIN` processor is configured, validating any existing `CHUNK` processor, and dropping incomplete chunks if a `FILTER` processor or frame read error removes frames).

### Configuration Usage

```yaml
datamodule_type: ATOMISTIC_TRAJECTORY
datamodule_args:
    train_size: 4000
    validation_size: 500
    test_size: 500
    batch_size: 64
    context_length: 128
    prediction_length: 16
    sequential: True
    datareader_type: COMPRESSED_TRAJECTORY
    datareader_args:
        traj_file: ./ala2/traj.xtc
        top_file: ./ala2/top.pdb
    dataset_type: ATOMISTIC_DARTS
    dataset_args:
        feature_dataset: BONDGRAPH
        embedding_layer: ./ala2/encoder/run_1
```

### Required Arguments

| Option | Type | Description |
| :--- | :--- | :--- |
| `train_size` | `int` | Number of training sequence chunks (may be `0` only when `predict_size > 0`). |
| `datareader_type` | `str` | Registered coordinate datareader identifier (e.g., `"COMPRESSED_TRAJECTORY"`, `"MD17"`). |
| `dataset_type` | `str` | Dataset identifier (typically `"ATOMISTIC_DARTS"`). |

### Optional Arguments

Inherits all options from `BaseTimeseriesDataModule` (above) plus `CoordinatesDataModule` and `BaseDataModule` (see Inherited Options table below).

---

## 3. `HeterogeneousAtomisticTrajectoryDataModule` (`HETEROGENEOUS_ATOMISTIC_TRAJECTORY`)

Defined in [`heterogeneous_atomistic_trajectory.py`](heterogeneous_atomistic_trajectory.py). Also registered under aliases `HETROGENOUS_ATOMISTIC_TRAJECTORY` and `HETRO_ATOMISTIC_TRAJECTORY`.

Inherits from `collective_encoder.datamodules.coordinates_hetro.HeterogeneousCoordinatesDataModule` and `AtomisticTrajectoryDataModule`.

Reads contiguous sequence chunks from multiple molecular species (`datareaders` list), injecting a `CHUNK` processor (scaled by `cg_window` when `COARSE_GRAIN` is configured) into every datareader config and auto-populating `dataset_args["num_species"] = max(species_ids) + 1` when omitted. When combining splits across species:
- Intra-chunk frame contiguity is **always strictly preserved** (every chunk comes from a single species, and incomplete chunks caused by `FILTER` or skipped frames are dropped).
- When `sequential: False`, complete sequence chunks are shuffled across species (never individual frames).
- When `sequential: True`, chunks step by the configured `stride` within each split with a leakage-free purge gap between consecutive splits and remain ordered per species (recommended for test/predict evaluation).

### Configuration Usage

```yaml
datamodule_type: HETEROGENEOUS_ATOMISTIC_TRAJECTORY
datamodule_args:
    train_size: 10000
    validation_size: 1000
    test_size: 1000
    batch_size: 128
    val_batch_size: 128
    context_length: 128
    prediction_length: 16
    sequential: False
    mixing_strategy: balanced
    datareader_type: MD17
    datareaders:
        - name: aspirin
          species_id: 0
          datareader_args:
              dataset_name: aspirin
              revised: False
        - name: benzene
          species_id: 1
          datareader_args:
              dataset_name: benzene
              revised: False
    dataset_type: ATOMISTIC_DARTS
    dataset_args:
        feature_dataset: BONDGRAPH
        embedding_layer: ./md17/encoder_training/run_14
        species_covariate_encoding: onehot
        num_species: 2
```

### Required Arguments

| Option | Type | Description |
| :--- | :--- | :--- |
| `train_size` | `int` | Total number of training sequence chunks across all species (may be `0` only when `predict_size > 0`). |
| `datareaders` | `list[dict]` | List of per-species datareader specs (`name`, `species_id`, optional `datareader_type`, `datareader_args`, optional `labeler_args`, etc.). |
| `dataset_type` | `str` | Dataset identifier (`"ATOMISTIC_DARTS"`). |

---

## Inherited Options (`collective-encoder` DataModule Hierarchy)

| Option | Type | Default | Inherited From | Description |
| :--- | :--- | :--- | :--- | :--- |
| `batch_size` | `int` | `1` | `BaseDataModule` | Training DataLoader batch size (overridable when using `load_datamodule`). |
| `validation_size` | `int` | `0` | `BaseDataModule` | Number of validation datapoints/chunks. |
| `val_batch_size` | `int` | `0` | `BaseDataModule` | Validation DataLoader batch size (`0` defaults to the full validation split size; overridable on load). |
| `test_size` | `int` | `0` | `BaseDataModule` | Number of test datapoints/chunks. |
| `test_batch_size` | `int` | `0` | `BaseDataModule` | Test DataLoader batch size (`0` defaults to the full test split size; overridable on load). |
| `predict_size` | `int` | `0` | `BaseDataModule` | Number of predict datapoints/chunks (e.g., for autoregressive rollout warmups). |
| `predict_batch_size` | `int` | `0` | `BaseDataModule` | Predict DataLoader batch size (`0` defaults to the full predict split size). |
| `norm_type` | `str \| None` | `"standard"` | `BaseDataModule` | Normalization scaler type (`"standard"`, `"minmax"`, `None`, etc.). |
| `num_workers` | `int` | `1` | `BaseDataModule` | PyTorch DataLoader worker count (overridable on load). |
| `persistent_workers` | `bool` | `True` | `BaseDataModule` | Keep DataLoader workers alive between epochs when `num_workers > 0` (overridable on load). |
| `drop_last` | `bool` | `False` | `BaseDataModule` | Drop the final incomplete batch in training DataLoaders when dataset size is not divisible by `batch_size`. |
| `lag` | `int` | `0` | `BaseDataModule` | Optional time-lag step for lagged pair training in `collective-encoder` (overridable on load). |
| `symmetric_lag` | `bool` | `False` | `BaseDataModule` | Include reverse-time lagged pairs when `lag > 0` (overridable on load). |
| `data_analysers` | `list[dict] \| None` | `None` | `BaseDataModule` | Analysers executed at the end of DataModule preparation. |
| `labeler_type` | `str \| None` | `None` | `CoordinatesDataModule` | Coordinate labeler identifier (e.g., `"DUMMY"`, `"TOPOLOGY"`, `"DIHEDRAL"`). |
| `labeler_args` | `dict \| None` | `None` | `CoordinatesDataModule` | Arguments forwarded to `labeler_type`. |
| `datareader_args` | `dict \| None` | `None` | `CoordinatesDataModule` | Arguments forwarded to `datareader_type`. |
| `dataset_args` | `dict \| None` | `None` | `CoordinatesDataModule` | Arguments forwarded to `dataset_type`. |
| `test_full_dataset` | `bool` | `False` | `CoordinatesDataModule` | Use the entire trajectory for the test split (mutually exclusive with `test_size > 0`). |
| `sequential` | `bool` | `False` | `CoordinatesDataModule` | Keep splits and chunks in sequential order instead of shuffling chunks. |
| `stride` | `int` | `1` | `CoordinatesDataModule` | Stride between consecutive candidate chunk start indices along the trajectory. |
| `max_datapoints` | `int \| None` | `None` | `CoordinatesDataModule` | Maximum number of datapoints/chunks considered from the source(s). |
| `max_frames` | `int \| None` | `None` | `HeterogeneousCoordinatesDataModule` | Backward-compatible alias for `max_datapoints` when `max_datapoints` is omitted. |
| `datareader_type` | `str` | `"COMPRESSED_TRAJECTORY"` | `HeterogeneousCoordinatesDataModule` | Default datareader type for entries in `datareaders` that do not specify one individually. |
| `mixing_strategy` | `str` | `"balanced"` | `HeterogeneousCoordinatesDataModule` | Strategy for allocating split sizes across multiple species (`"balanced"`, `"proportional"`, etc.). |

> **Overrides with `load_datamodule`**: When reusing a saved `datamodule.pth` during training/testing/prediction, `collective-encoder` permits overriding `batch_size`, `val_batch_size`, `test_batch_size`, `num_workers`, `persistent_workers`, `lag`, and `symmetric_lag` via `datamodule_args`.

---

## Registering a New DataModule

1. Subclass `BaseTimeseriesDataModule` (or `TimeseriesDataModule` / `AtomisticTrajectoryDataModule`), define `_IDENTIFIER`, `_REQUIRED_ARGS`, `_OPTIONAL_ARGS`, `get_context_length()`, and `get_prediction_length()`.
2. Register the identifier (and any aliases) in [`surrogate_dynamics/datamodules/__init__.py`](__init__.py) under `_BUILTINS`.
