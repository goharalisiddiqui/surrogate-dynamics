# `surrogate_dynamics.datareaders`

Data readers ingest external time-series corpora and expose them through the `collective_encoder.datareaders.base.BaseDataReader` interface for `TimeseriesDataModule` (and its univariate/multivariate subclasses) during `surrogate-dynamics-prepare`. All built-in readers are registered under the `"datareaders"` plugin kind in [`__init__.py`](__init__.py).

> **Note on Atomistic Trajectories:** For molecular dynamics trajectories (`COMPRESSED_TRAJECTORY` / `XTC`, `MD17`, `PLUMED_OUTPUT`), `surrogate_dynamics` uses the trajectory readers registered in `collective-encoder` together with `ATOMISTIC_TRAJECTORY` or `HETEROGENEOUS_ATOMISTIC_TRAJECTORY` DataModules.

---

## Registered Modules

| Identifier / Alias | Class | Source File | Summary |
| :--- | :--- | :--- | :--- |
| *(abstract)* | `HuggingfaceReaderBase` | [`huggingface/base.py`](huggingface/base.py) | Abstract streaming reader built on Hugging Face `datasets` (`IterableDataset` streaming, fixed-window chunking, local Arrow disk caching, and `MAX_DATAPOINTS = 10000` cap). |
| `GIFT-EVAL`, `GIFT-EVAL-PRETRAIN` | `GiftEvalReader` | [`huggingface/gift_eval.py`](huggingface/gift_eval.py) | Streams and slices sub-datasets from Salesforce's `Salesforce/GiftEvalPretrain` (default) or `Salesforce/GiftEval` Hugging Face Hub repositories into fixed `(sequence_length, n_features)` chunks. |

---

## Configuration Usage

Configured inside `datamodule_args` when using `TIMESERIES`, `UNIVARIATE_TIMESERIES`, or `MULTIVARIATE_TIMESERIES` DataModules:

```yaml
datamodule_type: MULTIVARIATE_TIMESERIES
datamodule_args:
    train_size: 2000
    validation_size: 400
    test_size: 400
    batch_size: 32
    context_length: 64
    prediction_length: 16

    datareader_type: GIFT-EVAL
    datareader_args:
        repo_id: Salesforce/GiftEvalPretrain
        sub_dataset: electricity
        split: train
        n_datapoints: 5000
        data_dir: ./data/gift_eval_cache
        force_download: False
```

> `sequence_length` is automatically injected into `datareader_args` by `TimeseriesDataModule` from `sequence_length` or `input_chunk_length + output_chunk_length * n_seq_per_sample`, and `n_datapoints` is synchronized from `datamodule_args.max_datapoints` when set.

---

## `HuggingfaceReaderBase` (Abstract Base)

Defined in [`huggingface/base.py`](huggingface/base.py). Inherits from `collective_encoder.datareaders.base.BaseDataReader`.

### Streaming & Caching Pipeline
1. Streams shards lazily with `datasets.load_dataset(..., streaming=True)` (falling back to `hf://datasets/<repo_id>/<sub_dataset>/*.arrow` for Arrow `save_to_disk` subdirectories).
2. Maps raw records through `_chunk_batch()` with `batched=True, batch_size=1` to produce 2-D arrays of shape `(sequence_length, n_features)`.
3. Caps collected chunks at `min(n_datapoints, MAX_DATAPOINTS)` where `MAX_DATAPOINTS = 10000`.
4. Caches the chunked dataset locally via `Dataset.save_to_disk()` under:
   `<data_dir>/<repo_slug>__<sub_slug>__<split>__seq<sequence_length>__n<n_datapoints>/`
   so subsequent runs load immediately offline unless `force_download: True`.
5. Implements `release_memory()` so `BaseDataModule.release_reader_memory()` frees the cached Hugging Face dataset and NumPy arrays (`hf_dataset`, `raw_data`, `data`) after splits are constructed.

Compatible labelers: all `BaseDataReader._COMPATIBLE_LABELERS` plus `"FROM_EXTERNAL"`.

### Required Arguments

| Option | Type | Description |
| :--- | :--- | :--- |
| `sub_dataset` | `str` | Name or relative path of the sub-dataset inside the Hugging Face dataset repository (e.g., `"electricity"`, `"m4_hourly"`). |
| `sequence_length` | `int` | Positive integer length of each sliced time-series chunk. Automatically populated by `TimeseriesDataModule` if configured via `context_length` / `prediction_length`. |

### Optional Arguments

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `n_datapoints` | `int` | `10000` | Maximum number of fixed-length chunks to stream and cache. Must be a positive integer $\le$ `MAX_DATAPOINTS` (`10000`). |
| `data_dir` | `str \| None` | `None` | Local directory for caching Arrow datasets. Defaults to `<exec_dir>/<identifier>_data` (e.g., `./gift_eval_data`). |
| `repo_id` | `str \| None` | `None` | Hugging Face dataset repository ID. Subclasses supply a default if `None`. |
| `split` | `str` | `"train"` | Hugging Face dataset split to stream. |
| `force_download` | `bool` | `False` | If `True`, ignore any existing local Arrow cache and re-stream from Hugging Face Hub. |

### Inherited Options (`BaseDataReader`)

| Option | Type | Default | Inherited From | Description |
| :--- | :--- | :--- | :--- | :--- |
| `processors` | `list[dict]` | `[]` | `BaseDataReader` | Ordered list of trajectory processors (`{type: ..., args: ...}`) applied before/after reading splits. |
| `non_readability_tolerance` | `float` | `0.02` | `BaseDataReader` | Maximum fraction of unreadable/out-of-bounds indices allowed per split before raising an error. |

---

## `GiftEvalReader` (`GIFT-EVAL`, `GIFT-EVAL-PRETRAIN`)

Defined in [`huggingface/gift_eval.py`](huggingface/gift_eval.py). Inherits all required, optional, and inherited arguments from `HuggingfaceReaderBase`.

### Specific Behavior & Defaults

- **Supported `repo_id` values**:
  - `"Salesforce/GiftEvalPretrain"` *(default when `repo_id` is omitted)*
  - `"Salesforce/GiftEval"`
- **Layout normalization**: Converts univariate 1-D GIFT-Eval arrays `(T,)` to `(T, 1)` and multivariate 2-D arrays `(n_features, T)` to `(T, n_features)` before slicing into non-overlapping windows of length `sequence_length`.
- **Extracted columns** (stored in `self.raw_data` for labelers and `DartsTimeseriesDataset._prepare_dataset()`):
  - `target`: `(n_datapoints, sequence_length, n_features)` float32 array
  - `item_id`, `freq`, `start`: per-chunk metadata strings (automatically picked up by `DartsTimeseriesDataset` to build a `DatetimeIndex`)
  - `past_feat_dynamic_real`: included automatically when present and aligned in all records.
- **Discovery helper**: Call `GiftEvalReader.list_available_sub_datasets(repo_id=...)` programmatically to query available sub-datasets from the Hugging Face Hub API.
- **Offline cache support**: When the target cache directory already exists under `data_dir`, online Hub validation via `HfApi` is skipped automatically.

---

## Registering a New Data Reader

1. Subclass `HuggingfaceReaderBase` (for Hugging Face datasets) or `BaseDataReader`, set `_IDENTIFIER`, and implement `_get_repo_id()`, `_validate_sub_dataset()`, and `_chunk_batch()`.
2. Register the identifier in [`surrogate_dynamics/datareaders/__init__.py`](__init__.py) under `_BUILTINS`.
