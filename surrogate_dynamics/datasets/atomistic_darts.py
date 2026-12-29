import copy
import inspect
import math
import os
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import ase
import numpy as np
import torch
import torch.nn as nn
from collective_encoder.common.registry import get_module
from collective_encoder.datareaders.base import BaseDataReader
from collective_encoder.datasets.base import BaseDataset
from collective_encoder.datasets.resolver import get_dataset_cls_dl
from darts import TimeSeries
from torch.utils.data import Dataset
from torch_geometric.data import Data as PyGData
from torch_geometric.loader import DataLoader as PyGDataLoader
from tqdm import tqdm

from surrogate_dynamics.datasets.darts_timeseries import DartsTimeseriesDataset
from surrogate_dynamics.utils import (
    get_model_dtype,
    load_embedding_layer,
    load_model_from_dir,
)


class AtomisticDarts(DartsTimeseriesDataset):
    """
    Atomistic trajectory dataset backed by :class:`darts.TimeSeries` that inherits
    from :class:`~surrogate_dynamics.datasets.darts_timeseries.DartsTimeseriesDataset`.

    Designed to work with
    :class:`~surrogate_dynamics.datamodules.atomistic_trajectory.AtomisticTrajectoryDataModule`
    (and :class:`~collective_encoder.datamodules.coordinates.CoordinatesDataModule`).
    Takes a list of :class:`ase.Atoms` structures representing consecutive trajectory
    frames grouped into sequences of length ``sequence_length``, extracts per-frame
    atomistic features using any coordinate dataset from ``collective_encoder.datasets``
    (e.g., ``POSITIONS``, ``DISTANCES``, ``BONDGRAPH``, ``BONDGRAPH_LATENT``, ``SOAP``,
    ``SOAP_POWER_SPECTRUM``), passes each frame's representation through an embedding
    layer (by default :class:`torch.nn.Flatten`), reshapes the embedded frame vectors
    into a 3-D array of shape ``(n_sequences, sequence_length, embedding_dim)``, and
    initializes the parent :class:`DartsTimeseriesDataset`.

    Parameters
    ----------
    structures : list of ase.Atoms, optional
        Flat list of ``n_sequences * sequence_length`` molecular structures read by
        the trajectory datareader.
    labels : list or numpy.ndarray, optional
        Target labels corresponding to each structure (length ``n_sequences * sequence_length``)
        or to each sequence (length ``n_sequences``).
    args : dict, optional
        Configuration dictionary supporting all :class:`DartsTimeseriesDataset`
        arguments plus:
        - ``feature_dataset`` (str or type, required): Identifier (e.g., ``"POSITIONS"``,
          ``"DISTANCES"``, ``"BONDGRAPH"``, ``"SOAP"``) or class of the coordinate
          feature dataset in ``collective_encoder.datasets``.
        - ``feature_dataset_args`` (dict, optional): Arguments forwarded to the
          underlying coordinate feature dataset.
        - ``embedding_layer`` (torch.nn.Module or str or Path, optional): PyTorch module
          or path to a saved PyTorch / TorchScript module that maps each frame's extracted
          features to a 1-D embedding vector. Defaults to ``None``, which uses
          ``torch.nn.Flatten(start_dim=1)``.
        - ``chunk_length`` (int, optional): Number of frames per sequence chunk when
          set by datareader processors.
    datapoints : numpy.ndarray or Sequence[TimeSeries], optional
        Pre-computed 3-D time-series array or sequence of :class:`darts.TimeSeries`
        objects (supported when ``structures`` is omitted).
    kwargs : dict
        Additional keyword arguments forwarded to :class:`DartsTimeseriesDataset`.
    """

    _IDENTIFIER = "ATOMISTIC_DARTS"
    _REQUIRED_ARGS: List[str] = DartsTimeseriesDataset._REQUIRED_ARGS + [
        "feature_dataset",
    ]
    _OPTIONAL_ARGS: Dict[str, Any] = {
        **DartsTimeseriesDataset._OPTIONAL_ARGS,
        "feature_dataset_args": None,
        "embedding_layer": None,
        "chunk_length": None,
        "model_type": None,
        "network_type": None,
        "species_covariate_encoding": "scalar",
        "num_species": None,
        "embed_batch_size": 512,
        "embed_num_workers": 4,
        "embed_device": "auto",
        "keep_feature_dataset": False,
    }

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # ChunkProcessor.get_dataset_wrapper dynamically creates a WrapperDataset
        # subclass whose __getitem__ attempts to re-chunk the returned item.
        # Because AtomisticDarts already groups frames into sequences during __init__
        # and returns (sample_dict, label) from DartsTimeseriesDataset.__getitem__,
        # preserve AtomisticDarts.__getitem__ on WrapperDataset.
        if cls.__name__.startswith("Chunked"):
            cls.__getitem__ = AtomisticDarts.__getitem__

    def _print_init_banner(self) -> None:
        if getattr(self, "_init_banner_printed", False):
            return
        self._init_banner_printed = True
        super()._print_init_banner()

    @classmethod
    def _prepare_dataset(
        cls,
        dataset_args: Dict[str, Any],
        datareader: Optional[BaseDataReader],
    ) -> Tuple[type, Dict[str, Any], type]:
        """
        Prepare dataset arguments and underlying ``feature_dataset_args`` using
        metadata from ``datareader`` when available.
        """
        prepared_args = dict(dataset_args or {})
        feature_dataset = prepared_args.get("feature_dataset")
        feature_dataset_args = dict(prepared_args.get("feature_dataset_args") or {})

        if feature_dataset is not None and datareader is not None:
            if isinstance(feature_dataset, str):
                _, feature_dataset_args, _ = get_dataset_cls_dl(
                    feature_dataset, feature_dataset_args, datareader
                )
            elif isinstance(feature_dataset, type) and issubclass(
                feature_dataset, BaseDataset
            ):
                _, feature_dataset_args, _ = feature_dataset._prepare_dataset(
                    feature_dataset_args, datareader
                )
        prepared_args["feature_dataset_args"] = feature_dataset_args

        if datareader is not None and hasattr(datareader, "get_processors"):
            chunk_len: Optional[int] = None
            cg_window: int = 1
            for proc in datareader.get_processors():
                proc_id = str(getattr(proc, "_IDENTIFIER", "")).upper()
                if proc_id == "CHUNK":
                    chunk_len = getattr(proc, "chunk_length", None) or getattr(
                        proc, "sequence_length", None
                    )
                elif proc_id == "COARSE_GRAIN":
                    cg_window *= max(1, int(getattr(proc, "cg_window", 1) or 1))
            if chunk_len is not None and prepared_args.get("chunk_length") is None:
                prepared_args["chunk_length"] = max(
                    1, math.ceil(int(chunk_len) / cg_window)
                )

        return super()._prepare_dataset(prepared_args, datareader)

    _EMBEDDING_CACHE: "weakref.WeakValueDictionary[Tuple[str, int, torch.dtype], nn.Module]" = (
        weakref.WeakValueDictionary()
    )

    @staticmethod
    def _compute_path_mtime_ns(abs_path: str) -> int:
        """
        Return a modification-time fingerprint in nanoseconds for ``abs_path``.

        For run directories containing ``checkpoints/*.ckpt`` and/or
        ``run_config.yaml``, incorporates the maximum mtime across those files
        so overwriting a checkpoint invalidates ``_EMBEDDING_CACHE``.
        """
        try:
            latest = os.stat(abs_path).st_mtime_ns
        except OSError:
            return 0
        if os.path.isdir(abs_path):
            candidates: List[str] = [os.path.join(abs_path, "run_config.yaml")]
            ckpt_dir = os.path.join(abs_path, "checkpoints")
            if os.path.isdir(ckpt_dir):
                try:
                    for fname in os.listdir(ckpt_dir):
                        if fname.endswith(".ckpt"):
                            candidates.append(os.path.join(ckpt_dir, fname))
                except OSError:
                    pass
            for cand in candidates:
                try:
                    latest = max(latest, os.stat(cand).st_mtime_ns)
                except OSError:
                    continue
        return latest

    def __init__(
        self,
        structures: Optional[List[ase.Atoms]] = None,
        labels: Optional[Union[np.ndarray, Sequence[Any]]] = None,
        args: Optional[Dict[str, Any]] = None,
        datapoints: Optional[
            Union[np.ndarray, Sequence[Union[np.ndarray, TimeSeries]]]
        ] = None,
        **kwargs,
    ):
        Dataset.__init__(self)
        BaseDataset.__init__(self, args=args, **kwargs)
        self._np_dtype = np.float64 if self.dtype == torch.float64 else np.float32
        self.dict_label_slices: Dict[str, Tuple[int, int]] = {}
        self.dict_label_total_width: int = 0
        self._embedding_layer_source: Optional[str] = (
            os.path.abspath(str(self.embedding_layer))
            if isinstance(self.embedding_layer, (str, Path, os.PathLike))
            else None
        )

        if labels is None:
            labels = []

        if structures is not None:
            self.feature_dataset_instance = self._create_feature_dataset(
                structures=structures,
                labels=labels,
                **kwargs,
            )
            self.embedding_model = self._load_embedding_layer(self.embedding_layer)
            embedded_frames = self._embed_dataset(
                self.feature_dataset_instance, self.embedding_model
            )
            if not getattr(self, "keep_feature_dataset", False):
                self.feature_dataset_instance = None
            datapoints, grouped_labels = self._reshape_sequences(
                embedded_frames, labels
            )
            seq_len = self._get_effective_sequence_length()
            species_ids: List[Optional[int]] = []
            if len(structures) >= seq_len:
                for i in range(len(datapoints)):
                    chunk_structs = structures[i * seq_len : (i + 1) * seq_len]
                    chunk_sids = {
                        s.info.get("species_id")
                        for s in chunk_structs
                        if "species_id" in s.info
                    }
                    if len(chunk_sids) > 1:
                        self.raise_error(
                            f"Sequence chunk {i} spans multiple species IDs: {chunk_sids}. "
                            "Each sequence chunk must originate from a single species."
                        )
                    species_ids.append(next(iter(chunk_sids)) if chunk_sids else None)
        elif datapoints is not None:
            self.feature_dataset_instance = None
            self.embedding_model = self._load_embedding_layer(self.embedding_layer)
            grouped_labels = labels
            species_ids = []
        else:
            self.raise_error(
                "Either 'structures' or 'datapoints' must be provided to AtomisticDarts."
            )

        if species_ids and any(sid is not None for sid in species_ids):
            sid_col = self._encode_species_static_covariates(species_ids)
            if self.static_covariates is None:
                self.static_covariates = sid_col
            else:
                existing_sc = np.asarray(self.static_covariates, dtype=self._np_dtype)
                if existing_sc.ndim == 1:
                    existing_sc = np.repeat(existing_sc[np.newaxis, :], len(sid_col), axis=0)
                self.static_covariates = np.concatenate([existing_sc, sid_col], axis=-1)

        self._init_from_datapoints(datapoints=datapoints, labels=grouped_labels)

        if species_ids:
            for idx, sid in enumerate(species_ids):
                if sid is not None and idx < len(self.samples):
                    self.samples[idx]["species_id"] = torch.tensor(int(sid), dtype=torch.long)

    def _encode_species_static_covariates(
        self, species_ids: Sequence[Optional[int]]
    ) -> np.ndarray:
        """Encode per-sequence species IDs as scalar or one-hot static covariates.

        Parameters
        ----------
        species_ids : sequence of int or None
            Per-sequence integer species identifiers.

        Returns
        -------
        numpy.ndarray
            2-D ``float32`` array of shape ``(n_sequences, 1)`` for ``"scalar"``
            encoding or ``(n_sequences, num_species)`` for ``"onehot"`` encoding.

        Raises
        ------
        ValueError
            If ``species_covariate_encoding`` is unsupported or a species ID falls
            outside ``[0, num_species)``.
        """
        encoding = str(self.species_covariate_encoding or "scalar").strip().lower()
        int_sids = [int(sid if sid is not None else 0) for sid in species_ids]

        if encoding == "scalar":
            return np.array([[float(sid)] for sid in int_sids], dtype=np.float32)

        if encoding in ("onehot", "one_hot", "one-hot"):
            width = (
                int(self.num_species)
                if self.num_species is not None
                else (max(int_sids) + 1 if int_sids else 1)
            )
            if width <= 0:
                self.raise_error(
                    f"num_species must be positive for one-hot encoding, got {width}."
                )
            invalid = [sid for sid in int_sids if sid < 0 or sid >= width]
            if invalid:
                self.raise_error(
                    f"Species ID(s) {sorted(set(invalid))} out of range for "
                    f"one-hot encoding with num_species={width}."
                )
            onehot = np.zeros((len(int_sids), width), dtype=np.float32)
            if int_sids:
                onehot[np.arange(len(int_sids)), int_sids] = 1.0
            return onehot

        self.raise_error(
            f"Unsupported species_covariate_encoding='{self.species_covariate_encoding}'. "
            "Expected 'scalar' or 'onehot'."
        )

    # ------------------------------------------------------------------
    # Internal Helpers: Feature Dataset & Embedding Layer
    # ------------------------------------------------------------------

    def _create_feature_dataset(
        self,
        structures: List[ase.Atoms],
        labels: Union[np.ndarray, Sequence[Any]],
        **kwargs,
    ) -> BaseDataset:
        """
        Instantiate the configured coordinate dataset from ``collective_encoder.datasets``.
        """
        if isinstance(self.feature_dataset, str):
            feature_dataset_cls = get_module("datasets", self.feature_dataset)
        elif isinstance(self.feature_dataset, type) and issubclass(
            self.feature_dataset, BaseDataset
        ):
            feature_dataset_cls = self.feature_dataset
        else:
            self.raise_error(
                f"Invalid feature_dataset={self.feature_dataset!r}. Expected a dataset "
                "identifier string or BaseDataset subclass."
            )

        f_args = dict(self.feature_dataset_args or {})
        init_params = inspect.signature(feature_dataset_cls.__init__).parameters

        if 'precompute_graphs' in feature_dataset_cls._OPTIONAL_ARGS:
            f_args.setdefault('precompute_graphs', False)

        call_kwargs = dict(kwargs)
        call_kwargs["args"] = f_args
        if "dataset_args" in init_params: # Backward compatibility for datasets that expect a `dataset_args` parameter
            call_kwargs["dataset_args"] = f_args

        # Ensure per-frame dummy labels exist if the inner dataset requires len(labels) == len(structures)
        if isinstance(labels, dict):
            has_matching_len = len(labels) > 0 and all(
                len(v) == len(structures) for v in labels.values()
            )
            inner_labels = (
                labels
                if has_matching_len
                else [[0.0] for _ in range(len(structures))]
            )
        else:
            inner_labels = (
                labels
                if (labels is not None and len(labels) == len(structures))
                else [[0.0] for _ in range(len(structures))]
            )

        self.log_info(
            f"Instantiating inner feature dataset '{feature_dataset_cls.__name__}' "
            f"for {len(structures)} frames..."
        )
        return feature_dataset_cls(
            structures=structures,
            labels=inner_labels,
            **call_kwargs,
        )

    def _load_model_from_dir(self, load_path: str) -> nn.Module:
        """
        Load a :class:`~collective_encoder.models.base.CEModelBase` from a run directory
        following the checkpoint resolution and config loading logic in
        ``collective_encoder.ce_run_base.load_model``.

        Parameters
        ----------
        load_path : str
            Path to the ``collective-encoder`` run directory.

        Returns
        -------
        torch.nn.Module
            Loaded model instance.
        """
        return load_model_from_dir(self, load_path)

    def _load_embedding_layer(
        self, embedding_layer: Optional[Union[nn.Module, str, Path]]
    ) -> nn.Module:
        """
        Resolve ``embedding_layer`` into an evaluated :class:`torch.nn.Module`.
        Defaults to :class:`torch.nn.Flatten` when ``embedding_layer`` is ``None``.
        Reuses an already-loaded module from a weak-reference cache when the same
        filesystem path is loaded across train/val/test/predict splits so
        ``datamodule.pth`` deduplicates the weights.

        Parameters
        ----------
        embedding_layer : torch.nn.Module or str or pathlib.Path or None
            Embedding model instance, run directory path, or file path.

        Returns
        -------
        torch.nn.Module
            Resolved model in evaluation mode with frozen parameters.
        """
        cache_key: Optional[Tuple[str, int, torch.dtype]] = None
        if isinstance(embedding_layer, (str, Path, os.PathLike)):
            abs_path = os.path.abspath(str(embedding_layer))
            mtime_ns = self._compute_path_mtime_ns(abs_path)
            cache_key = (abs_path, mtime_ns, self.dtype)
            cached = self._EMBEDDING_CACHE.get(cache_key)
            if cached is not None:
                self._use_get_latent = hasattr(cached, "get_latent")
                return cached

        model, self._use_get_latent = load_embedding_layer(
            self, embedding_layer, feature_dataset=self.feature_dataset
        )
        if cache_key is not None:
            try:
                self._EMBEDDING_CACHE[cache_key] = model
            except TypeError:
                pass
        return model

    def _get_model_dtype(self, model: nn.Module) -> torch.dtype:
        """
        Infer the floating-point dtype expected by ``model`` from its parameters/buffers.

        Parameters
        ----------
        model : torch.nn.Module
            PyTorch module to inspect.

        Returns
        -------
        torch.dtype
            Floating-point dtype of ``model``.
        """
        return get_model_dtype(model, default_dtype=self.dtype)

    @staticmethod
    def _get_model_device(model: nn.Module) -> torch.device:
        """
        Infer the device of ``model`` from its parameters or buffers.

        Parameters
        ----------
        model : torch.nn.Module
            PyTorch module to inspect.

        Returns
        -------
        torch.device
            Device of ``model`` (defaults to ``cpu`` if parameterless).
        """
        first_param = next(model.parameters(), None)
        if first_param is not None:
            return first_param.device
        first_buf = next(model.buffers(), None)
        if first_buf is not None:
            return first_buf.device
        return torch.device("cpu")

    def _encode_single_item(self, model: nn.Module, item: Any) -> torch.Tensor:
        """
        Encode a single frame's feature representation (tensor or PyG Data) into a 1-D tensor.
        """
        model_dtype = self._get_model_dtype(model)
        model_device = self._get_model_device(model)
        features = item[0] if isinstance(item, tuple) else item

        if isinstance(features, np.ndarray):
            features = torch.as_tensor(features, dtype=model_dtype)

        if isinstance(features, torch.Tensor):
            if features.is_floating_point() and features.dtype != model_dtype:
                features = features.to(dtype=model_dtype)
            batched = features.unsqueeze(0).to(model_device)
            if getattr(self, "_use_get_latent", False):
                try:
                    out = model.get_latent(batched)
                except RuntimeError:
                    out = model.get_latent(batched.flatten(start_dim=1))
            elif hasattr(model, "_encode"):
                out = model._encode(batched)
            else:
                try:
                    out = model(batched)
                except RuntimeError:
                    out = model(batched.flatten(start_dim=1))
        else:
            # Graph / PyG Data object
            feat_obj = features.clone() if hasattr(features, "clone") else features
            if hasattr(feat_obj, "keys") and callable(feat_obj.keys):
                for key in feat_obj.keys():
                    val = feat_obj[key]
                    if (
                        isinstance(val, torch.Tensor)
                        and val.is_floating_point()
                        and val.dtype != model_dtype
                    ):
                        feat_obj[key] = val.to(dtype=model_dtype)
            if hasattr(feat_obj, "to"):
                feat_obj = feat_obj.to(model_device)
            if getattr(self, "_use_get_latent", False):
                out = model.get_latent(feat_obj)
            elif hasattr(model, "_encode"):
                out = model._encode(feat_obj)
            else:
                out = model(feat_obj)

        if isinstance(out, (tuple, list)):
            out = out[0]
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out, dtype=self.dtype)
        return out.detach().cpu().reshape(-1)

    def _resolve_embed_device(self) -> torch.device:
        """
        Resolve the target torch device for :meth:`_embed_dataset`.

        Returns
        -------
        torch.device
            ``cuda`` when ``embed_device == 'auto'`` and CUDA is available,
            ``cpu`` otherwise, or the explicitly requested device.
        """
        raw = str(getattr(self, "embed_device", "auto") or "auto").strip().lower()
        if raw == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(raw)

    def _run_model_encode(self, model: nn.Module, batch_input: Any) -> torch.Tensor:
        """
        Run ``model`` on a batched tensor or PyG ``Batch`` and return the latent tensor.

        Parameters
        ----------
        model : torch.nn.Module
            Frozen embedding model in eval mode.
        batch_input : torch.Tensor or torch_geometric.data.Batch
            Batched features or graphs on the same device as ``model``.

        Returns
        -------
        torch.Tensor
            Output embedding tensor.
        """
        if isinstance(batch_input, torch.Tensor):
            if getattr(self, "_use_get_latent", False):
                try:
                    out = model.get_latent(batch_input)
                except RuntimeError:
                    out = model.get_latent(batch_input.flatten(start_dim=1))
            elif hasattr(model, "_encode"):
                out = model._encode(batch_input)
            else:
                try:
                    out = model(batch_input)
                except RuntimeError:
                    out = model(batch_input.flatten(start_dim=1))
        else:
            if getattr(self, "_use_get_latent", False):
                out = model.get_latent(batch_input)
            elif hasattr(model, "_encode"):
                out = model._encode(batch_input)
            else:
                out = model(batch_input)

        if isinstance(out, (tuple, list)):
            out = out[0]
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out, dtype=self.dtype)
        return out

    def _embed_pyg_dataset(
        self,
        feature_ds: BaseDataset,
        model: nn.Module,
        model_dtype: torch.dtype,
        target_device: torch.device,
        batch_size: int,
        num_workers: int,
    ) -> np.ndarray:
        """
        Encode a PyG graph dataset in parallel batches using
        :class:`torch_geometric.loader.DataLoader`.

        Parameters
        ----------
        feature_ds : BaseDataset
            Graph dataset returning :class:`torch_geometric.data.Data` items.
        model : torch.nn.Module
            Embedding model already placed on ``target_device``.
        model_dtype : torch.dtype
            Expected floating-point dtype of ``model``.
        target_device : torch.device
            Execution device (``cuda`` or ``cpu``).
        batch_size : int
            Number of graphs per batch.
        num_workers : int
            DataLoader worker count for parallel graph construction.

        Returns
        -------
        numpy.ndarray
            Float32 embedding matrix of shape ``(len(feature_ds), embedding_dim)``.
        """
        n_frames = len(feature_ds)
        eff_workers = int(num_workers) if n_frames >= batch_size else 0
        try:
            loader = PyGDataLoader(
                feature_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=eff_workers,
            )
            iterator = iter(loader)
            first_batch = next(iterator)
        except Exception:
            if eff_workers > 0:
                loader = PyGDataLoader(
                    feature_ds,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0,
                )
                iterator = iter(loader)
                first_batch = next(iterator)
            else:
                raise

        np_dtype = self._np_dtype

        def _cast_and_encode(batch_obj: Any) -> np.ndarray:
            b = batch_obj[0] if isinstance(batch_obj, (tuple, list)) else batch_obj
            for key in b.keys():
                val = b[key]
                if (
                    isinstance(val, torch.Tensor)
                    and val.is_floating_point()
                    and val.dtype != model_dtype
                ):
                    b[key] = val.to(dtype=model_dtype)
            b = b.to(target_device)
            out = self._run_model_encode(model, b)
            return out.detach().cpu().numpy().astype(np_dtype, copy=False)

        first_emb = _cast_and_encode(first_batch)
        if first_emb.ndim == 1:
            first_emb = first_emb.reshape(1, -1)
        n_first = first_emb.shape[0]
        emb_dim = int(np.prod(first_emb.shape[1:]))
        result = np.empty((n_frames, emb_dim), dtype=np_dtype)
        result[:n_first] = first_emb.reshape(n_first, emb_dim)
        offset = n_first

        total_batches = (n_frames + batch_size - 1) // batch_size
        pbar = tqdm(
            iterator,
            total=max(0, total_batches - 1),
            desc=f"Embedding graphs ({target_device.type}, bs={batch_size})",
            disable=not getattr(self, "verbose", True),
            dynamic_ncols=True,
        )
        for batch_obj in pbar:
            emb = _cast_and_encode(batch_obj)
            bs_cur = emb.shape[0]
            result[offset : offset + bs_cur] = emb.reshape(bs_cur, emb_dim)
            offset += bs_cur

        if offset != n_frames:
            raise RuntimeError(
                f"Batched PyG embedding produced {offset} rows, expected {n_frames}."
            )
        return result

    def _embed_dataset(
        self, feature_ds: BaseDataset, model: nn.Module
    ) -> np.ndarray:
        """
        Pass all frames from ``feature_ds`` through ``model`` using batched,
        multi-worker, device-accelerated inference and return a 2-D float32
        NumPy array of shape ``(total_frames, embedding_dim)``.

        Parameters
        ----------
        feature_ds : BaseDataset
            Inner coordinate/graph feature dataset.
        model : torch.nn.Module
            Frozen embedding model in evaluation mode.

        Returns
        -------
        numpy.ndarray
            Embedded frame array of shape ``(total_frames, embedding_dim)``.
        """
        np_dtype = self._np_dtype
        n_frames = len(feature_ds)
        if n_frames == 0:
            return np.empty((0, 0), dtype=np_dtype)

        model_dtype = self._get_model_dtype(model)
        batch_size = max(1, int(getattr(self, "embed_batch_size", 512) or 512))
        num_workers = max(0, int(getattr(self, "embed_num_workers", 4) or 0))
        target_device = self._resolve_embed_device()

        orig_device = self._get_model_device(model)

        self.log_info(
            f"Embedding {n_frames} frames with {type(model).__name__} "
            f"(device={target_device}, batch_size={batch_size}, num_workers={num_workers})..."
        )

        # Avoid mutating a shared cached model's device in-place via .to().
        if target_device != orig_device:
            if isinstance(model, torch.jit.ScriptModule):
                self.log_warn(
                    f"TorchScript module {type(model).__name__} does not support deepcopy; "
                    f"embedding on original device ({orig_device}) instead."
                )
                exec_model = model
                target_device = orig_device
            else:
                try:
                    exec_model = copy.deepcopy(model).to(target_device)
                except Exception:
                    self.log_warn(
                        f"Could not deepcopy {type(model).__name__} for device={target_device}; "
                        f"embedding on original device ({orig_device}) instead."
                    )
                    exec_model = model
                    target_device = orig_device
        else:
            exec_model = model

        with torch.inference_mode():
            first_item = feature_ds[0]
            first_feat = (
                first_item[0] if isinstance(first_item, tuple) else first_item
            )

            # Fast batched path for tensor/NumPy feature datasets
            if isinstance(first_feat, (torch.Tensor, np.ndarray)):
                try:
                    result: Optional[np.ndarray] = None
                    offset = 0
                    for start in tqdm(
                        range(0, n_frames, batch_size),
                        desc=f"Embedding frames ({target_device.type}, bs={batch_size})",
                        disable=not getattr(self, "verbose", True),
                        dynamic_ncols=True,
                    ):
                        end = min(start + batch_size, n_frames)
                        chunk_feats = []
                        for i in range(start, end):
                            item = feature_ds[i]
                            f = item[0] if isinstance(item, tuple) else item
                            t = (
                                f
                                if isinstance(f, torch.Tensor)
                                else torch.as_tensor(f, dtype=model_dtype)
                            )
                            if t.is_floating_point() and t.dtype != model_dtype:
                                t = t.to(dtype=model_dtype)
                            chunk_feats.append(t)
                        batch_tensor = torch.stack(chunk_feats, dim=0).to(
                            target_device
                        )
                        out = self._run_model_encode(exec_model, batch_tensor)
                        emb_np = (
                            out.detach()
                            .cpu()
                            .reshape(end - start, -1)
                            .numpy()
                            .astype(np_dtype, copy=False)
                        )
                        if result is None:
                            result = np.empty(
                                (n_frames, emb_np.shape[1]), dtype=np_dtype
                            )
                        result[offset : offset + emb_np.shape[0]] = emb_np
                        offset += emb_np.shape[0]
                    if result is not None and offset == n_frames:
                        return result
                except Exception as exc:
                    self.log_warn(
                        f"Batched tensor embedding failed ({exc}); falling back to "
                        "sequential per-frame CPU embedding."
                    )

            # Fast batched multi-worker path for PyG graph feature datasets
            if isinstance(first_feat, PyGData):
                try:
                    return self._embed_pyg_dataset(
                        feature_ds=feature_ds,
                        model=exec_model,
                        model_dtype=model_dtype,
                        target_device=target_device,
                        batch_size=batch_size,
                        num_workers=num_workers,
                    )
                except Exception as exc:
                    self.log_warn(
                        f"Batched PyG embedding failed ({exc}); falling back to "
                        "sequential per-frame CPU embedding."
                    )

            # Per-frame fallback on original model/device (no in-place .to())
            encoded_list = [
                self._encode_single_item(model, feature_ds[i]).numpy()
                for i in tqdm(
                    range(n_frames),
                    desc="Embedding frames (sequential)",
                    disable=not getattr(self, "verbose", True),
                    dynamic_ncols=True,
                )
            ]
            return np.stack(encoded_list, axis=0).astype(np_dtype)

    def _get_effective_sequence_length(self) -> int:
        """
        Determine the number of frames per sequence chunk.
        """
        if self.chunk_length is not None:
            return int(self.chunk_length)
        if self.sequence_length is not None:
            return int(self.sequence_length)
        n_seq = int(getattr(self, "n_seq_per_sample", 1) or 1)
        return int(self.context_length + self.prediction_length * n_seq)

    def _reshape_sequences(
        self,
        embedded_frames: np.ndarray,
        labels: Union[np.ndarray, Sequence[Any]],
    ) -> Tuple[np.ndarray, Union[np.ndarray, List[np.ndarray]]]:
        """
        Reshape flat embedded frames ``(n_sequences * seq_len, embedding_dim)`` into a
        3-D array ``(n_sequences, seq_len, embedding_dim)`` and group frame labels
        into ``n_sequences`` chunks.
        """
        total_frames = len(embedded_frames)
        seq_len = self._get_effective_sequence_length()
        if seq_len <= 0:
            self.raise_error(
                f"Effective sequence_length must be positive, got {seq_len}."
            )

        np_dtype = self._np_dtype
        if total_frames == 0:
            return np.empty((0, seq_len, 0), dtype=np_dtype), []

        if total_frames % seq_len != 0:
            self.raise_error(
                f"Total number of embedded frames ({total_frames}) is not divisible "
                f"by sequence length ({seq_len})."
            )

        n_sequences = total_frames // seq_len
        embedding_dim = embedded_frames.shape[-1]
        embedded_3d = embedded_frames.reshape(n_sequences, seq_len, embedding_dim)

        if isinstance(labels, dict):
            if len(labels) == 0:
                labels = []
            else:
                cols = []
                col_offset = 0
                slices: Dict[str, Tuple[int, int]] = {}
                for k, v in labels.items():
                    arr = (
                        v.detach().cpu().numpy()
                        if isinstance(v, torch.Tensor)
                        else np.asarray(v)
                    )
                    if arr.ndim == 1:
                        arr = arr.reshape(-1, 1)
                    elif arr.ndim > 2:
                        arr = arr.reshape(arr.shape[0], -1)
                    width = int(arr.shape[1])
                    slices[str(k)] = (col_offset, col_offset + width)
                    col_offset += width
                    cols.append(arr.astype(np_dtype))
                self.dict_label_slices = slices
                self.dict_label_total_width = col_offset
                labels = np.concatenate(cols, axis=1) if len(cols) > 1 else cols[0]

        if labels is None or len(labels) == 0:
            grouped_labels: List[np.ndarray] = [
                np.empty((0,), dtype=np_dtype) for _ in range(n_sequences)
            ]
        elif len(labels) == total_frames and seq_len > 1:
            grouped_labels = [
                np.asarray(labels[i * seq_len : (i + 1) * seq_len], dtype=np_dtype).reshape(seq_len, -1)
                for i in range(n_sequences)
            ]
        elif len(labels) == n_sequences:
            grouped_labels = [
                np.asarray(labels[i], dtype=np_dtype) for i in range(n_sequences)
            ]
        else:
            self.raise_error(
                f"Number of labels ({len(labels)}) must match either total frames "
                f"({total_frames}) or number of sequences ({n_sequences})."
            )

        return embedded_3d, grouped_labels
