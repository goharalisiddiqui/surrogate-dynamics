import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from collective_encoder.testplotters.simple import SimplePlotter

from surrogate_dynamics.utils import get_model_dtype, load_embedding_layer


class TimeseriesSimplePlotter(SimplePlotter):
    """
    Test plotter for surrogate dynamics models that decodes latent trajectory
    predictions through an embedding model before running :class:`SimplePlotter`.

    Inherits all selection, angle resolution (``cos_sin_to_angle``), 2D scatter
    plotting, and correlation matrix functionality from
    :class:`~collective_encoder.testplotters.simple.SimplePlotter`, while decoding
    collected forecast predictions ``pred`` via ``embedding_model.get_decoded()``
    (or ``embedding_model()``) prior to applying ``pred_selection`` /
    ``decode_selection``.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary for the test plotter.
        Required keys:
        - ``embedding_model`` (torch.nn.Module or str or pathlib.Path, optional):
          Default trained encoder-decoder model or run directory path used to decode
          latent vectors back into physical coordinates. When omitted, it is
          resolved from ``datamodule`` if provided. Can also be overridden per
          entry inside ``decoded_values``.
        - ``decoded_values`` (list of dict, optional): List of decoding block
          specifications. Each block supports:
          - ``source_dict`` (str): Source container name (``"pred"``, ``"meta"``,
            ``"latent"``, ``"labels"``, or ``"data"``).
          - ``source_key`` (str, optional): Key inside ``source_dict`` when it is a
            dictionary (e.g., ``"future_target"`` for ``meta``). Omit or set to
            ``None`` when ``source_dict`` is already an array/tensor (e.g., ``pred``).
          - ``selection`` (dict): Selection mapping applied to the decoded output
            via :meth:`BasePlotter._parse_selection`.
          - ``embedding_model`` (torch.nn.Module or str or pathlib.Path, optional):
            Optional per-block embedding model overriding the plotter default. If
            neither the block nor the plotter/``datamodule`` provides one, a
            ``ValueError`` is raised.
          - ``decode_batch_size`` (int, optional): Per-block chunk size overriding
            ``self.decode_batch_size``.
        - ``decode_selection`` (dict, optional): Legacy selection dictionary applied
          to decoded ``pred`` (alias for ``pred_selection``).
        - ``decode_batch_size`` (int, optional): Default maximum number of frames
          decoded per call to ``embedding_model``. Defaults to ``512``.
        - ``datamodule`` (BaseDataModule, optional): Active datamodule instance
          injected during testing for compatibility validation, topology access,
          and fallback ``embedding_model`` resolution.
    kwargs : dict
        Additional keyword arguments forwarded to
        :class:`~collective_encoder.common.module.CEModule`.
    """

    _IDENTIFIER = "SIMPLE"
    _PRESERVE_SEQUENCE_DIM: bool = False
    _COMPATIBLE_DATAMODULES: List[str] = []
    _COMPATIBLE_EMBEDDINGS: List[str] = []
    _REQUIRED_ARGS = SimplePlotter._REQUIRED_ARGS.copy()
    _OPTIONAL_ARGS = SimplePlotter._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "embedding_model": None,
        "decoded_values": None,
        "decode_selection": None,
        "decode_batch_size": 512,
        "datamodule": None,
        "plots_species_cb": None,
    })

    _VALID_DECODE_SOURCES = ("pred", "meta", "latent", "labels", "data")

    def __init__(self, args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """
        Initialize ``TimeseriesSimplePlotter``, resolve ``embedding_model``, and
        validate datamodule and embedding compatibility.

        Parameters
        ----------
        args : dict, optional
            Configuration dictionary containing ``embedding_model`` and plotting
            options.
        **kwargs
            Runtime keyword arguments forwarded to ``SimplePlotter``.
        """
        super().__init__(args=args, **kwargs)
        self._decoded_embedding_cache: Dict[Any, Any] = {}

        raw_emb = (
            self.embedding_model
            if self.embedding_model is not None
            else self._get_embedding_from_datamodule()
        )
        if raw_emb is not None:
            self.embedding_model = self._load_cached_embedding(raw_emb)
        else:
            self.embedding_model = None

        self.check_module_compatibility()
        if self.decode_selection is not None and self.pred_selection is None:
            self.pred_selection = self.decode_selection

        self._resolved_decoded_blocks: List[Dict[str, Any]] = []
        if self.decoded_values is not None:
            self._resolved_decoded_blocks = self._validate_and_resolve_decoded_values(
                self.decoded_values
            )

    def _get_embedding_from_datamodule(self) -> Any:
        """Extract ``embedding_model`` or ``embedding_layer`` from ``self.datamodule`` if present."""
        if self.datamodule is None:
            return None
        ds = (
            self.datamodule.get_any_dataset()
            if hasattr(self.datamodule, "get_any_dataset")
            else None
        )
        if ds is None:
            return None
        return getattr(ds, "embedding_model", None) or getattr(
            ds, "embedding_layer", None
        )

    def _load_cached_embedding(self, spec: Any) -> Any:
        """Load and cache an embedding model specification so duplicate paths load once."""
        if isinstance(spec, (str, Path, os.PathLike)):
            cache_key: Any = ("path", os.path.abspath(str(spec)))
        else:
            cache_key = ("id", id(spec))
        if cache_key not in self._decoded_embedding_cache:
            loaded, _ = load_embedding_layer(self, spec)
            self._decoded_embedding_cache[cache_key] = loaded
        return self._decoded_embedding_cache[cache_key]

    def _validate_and_resolve_decoded_values(
        self, blocks: Any
    ) -> List[Dict[str, Any]]:
        """Validate ``decoded_values`` config entries and resolve each block's embedding model."""
        if not isinstance(blocks, list):
            self.raise_error(
                f"'decoded_values' must be a list of decoding block dicts, got {type(blocks).__name__}."
            )
        resolved: List[Dict[str, Any]] = []
        for idx, block in enumerate(blocks):
            if not isinstance(block, dict):
                self.raise_error(
                    f"Each entry in 'decoded_values' must be a dict; entry {idx} is {type(block).__name__}."
                )
            source_dict = block.get("source_dict")
            if source_dict not in self._VALID_DECODE_SOURCES:
                self.raise_error(
                    f"decoded_values[{idx}]['source_dict'] must be one of "
                    f"{self._VALID_DECODE_SOURCES}, got {source_dict!r}."
                )
            selection = block.get("selection")
            if not isinstance(selection, dict) or len(selection) == 0:
                self.raise_error(
                    f"decoded_values[{idx}] must define a non-empty 'selection' dict."
                )
            block_emb_spec = block.get("embedding_model")
            if block_emb_spec is not None:
                emb_model = self._load_cached_embedding(block_emb_spec)
            elif self.embedding_model is not None:
                emb_model = self.embedding_model
            else:
                self.raise_error(
                    f"decoded_values[{idx}] has no 'embedding_model', and no default "
                    "'embedding_model' or 'datamodule' with an embedding layer was provided."
                )
            resolved.append({
                "source_dict": source_dict,
                "source_key": block.get("source_key"),
                "selection": selection,
                "embedding_model": emb_model,
                "decode_batch_size": block.get(
                    "decode_batch_size", self.decode_batch_size
                ),
            })
        return resolved

    def collection_list(self) -> List[str]:
        cols = list(super().collection_list())
        if "data" not in cols:
            cols.insert(0, "data")
        return cols

    @staticmethod
    def _species_ids_cache_key(
        species_ids: Optional[np.ndarray],
    ) -> Tuple[Any, ...]:
        """Return a hashable cache key uniquely representing ``species_ids``."""
        if species_ids is None:
            return (None,)
        arr = np.asarray(species_ids, dtype=np.int64).ravel()
        return (int(arr.size), arr.tobytes())

    def _pred_decode_cache_key(
        self,
        pred: Any,
        species_ids: Optional[np.ndarray],
    ) -> Tuple[Any, ...]:
        """
        Return a canonical decode cache key aligned to ``pred``'s decoded frame count.

        Aligning ``species_ids`` to the decoded frame count avoids redundant
        re-decoding in subclasses (such as :class:`GeometryDistributionPlotter`
        and :class:`InternalEnergyPlotter`) when ``self.vals['species_id']``
        was expanded to per-frame length during :meth:`plot`.
        """
        aligned_sids = species_ids
        if species_ids is not None and pred is not None and hasattr(pred, "shape"):
            shape = tuple(int(d) for d in pred.shape)
            if len(shape) == 2:
                n_frames = shape[0]
            elif len(shape) > 2:
                n_frames = int(np.prod(shape[:-1]))
            else:
                n_frames = 1 if len(shape) == 1 and shape[0] > 0 else 0
            if n_frames > 0:
                aligned_sids = self._align_species_length(species_ids, n_frames)
        return (
            id(pred),
            bool(getattr(self, "_PRESERVE_SEQUENCE_DIM", False)),
            self._species_ids_cache_key(aligned_sids),
        )

    def _check_selections_validity(self, selection: Any, data: Any, dataname: str) -> None:
        if not getattr(self, "_PRESERVE_SEQUENCE_DIM", False) or not selection:
            super()._check_selections_validity(selection, data, dataname)
            return

        if not isinstance(selection, dict):
            self.raise_error(f"{selection} must be a dictionary.")

        sel_type = type(next(iter(selection.values())))
        if sel_type not in (int, str, list):
            self.raise_error("Selection values must be int, str, or list.")
        for value in selection.values():
            if not isinstance(value, sel_type):
                raise ValueError(
                    f"All values in selection must be of the same type: {sel_type}."
                )

        if sel_type is int and isinstance(data, np.ndarray) and data.ndim == 3:
            for idx in selection.values():
                if idx >= data.shape[-1]:
                    raise ValueError(
                        f"Index {idx} exceeds the available data length "
                        f"(length {data.shape[-1]})."
                    )
            return

        if sel_type is list and isinstance(data, dict):
            for value in selection.values():
                if (
                    len(value) != 2
                    or not isinstance(value[0], str)
                    or not isinstance(value[1], int)
                ):
                    raise ValueError("List values must be of the form (str, int).")
                key, idx = value[0], value[1]
                if key not in data:
                    raise ValueError(
                        f"Key '{key}' from selection not found in '{dataname}'."
                    )
                if len(data[key].shape) < 2:
                    raise ValueError(
                        f"Data for key '{key}' must be at least 2D to select an index. "
                        f"Found shape: {data[key].shape} for key '{key}' in data."
                    )
                feat_dim = data[key].shape[-1] if data[key].ndim == 3 else data[key].shape[1]
                if idx >= feat_dim:
                    raise ValueError(
                        f"Index {idx} for key '{key}' exceeds the available data length "
                        f"(length {feat_dim})."
                    )
            return

        super()._check_selections_validity(selection, data, dataname)

    def _parse_selection(self, selection: Any, data: Any, dataname: str) -> Dict[str, Any]:
        if not selection:
            return {}
        if not getattr(self, "_PRESERVE_SEQUENCE_DIM", False):
            return super()._parse_selection(selection, data, dataname)

        self._check_selections_validity(selection, data, dataname)
        sel_type = type(next(iter(selection.values())))
        if sel_type is int and isinstance(data, np.ndarray) and data.ndim == 3:
            return {
                key: self._convert_to_numpy(data[..., idx])
                for key, idx in selection.items()
            }
        if sel_type is list and isinstance(data, dict):
            selected_data: Dict[str, Any] = {}
            for key, value in selection.items():
                arr = data[value[0]]
                sliced = arr[..., value[1]] if arr.ndim == 3 else arr[:, value[1]]
                selected_data[key] = self._convert_to_numpy(sliced)
            return self.cos_sin_to_angle(selected_data)
        return super()._parse_selection(selection, data, dataname)

    @classmethod
    def get_compatible_datamodules(cls) -> List[str]:
        """
        Return the list of compatible datamodule identifiers for this test plotter.

        Returns
        -------
        list of str
            Compatible datamodule identifiers (empty list means all datamodules are
            compatible).
        """
        return cls._COMPATIBLE_DATAMODULES

    @classmethod
    def get_compatible_embeddings(cls) -> List[str]:
        """
        Return the list of compatible embedding model identifiers for this test plotter.

        Returns
        -------
        list of str
            Compatible embedding model identifiers (empty list means all embeddings
            are compatible).
        """
        return cls._COMPATIBLE_EMBEDDINGS

    def check_datamodule_compatibility(self, datamodule: Any) -> None:
        """
        Verify that ``datamodule`` is compatible with ``_COMPATIBLE_DATAMODULES``.

        Parameters
        ----------
        datamodule : Any
            DataModule instance or identifier string to validate.

        Raises
        ------
        ValueError
            If ``_COMPATIBLE_DATAMODULES`` is non-empty and ``datamodule`` is missing
            or not listed in ``_COMPATIBLE_DATAMODULES``.
        """
        compatible_dmods = self.get_compatible_datamodules()
        if not compatible_dmods:
            return
        if datamodule is None:
            self.raise_error(
                f"{type(self).__name__} requires a compatible datamodule "
                f"{compatible_dmods}, but 'datamodule' was None."
            )
        dm_id = (
            datamodule
            if isinstance(datamodule, str)
            else getattr(datamodule, "_IDENTIFIER", None)
        )
        dm_cls_name = (
            datamodule if isinstance(datamodule, str) else type(datamodule).__name__
        )
        if dm_id not in compatible_dmods and dm_cls_name not in compatible_dmods:
            self.raise_error(
                f"Datamodule type '{dm_id or dm_cls_name}' is not compatible with "
                f"{type(self).__name__}, which only supports {compatible_dmods}."
            )

    def check_embedding_compatibility(self, embedding_model: Any) -> None:
        """
        Verify that ``embedding_model`` is compatible with ``_COMPATIBLE_EMBEDDINGS``.

        Parameters
        ----------
        embedding_model : Any
            Embedding model instance or identifier string to validate.

        Raises
        ------
        ValueError
            If ``_COMPATIBLE_EMBEDDINGS`` is non-empty and ``embedding_model`` is
            missing or not listed in ``_COMPATIBLE_EMBEDDINGS``.
        """
        compatible_embs = self.get_compatible_embeddings()
        if not compatible_embs:
            return
        if embedding_model is None:
            self.raise_error(
                f"{type(self).__name__} requires a compatible embedding model "
                f"{compatible_embs}, but 'embedding_model' was None."
            )
        emb_id = (
            embedding_model
            if isinstance(embedding_model, str)
            else getattr(embedding_model, "_IDENTIFIER", None)
        )
        emb_cls_name = (
            embedding_model
            if isinstance(embedding_model, str)
            else type(embedding_model).__name__
        )
        if emb_id not in compatible_embs and emb_cls_name not in compatible_embs:
            self.raise_error(
                f"Embedding model '{emb_id or emb_cls_name}' is not compatible with "
                f"{type(self).__name__}, which only supports {compatible_embs}."
            )

    def check_module_compatibility(self) -> None:
        """
        Check that both ``self.datamodule`` and ``self.embedding_model`` satisfy
        ``_COMPATIBLE_DATAMODULES`` and ``_COMPATIBLE_EMBEDDINGS``.
        """
        self.check_datamodule_compatibility(self.datamodule)
        self.check_embedding_compatibility(self.embedding_model)

    def _align_species_length(
        self, species_ids: np.ndarray, target_len: Optional[int]
    ) -> np.ndarray:
        """
        Align a 1-D ``species_ids`` array to ``target_len`` by repeating per-sequence
        IDs across time steps (or striding per-frame IDs down to sequence level).
        """
        sids = np.asarray(species_ids).reshape(-1)
        if target_len is None or target_len <= 0 or len(sids) == 0 or len(sids) == target_len:
            return sids
        if target_len > len(sids) and target_len % len(sids) == 0:
            return np.repeat(sids, target_len // len(sids))
        if len(sids) > target_len and len(sids) % target_len == 0:
            return sids[:: len(sids) // target_len]
        self.log_warn(
            f"species_ids length ({len(sids)}) is not an integer multiple/divisor "
            f"of target length ({target_len}); truncating/padding to match.",
            once=True,
        )
        if len(sids) > target_len:
            return sids[:target_len]
        return np.pad(sids, (0, target_len - len(sids)), mode="edge")

    def _extract_species_ids(
        self,
        data: Any = None,
        labels: Any = None,
        meta: Any = None,
        species_key: str = "species_id",
        target_len: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """
        Resolve 1-D integer ``species_id`` array from ``self.vals``, ``labels``,
        ``meta``, or ``data``.
        """
        raw_sids = None
        if hasattr(self, "vals") and isinstance(self.vals, dict) and species_key in self.vals:
            raw_sids = self.vals[species_key]
        elif isinstance(labels, dict) and species_key in labels:
            raw_sids = self._convert_to_numpy(labels[species_key])
        elif (
            isinstance(labels, np.ndarray)
            and labels.ndim == 2
            and self.datamodule is not None
            and hasattr(self.datamodule, "get_label_names")
        ):
            lnames = self.datamodule.get_label_names()
            if species_key in lnames:
                col_idx = lnames.index(species_key)
                if col_idx < labels.shape[1]:
                    raw_sids = labels[:, col_idx]
        if raw_sids is None and isinstance(meta, dict) and species_key in meta:
            raw_sids = self._convert_to_numpy(meta[species_key])
        if raw_sids is None:
            if isinstance(data, dict) and species_key in data:
                raw_sids = self._convert_to_numpy(data[species_key])
            elif hasattr(data, species_key):
                raw_sids = self._convert_to_numpy(getattr(data, species_key))

        if raw_sids is None:
            return None

        sids = np.asarray(raw_sids).reshape(-1)
        finite_mask = np.isfinite(sids)
        if not np.all(finite_mask):
            sids = np.where(finite_mask, sids, -1)
        sids = sids.astype(int)
        return self._align_species_length(sids, target_len)

    def _decode_predictions(
        self,
        pred: Any,
        species_ids: Optional[np.ndarray] = None,
        embedding_model: Optional[Any] = None,
        batch_size: Optional[int] = None,
    ) -> Union[np.ndarray, Dict[str, np.ndarray], None]:
        """
        Decode accumulated latent vectors using an embedding model in mini-batches.

        Parameters
        ----------
        pred : numpy.ndarray or torch.Tensor or None
            Accumulated latent array of shape ``(n_samples, ..., latent_dim)``.
        species_ids : numpy.ndarray, optional
            Optional per-sample or per-sequence species IDs forwarded to multi-species
            decoders that accept ``species_id``.
        embedding_model : torch.nn.Module, optional
            Decoder module to use. Defaults to ``self.embedding_model``.
        batch_size : int, optional
            Maximum number of frames decoded per forward call. Defaults to
            ``self.decode_batch_size``.

        Returns
        -------
        numpy.ndarray or dict of str to numpy.ndarray or None
            Decoded outputs converted to NumPy arrays (either a 2-D array or a
            dictionary of arrays such as ``{'bond_dist': ..., 'angle': ...,
            'dihedral_cos': ..., 'dihedral_sin': ...}``).
        """
        model = self.embedding_model if embedding_model is None else embedding_model
        if pred is None or model is None:
            return pred

        if isinstance(pred, np.ndarray) and pred.dtype == object:
            return pred

        import inspect

        model_dtype = get_model_dtype(model)
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        pred_tensor = torch.as_tensor(pred, dtype=model_dtype, device=device)
        preserve_seq_shape: Optional[Tuple[int, int]] = None
        if pred_tensor.ndim == 0:
            pred_tensor = pred_tensor.reshape(1, 1)
        elif pred_tensor.ndim == 1:
            if pred_tensor.numel() == 0:
                return None
            pred_tensor = pred_tensor.unsqueeze(0)
        elif pred_tensor.ndim > 2:
            if pred_tensor.ndim == 3 and getattr(self, "_PRESERVE_SEQUENCE_DIM", False):
                preserve_seq_shape = (
                    int(pred_tensor.shape[0]),
                    int(pred_tensor.shape[1]),
                )
            pred_tensor = pred_tensor.reshape(-1, pred_tensor.shape[-1])

        if pred_tensor.shape[0] == 0:
            return None

        sid_tensor = None
        if species_ids is not None and len(species_ids) > 0:
            aligned_sids = self._align_species_length(species_ids, pred_tensor.shape[0])
            if len(aligned_sids) == pred_tensor.shape[0]:
                sid_tensor = torch.as_tensor(aligned_sids, dtype=torch.long, device=device)

        accepts_species = False
        has_get_decoded = hasattr(model, "get_decoded")
        if has_get_decoded:
            sig = inspect.signature(model.get_decoded)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            accepts_species = sid_tensor is not None and (
                "species_id" in sig.parameters or has_var_kw
            )

        n_frames = int(pred_tensor.shape[0])
        chunk_size = max(1, int(batch_size or self.decode_batch_size or n_frames or 1))
        decoded_chunks: List[Any] = []
        with torch.no_grad():
            for start in range(0, n_frames, chunk_size):
                end = min(start + chunk_size, n_frames)
                z_chunk = pred_tensor[start:end]
                if has_get_decoded:
                    if accepts_species:
                        chunk_out = model.get_decoded(
                            z_chunk, species_id=sid_tensor[start:end]
                        )
                    else:
                        chunk_out = model.get_decoded(z_chunk)
                else:
                    chunk_out = model(z_chunk)
                decoded_chunks.append(chunk_out)

        if not decoded_chunks:
            return None

        def _restore_seq_shape(arr: np.ndarray) -> np.ndarray:
            if preserve_seq_shape is None:
                return arr
            n_seq, n_steps = preserve_seq_shape
            if arr.shape[0] == n_seq * n_steps:
                return arr.reshape((n_seq, n_steps) + arr.shape[1:])
            return arr

        if isinstance(decoded_chunks[0], dict):
            return {
                k: _restore_seq_shape(
                    np.concatenate(
                        [self._convert_data(c[k]) for c in decoded_chunks], axis=0
                    )
                )
                for k in decoded_chunks[0].keys()
            }
        return _restore_seq_shape(
            np.concatenate([self._convert_data(c) for c in decoded_chunks], axis=0)
        )

    def _extract_decoded_values(
        self,
        sources: Dict[str, Any],
        species_ids: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Decode and select variables defined in ``self._resolved_decoded_blocks``."""
        extracted: Dict[str, np.ndarray] = {}
        for idx, block in enumerate(getattr(self, "_resolved_decoded_blocks", [])):
            src_name = block["source_dict"]
            src_key = block["source_key"]
            src_obj = sources.get(src_name)
            if src_obj is None:
                self.raise_error(
                    f"decoded_values[{idx}] requested source_dict='{src_name}', "
                    "but it was not collected (None)."
                )
            if isinstance(src_obj, dict):
                if src_key is None:
                    self.raise_error(
                        f"decoded_values[{idx}] has source_dict='{src_name}' which is a dict "
                        f"(available keys: {list(src_obj.keys())}); please specify 'source_key'."
                    )
                if src_key not in src_obj:
                    self.raise_error(
                        f"decoded_values[{idx}] source_key='{src_key}' not found in "
                        f"'{src_name}'. Available keys: {list(src_obj.keys())}."
                    )
                latent_arr = src_obj[src_key]
                dataname = f"decoded_values[{idx}]({src_name}.{src_key})"
            else:
                if src_key is not None:
                    self.raise_error(
                        f"decoded_values[{idx}] specified source_key='{src_key}', but "
                        f"source_dict='{src_name}' is not a dict ({type(src_obj).__name__}); "
                        "omit 'source_key' or set it to null."
                    )
                latent_arr = src_obj
                dataname = f"decoded_values[{idx}]({src_name})"

            decoded = self._decode_predictions(
                latent_arr,
                species_ids=species_ids,
                embedding_model=block["embedding_model"],
                batch_size=block["decode_batch_size"],
            )
            parsed = self._parse_selection(block["selection"], decoded, dataname)
            dup = set(extracted.keys()) & set(parsed.keys())
            if dup:
                self.raise_error(
                    f"Duplicate variable name(s) {sorted(dup)} produced by {dataname}. "
                    "Ensure each decoded_values block uses unique output names in 'selection'."
                )
            extracted.update(parsed)
        return extracted

    def _prepare_labels_for_selection(
        self, labels: Union[Dict[str, np.ndarray], np.ndarray, None]
    ) -> Union[Dict[str, np.ndarray], np.ndarray, None]:
        """
        Format accumulated labels to match the index type in ``self.labels_selection``.

        When ``labels`` is collected as a dictionary mapping column names to 1-D
        arrays (the default in :meth:`CEModelBase._plot_test_batch`) but
        ``self.labels_selection`` specifies integer column indices, stacks the
        label columns into a 2-D NumPy array so integer indexing succeeds.

        Parameters
        ----------
        labels : dict of str to numpy.ndarray or numpy.ndarray or None
            Accumulated ground-truth labels.

        Returns
        -------
        dict of str to numpy.ndarray or numpy.ndarray or None
            Labels formatted for :meth:`BasePlotter._parse_selection`.
        """
        if (
            isinstance(labels, dict)
            and isinstance(self.labels_selection, dict)
            and len(self.labels_selection) > 0
        ):
            first_sel_val = next(iter(self.labels_selection.values()))
            if isinstance(first_sel_val, int):
                if len(labels) == 0:
                    return np.empty((0, 0))
                blocks = []
                n_rows = None
                for v in labels.values():
                    arr = self._convert_to_numpy(v)
                    if arr.ndim == 1:
                        arr = arr[:, np.newaxis]
                    elif arr.ndim > 2:
                        arr = arr.reshape(arr.shape[0], -1)
                    if n_rows is None:
                        n_rows = arr.shape[0]
                    blocks.append(arr)
                return np.concatenate(blocks, axis=1)
        return labels

    def _resolve_species_name_map(
        self, unique_species: np.ndarray, plot_cfg: Optional[Dict[str, Any]] = None
    ) -> Dict[int, str]:
        """
        Build a mapping from integer ``species_id`` to human-readable species name.
        """
        species_names: Dict[int, str] = {}
        if plot_cfg and isinstance(plot_cfg.get("species_names"), dict):
            for k, v in plot_cfg["species_names"].items():
                species_names[int(k)] = str(v)
        elif plot_cfg and isinstance(plot_cfg.get("species_names"), (list, tuple)):
            for i, v in enumerate(plot_cfg["species_names"]):
                species_names[i] = str(v)
        elif self.datamodule is not None and hasattr(self.datamodule, "get_species_names"):
            names_list = self.datamodule.get_species_names()
            if hasattr(self.datamodule, "get_species_ids"):
                ids_list = self.datamodule.get_species_ids()
                species_names = {int(sid): str(name) for sid, name in zip(ids_list, names_list)}
            else:
                species_names = {i: str(name) for i, name in enumerate(names_list)}

        for s in unique_species:
            s_int = int(s)
            if s_int not in species_names:
                species_names[s_int] = f"species_{s_int}"
        return species_names

    def _plot_species_distributions(
        self,
        data: Any = None,
        labels: Any = None,
        meta: Any = None,
    ) -> None:
        """
        Generate species distribution bar plots and stratified variable plots
        (``boxplot``, ``violin``, ``hist``) configured via ``plots_species_cb``.
        """
        if not self.plots_species_cb:
            return

        import matplotlib.pyplot as plt

        for plot_cfg in self.plots_species_cb:
            name = plot_cfg.get("name", "species_plot")
            plot_type = plot_cfg.get("type", "count").lower()
            species_key = plot_cfg.get("species_key", "species_id")
            var_name = (
                plot_cfg.get("variable")
                or plot_cfg.get("label")
                or plot_cfg.get("y")
            )

            species_ids = self._extract_species_ids(
                data=data, labels=labels, meta=meta, species_key=species_key
            )
            if species_ids is None or len(species_ids) == 0:
                self.log_warn(
                    f"plots_species_cb '{name}' requested, but no '{species_key}' found."
                )
                continue

            unique_species = np.unique(species_ids)
            species_names = self._resolve_species_name_map(unique_species, plot_cfg)

            fig, ax = plt.subplots(figsize=(7, 5))

            if plot_type in ("count", "distribution", "bar"):
                total = max(1, len(species_ids))
                counts = [int(np.sum(species_ids == s)) for s in unique_species]
                x_labels = [species_names[int(s)] for s in unique_species]
                bars = ax.bar(
                    x_labels, counts, color="steelblue", edgecolor="black", alpha=0.8
                )
                ax.set_ylabel("Count")
                ax.set_title(plot_cfg.get("title", f"Species Distribution ({name})"))
                for bar, cnt in zip(bars, counts):
                    yval = bar.get_height()
                    pct = 100.0 * cnt / total
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        yval,
                        f"{cnt} ({pct:.1f}%)",
                        ha="center",
                        va="bottom",
                    )
                for s, cnt in zip(unique_species, counts):
                    s_label = species_names[int(s)]
                    self.set_metric(f"{name}_{s_label}_count", float(cnt))
                    self.set_metric(f"{name}_{s_label}_fraction", float(cnt) / total)

            elif plot_type in ("stratified", "boxplot", "violin", "hist", "histogram"):
                if not hasattr(self, "vals") or var_name is None or var_name not in self.vals:
                    self.log_warn(
                        f"Variable '{var_name}' not found in vals for stratified plot '{name}'."
                    )
                    plt.close(fig)
                    continue

                y_vals = np.asarray(self.vals[var_name]).reshape(-1)
                s_sub = self._align_species_length(species_ids, len(y_vals))
                min_len = min(len(y_vals), len(s_sub))
                y_sub = y_vals[:min_len]
                s_sub = s_sub[:min_len]

                data_by_species: List[np.ndarray] = []
                x_labels: List[str] = []
                for s in unique_species:
                    mask = s_sub == s
                    vals_s = y_sub[mask]
                    vals_s = vals_s[np.isfinite(vals_s)]
                    if len(vals_s) == 0:
                        continue
                    s_label = species_names[int(s)]
                    data_by_species.append(vals_s)
                    x_labels.append(s_label)
                    self.set_metric(
                        f"{name}_{s_label}_{var_name}_mean", float(np.mean(vals_s))
                    )
                    self.set_metric(
                        f"{name}_{s_label}_{var_name}_std", float(np.std(vals_s))
                    )

                if len(data_by_species) == 0:
                    self.log_warn(
                        f"No finite values found for variable '{var_name}' in plot '{name}'."
                    )
                    plt.close(fig)
                    continue

                if plot_type in ("stratified", "boxplot"):
                    ax.boxplot(data_by_species, tick_labels=x_labels)
                    ax.set_ylabel(var_name)
                elif plot_type == "violin":
                    ax.violinplot(
                        data_by_species,
                        showmeans=True,
                        showmedians=True,
                    )
                    ax.set_xticks(range(1, len(x_labels) + 1))
                    ax.set_xticklabels(x_labels)
                    ax.set_ylabel(var_name)
                elif plot_type in ("hist", "histogram"):
                    bins = int(plot_cfg.get("bins", 30))
                    density = bool(plot_cfg.get("density", True))
                    for vals_s, s_label in zip(data_by_species, x_labels):
                        ax.hist(
                            vals_s,
                            bins=bins,
                            alpha=0.5,
                            label=s_label,
                            density=density,
                            edgecolor="black",
                        )
                    ax.set_xlabel(var_name)
                    ax.set_ylabel("Density" if density else "Count")
                    ax.legend()

                ax.set_title(plot_cfg.get("title", f"{var_name} by Species ({name})"))
                ax.grid(True, linestyle="--", alpha=0.6)
            else:
                self.log_warn(f"Unsupported species plot type '{plot_type}' in '{name}'.")
                plt.close(fig)
                continue

            fig.tight_layout()
            self.log_image(fig, name)
            plt.close(fig)

    def plot(
        self,
        data: Any,
        latent: Any,
        pred: Any,
        labels: Any,
        meta: Any,
    ) -> None:
        """
        Decode accumulated predictions and execute :meth:`SimplePlotter.plot`
        and species distribution plots.

        Parameters
        ----------
        data : Any
            Accumulated inputs.
        latent : dict or numpy.ndarray
            Accumulated latent representations.
        pred : numpy.ndarray
            Accumulated latent predictions from the propagator.
        labels : dict or numpy.ndarray
            Accumulated ground-truth labels.
        meta : dict
            Accumulated metadata.
        """
        if self.decode_selection is not None and self.pred_selection is None:
            self.pred_selection = self.decode_selection

        raw_sids = self._extract_species_ids(data=data, labels=labels, meta=meta)
        self._last_decoded_pred = None
        self._last_decoded_pred_id = None
        self._last_decoded_pred_key = None
        if self.pred_selection is not None:
            decoded_pred = self._decode_predictions(pred, species_ids=raw_sids)
            self._last_decoded_pred = decoded_pred
            self._last_decoded_pred_id = id(pred)
            self._last_decoded_pred_key = self._pred_decode_cache_key(pred, raw_sids)
        else:
            decoded_pred = pred
        prepared_labels = self._prepare_labels_for_selection(labels)
        has_decoded_blocks = len(getattr(self, "_resolved_decoded_blocks", [])) > 0

        has_selections = has_decoded_blocks or any(
            sel is not None
            for sel in (
                self.data_selection,
                self.labels_selection,
                self.latents_selection,
                self.pred_selection,
                self.meta_selection,
            )
        )
        if has_selections:
            try:
                parsed_data = self._parse_selection(
                    self.data_selection, data, "data"
                )
                parsed_labels = self._parse_selection(
                    self.labels_selection, prepared_labels, "labels"
                )
                parsed_decoded = (
                    self._extract_decoded_values(
                        sources={
                            "pred": pred,
                            "meta": meta,
                            "latent": latent,
                            "labels": labels,
                            "data": data,
                        },
                        species_ids=raw_sids,
                    )
                    if has_decoded_blocks
                    else {}
                )
                parsed_latent = self._parse_selection(
                    self.latents_selection, latent, "latent"
                )
                parsed_pred = self._parse_selection(
                    self.pred_selection, decoded_pred, "pred"
                )
                parsed_meta = self._parse_selection(
                    self.meta_selection, meta, "meta"
                )
            except ValueError:
                raise
            except Exception as e:
                self.log_exception(f"Error occurred while parsing selections: {e}")
                self.vals = {}
            else:
                merged_vals: Dict[str, Any] = {}
                for group_name, group_dict in (
                    ("data_selection", parsed_data),
                    ("labels_selection", parsed_labels),
                    ("decoded_values", parsed_decoded),
                    ("latents_selection", parsed_latent),
                    ("pred_selection", parsed_pred),
                    ("meta_selection", parsed_meta),
                ):
                    dup = set(merged_vals.keys()) & set(group_dict.keys())
                    if dup:
                        self.raise_error(
                            f"Duplicate variable name(s) {sorted(dup)} across selections "
                            f"(conflict introduced by '{group_name}')."
                        )
                    merged_vals.update(group_dict)
                self.vals = merged_vals
                if raw_sids is not None and len(self.vals) > 0:
                    ref_vals = [
                        v for k, v in self.vals.items() if k != "species_id"
                    ]
                    target_len = len(ref_vals[0]) if ref_vals else len(raw_sids)
                    if "species_id" not in self.vals or len(self.vals["species_id"]) != target_len:
                        self.vals["species_id"] = self._align_species_length(
                            raw_sids, target_len
                        )
                if len(self.vals) > 0:
                    self.plot_vals()
        else:
            self.vals = {}
            if raw_sids is not None:
                self.vals["species_id"] = raw_sids

        self._plot_species_distributions(data=data, labels=labels, meta=meta)
