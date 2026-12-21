"""
Utilities for computing per-dimension variance statistics from timeseries DataModules.

These statistics parameterize anisotropic thermostat / noise sampling strategies
such as ``variance_by_dimension_mean`` and ``variance_by_dimension_sample`` in
:class:`~surrogate_dynamics.likelihoods.modified_quantile.ModifiedQuantileRegression`
and
:class:`~surrogate_dynamics.likelihoods.modified_gaussian.ModifiedGaussianLikelihood`.
"""

import os
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch


def _extract_target_array_from_dataset(dataset: Any) -> np.ndarray:
    """
    Extract a 3-D ``(N, T, D)`` or 2-D ``(N, D)`` NumPy array of target trajectories
    from a timeseries dataset.

    Parameters
    ----------
    dataset : BaseDataset
        Dataset object exposing ``get_data()`` or ``__getitem__``.

    Returns
    -------
    np.ndarray
        Float64 array of target values with shape ``(N, T, D)`` (preferred) or
        ``(N, D)``.

    Raises
    ------
    ValueError
        If target trajectories cannot be extracted or the dataset is empty.
    """
    if hasattr(dataset, "get_data"):
        raw = dataset.get_data()
        if isinstance(raw, tuple) and len(raw) >= 1:
            raw = raw[0]
        if isinstance(raw, torch.Tensor):
            raw = raw.detach().cpu().numpy()
        if isinstance(raw, np.ndarray) and raw.size > 0 and raw.dtype != object:
            return np.asarray(raw, dtype=np.float64)

    # Fallback: iterate dataset samples (e.g., Darts dict samples)
    n_samples = len(dataset)
    if n_samples == 0:
        raise ValueError("Cannot compute per-dimension variance from an empty dataset.")

    seqs = []
    for i in range(n_samples):
        item = dataset[i]
        if isinstance(item, (tuple, list)) and len(item) >= 1:
            item = item[0]
        if isinstance(item, dict) and "past_target" in item:
            past = item["past_target"]
            fut = item.get("future_target")
            if isinstance(past, torch.Tensor):
                past = past.detach().cpu().numpy()
            if fut is not None:
                if isinstance(fut, torch.Tensor):
                    fut = fut.detach().cpu().numpy()
                seq = np.concatenate([past, fut], axis=0)
            else:
                seq = np.asarray(past)
            seqs.append(seq)
        elif isinstance(item, (torch.Tensor, np.ndarray)):
            arr = item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else item
            seqs.append(np.asarray(arr))
        else:
            raise ValueError(
                f"Unsupported dataset sample format for variance computation: {type(item)}"
            )

    return np.asarray(seqs, dtype=np.float64)


def extract_trajectories_from_datamodule(
    datamodule: Any,
    split: str = "auto",
    split_priority: Sequence[str] = ("predict", "train", "val", "test"),
) -> np.ndarray:
    """
    Extract target trajectory arrays from a DataModule split.

    Parameters
    ----------
    datamodule : BaseDataModule
        DataModule containing one or more prepared splits.
    split : str, default "auto"
        Split name (``"train"``, ``"val"``, ``"test"``, ``"predict"``) or
        ``"auto"`` to pick the first non-empty split in ``split_priority``.
    split_priority : sequence of str, default ("predict", "train", "val", "test")
        Lookup order when ``split == "auto"``.

    Returns
    -------
    np.ndarray
        Float64 array of target trajectories of shape ``(N, T, D)`` or ``(N, D)``.

    Raises
    ------
    ValueError
        If the requested split does not exist or no non-empty split is available.
    """
    attr_map = {
        "train": ("train_data", "fit"),
        "val": ("val_data", "fit"),
        "validation": ("val_data", "fit"),
        "test": ("test_data", "test"),
        "predict": ("predict_data", "predict"),
    }

    if split != "auto":
        key = str(split).strip().lower()
        if key not in attr_map:
            raise ValueError(
                f"Unknown split '{split}'. Expected one of 'auto', 'train', 'val', 'test', 'predict'."
            )
        candidates = [key]
    else:
        candidates = list(split_priority)

    for cand in candidates:
        attr_name, stage = attr_map[cand]
        ds = getattr(datamodule, attr_name, None)
        if ds is None and hasattr(datamodule, "setup"):
            try:
                datamodule.setup(stage=stage)
                ds = getattr(datamodule, attr_name, None)
            except Exception:
                ds = None
        if ds is not None:
            try:
                if len(ds) > 0:
                    return _extract_target_array_from_dataset(ds)
            except TypeError:
                return _extract_target_array_from_dataset(ds)

    raise ValueError(
        f"No non-empty dataset found in DataModule for split='{split}' "
        f"(checked: {candidates})."
    )


def compute_per_dimension_variance(
    datamodule: Any,
    *,
    mode: str = "diff",
    split: str = "auto",
    split_priority: Sequence[str] = ("predict", "train", "val", "test"),
    norm_range: Optional[np.ndarray] = None,
    min_variance: float = 1e-8,
    save_path: Optional[str] = None,
    save_var_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-dimension target variance statistics from a timeseries DataModule
    for use with ``variance_by_dimension_mean`` or ``variance_by_dimension_sample``.

    Parameters
    ----------
    datamodule : BaseDataModule
        DataModule containing reference trajectory windows.
    mode : {"diff", "marginal", "window_mean"}, default "diff"
        Statistic to compute along each feature dimension ``d``:
        - ``"diff"``: 1-step innovation variance ``Var(z_{t+1, d} - z_{t, d})``
          computed strictly inside each contiguous window (avoids cross-window
          boundary artifacts). Recommended for additive thermostat noise during
          autoregressive rollouts.
        - ``"marginal"``: Overall marginal variance ``Var(z_{t, d})`` across all
          frames.
        - ``"window_mean"``: Mean of per-window variances across windows.
    split : str, default "auto"
        DataModule split to read (``"auto"``, ``"train"``, ``"val"``, ``"test"``,
        or ``"predict"``).
    split_priority : sequence of str, default ("predict", "train", "val", "test")
        Priority order when ``split == "auto"``.
    norm_range : array-like, optional
        Optional feature scale vector (e.g. ``model.Range`` when ``normIn=True``).
        When provided, variances are converted to normalized units by dividing
        ``mu_var`` by ``norm_range ** 2`` and ``var_of_var`` by ``norm_range ** 4``.
    min_variance : float, default 1e-8
        Lower bound applied to ``mu_var`` for numerical stability.
    save_path : str, optional
        Optional ``.npy`` file path to save the computed per-dimension mean
        variance vector ``mu_var`` of shape ``(D,)``.
    save_var_path : str, optional
        Optional ``.npy`` file path to save the per-dimension variance-of-variance
        vector ``var_of_var`` of shape ``(D,)`` (used by
        ``variance_by_dimension_sample``).

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        - ``mu_var``: 1-D float64 array of shape ``(D,)`` containing the
          per-dimension variance.
        - ``var_of_var``: 1-D float64 array of shape ``(D,)`` containing the
          across-window variance of per-window variances (zeros if only a single
          sequence is available).

    Raises
    ------
    ValueError
        If ``mode`` is unrecognized, the trajectory array has invalid shape, or
        ``norm_range`` shape does not match ``D``.
    """
    valid_modes = ("diff", "marginal", "window_mean")
    mode_key = str(mode).strip().lower()
    if mode_key not in valid_modes:
        raise ValueError(
            f"Unknown variance computation mode '{mode}'. Expected one of {valid_modes}."
        )

    arr = extract_trajectories_from_datamodule(
        datamodule, split=split, split_priority=split_priority
    )
    if arr.ndim == 2:
        # Single trajectory (T, D) -> treat as 1 window (1, T, D)
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(
            f"Expected trajectory array with 2 or 3 dimensions, got shape {arr.shape}."
        )

    n_windows, seq_len, n_dims = arr.shape
    if mode_key == "diff":
        if seq_len < 2:
            raise ValueError(
                f"mode='diff' requires sequences of length >= 2, got seq_len={seq_len}."
            )
        diffs = np.diff(arr, axis=1)  # (N, T-1, D)
        mu_var = np.var(diffs.reshape(-1, n_dims), axis=0)
        if n_windows > 1:
            per_win_var = np.var(diffs, axis=1)  # (N, D)
            var_of_var = np.var(per_win_var, axis=0)
        else:
            var_of_var = np.zeros(n_dims, dtype=np.float64)
    elif mode_key == "marginal":
        mu_var = np.var(arr.reshape(-1, n_dims), axis=0)
        if n_windows > 1:
            per_win_var = np.var(arr, axis=1)
            var_of_var = np.var(per_win_var, axis=0)
        else:
            var_of_var = np.zeros(n_dims, dtype=np.float64)
    else:  # "window_mean"
        per_win_var = np.var(arr, axis=1)  # (N, D)
        mu_var = np.mean(per_win_var, axis=0)
        var_of_var = (
            np.var(per_win_var, axis=0)
            if n_windows > 1
            else np.zeros(n_dims, dtype=np.float64)
        )

    mu_var = np.asarray(mu_var, dtype=np.float64)
    var_of_var = np.asarray(var_of_var, dtype=np.float64)

    if norm_range is not None:
        r = np.asarray(norm_range, dtype=np.float64).reshape(-1)
        if r.shape[0] != n_dims:
            raise ValueError(
                f"norm_range length ({r.shape[0]}) does not match target_dim ({n_dims})."
            )
        safe_r = np.where(np.abs(r) > 0.0, r, 1.0)
        mu_var = mu_var / (safe_r ** 2)
        var_of_var = var_of_var / (safe_r ** 4)

    mu_var = np.clip(mu_var, a_min=float(min_variance), a_max=None)
    var_of_var = np.clip(var_of_var, a_min=0.0, a_max=None)

    if save_path is not None:
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.save(save_path, mu_var)

    if save_var_path is not None:
        parent = os.path.dirname(os.path.abspath(save_var_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.save(save_var_path, var_of_var)

    return mu_var, var_of_var
