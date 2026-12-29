import os
from pathlib import Path
from typing import Any, Optional, Tuple, Union, cast

import numpy as np
import torch
import torch.nn as nn
import yaml
from collective_encoder.common.module import CEModule
from collective_encoder.common.registry import get_module


def load_model_from_dir(module: CEModule, load_path: str) -> nn.Module:
    """
    Load a :class:`~collective_encoder.models.base.CEModelBase` from a run directory.

    Follows the checkpoint resolution (``best.ckpt``, ``saved.ckpt``, ``last.ckpt``,
    or first available ``.ckpt``) and ``run_config.yaml`` loading logic from
    ``collective_encoder.ce_run_base.load_model``.

    Parameters
    ----------
    module : CEModule
        Caller :class:`~collective_encoder.common.module.CEModule` instance used
        for logging, error reporting, and forwarding runtime arguments.
    load_path : str
        Path to the ``collective-encoder`` run directory containing ``checkpoints/``
        and ``run_config.yaml``.

    Returns
    -------
    torch.nn.Module
        Loaded model instance restored from the resolved checkpoint on CPU.

    Raises
    ------
    FileNotFoundError
        If the ``checkpoints`` directory or any ``.ckpt`` file is missing.
    ValueError
        If ``network_type`` / ``model_type`` cannot be determined.
    """
    ckpt_path = os.path.join(load_path, "checkpoints")
    if not os.path.isdir(ckpt_path):
        module.raise_error(
            f"Checkpoint directory not found: {ckpt_path}", FileNotFoundError
        )
    potential_ckpts = [
        a for a in os.listdir(ckpt_path) if a.endswith(".ckpt")
    ]
    if len(potential_ckpts) == 0:
        module.raise_error(
            f"No checkpoint found in {ckpt_path}", FileNotFoundError
        )
    for name in ["best", "saved", "last"]:
        if name + ".ckpt" in potential_ckpts:
            nn_ckpt = os.path.join(ckpt_path, name + ".ckpt")
            break
    else:
        module.log_warn(
            "No 'best', 'saved', or 'last' checkpoint found. "
            "Using the first available checkpoint."
        )
        nn_ckpt = os.path.join(ckpt_path, potential_ckpts[0])
    module.log_info("Loading network from: " + nn_ckpt)

    run_config_file = os.path.join(load_path, "run_config.yaml")
    if os.path.isfile(run_config_file):
        with open(run_config_file, "r") as f:
            loaded_config = yaml.safe_load(f) or {}
        nn_type = loaded_config.get(
            "network_type", loaded_config.get("model_type", None)
        )
        if nn_type is None:
            module.raise_error(
                "Missing 'network_type' or 'model_type' in loaded configuration."
            )
    else:
        nn_type = getattr(module, "network_type", None) or getattr(
            module, "model_type", None
        )
        if nn_type is None:
            module.raise_error(
                "'run_config.yaml' not found in the loaded model directory, "
                "'model_type' must be specified in the current configuration "
                "to load the model."
            )

    nn_args_saved = torch.load(
        nn_ckpt,
        weights_only=False,
        map_location=torch.device("cpu"),
    )["hyper_parameters"]["args"]
    nn_cls = get_module("models", nn_type)
    run_args = dict(module.get_run_args())
    run_args.pop("map_location", None)
    model = nn_cls.load_from_checkpoint(
        nn_ckpt,
        args=nn_args_saved,
        map_location=torch.device("cpu"),
        **run_args,
    )
    return cast(nn.Module, model)


def _is_graph_feature_dataset(feature_dataset: Any) -> bool:
    """
    Determine whether ``feature_dataset`` refers to a graph-producing dataset
    (``BONDGRAPH`` or ``BONDGRAPH_LATENT``), accepting strings of any case or
    dataset classes.

    Parameters
    ----------
    feature_dataset : str, type, or Any
        Feature dataset identifier string or class.

    Returns
    -------
    bool
        ``True`` if ``feature_dataset`` represents ``BONDGRAPH`` or
        ``BONDGRAPH_LATENT``.
    """
    graph_ids = {"BONDGRAPH", "BONDGRAPH_LATENT"}
    if isinstance(feature_dataset, str):
        return feature_dataset.strip().upper() in graph_ids
    if isinstance(feature_dataset, type):
        ident = getattr(feature_dataset, "_IDENTIFIER", None)
        if isinstance(ident, str) and ident.strip().upper() in graph_ids:
            return True
        return feature_dataset.__name__.upper() in {
            "BONDGRAPH",
            "BONDGRAPHDATASET",
            "BONDGRAPH_LATENT",
            "BONDGRAPHLATENTDATASET",
        }
    return False


def load_embedding_layer(
    module: CEModule,
    embedding_layer: Optional[Union[nn.Module, str, Path]],
    feature_dataset: Optional[Any] = None,
) -> Tuple[nn.Module, bool]:
    """
    Resolve an embedding model specification into an evaluated :class:`torch.nn.Module`.

    Supports ``None`` (defaults to ``nn.Flatten(start_dim=1)`` unless ``feature_dataset``
    is a graph dataset), an existing :class:`torch.nn.Module`, a ``collective-encoder``
    run directory, or a path to a saved TorchScript / PyTorch module file.

    Parameters
    ----------
    module : CEModule
        Caller :class:`~collective_encoder.common.module.CEModule` instance used
        for logging and error reporting.
    embedding_layer : torch.nn.Module or str or pathlib.Path or None
        Embedding model instance, run directory path, or file path.
    feature_dataset : str or type or None, optional
        Optional feature dataset identifier used to validate whether ``None`` is
        permitted (graph datasets require an explicit embedding model).

    Returns
    -------
    tuple of (torch.nn.Module, bool)
        - ``model``: Resolved ``nn.Module`` in evaluation mode with frozen parameters.
        - ``use_get_latent``: ``True`` if loaded from a ``collective-encoder`` run
          directory (indicating ``get_latent`` / ``get_decoded`` methods are available).

    Raises
    ------
    FileNotFoundError
        If a provided path string does not exist.
    ValueError
        If ``embedding_layer`` has an unsupported type or is missing for graph datasets.
    """
    use_get_latent = False
    if embedding_layer is None:
        if _is_graph_feature_dataset(feature_dataset):
            module.raise_error(
                "Embedding layer must be provided for BONDGRAPH or BONDGRAPH_LATENT "
                "feature datasets, as they produce graph objects instead of tensors."
            )
        model: nn.Module = nn.Flatten(start_dim=1)
    elif isinstance(embedding_layer, nn.Module):
        model = embedding_layer
        use_get_latent = hasattr(model, "get_latent")
    elif isinstance(embedding_layer, (str, Path, os.PathLike)):
        path_str = str(embedding_layer)
        if not os.path.exists(path_str):
            module.raise_error(
                f"Embedding layer path not found: {path_str}", FileNotFoundError
            )
        if os.path.isdir(path_str):
            model = load_model_from_dir(module, path_str)
            use_get_latent = True
        else:
            try:
                jit_load: Any = getattr(torch.jit, "load", None)
                if jit_load is None:
                    raise AttributeError("torch.jit.load is unavailable")
                model = jit_load(path_str, map_location="cpu")
            except Exception:
                loaded = torch.load(
                    path_str, map_location="cpu", weights_only=False
                )
                if not isinstance(loaded, nn.Module):
                    module.raise_error(
                        f"Loaded object from {path_str!r} is of type {type(loaded).__name__}, "
                        "expected a torch.nn.Module or TorchScript module."
                    )
                model = loaded
                use_get_latent = hasattr(model, "get_latent")
    else:
        module.raise_error(
            f"Unsupported embedding_layer type {type(embedding_layer).__name__}. "
            "Expected None, torch.nn.Module, or path to a saved module or model directory."
        )

    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, use_get_latent


def get_model_dtype(
    model: nn.Module, default_dtype: torch.dtype = torch.float64
) -> torch.dtype:
    """
    Infer the floating-point dtype expected by ``model`` from its parameters or buffers.

    Parameters
    ----------
    model : torch.nn.Module
        PyTorch module whose floating-point dtype should be inspected.
    default_dtype : torch.dtype, optional
        Fallback dtype returned if ``model`` has no floating-point parameters or buffers.
        Defaults to ``torch.float64``.

    Returns
    -------
    torch.dtype
        Detected floating-point dtype of ``model``.
    """
    for param in model.parameters():
        if param.is_floating_point():
            return param.dtype
    for buf in model.buffers():
        if buf.is_floating_point():
            return buf.dtype
    return default_dtype


def periodic_distance(
    x1: Union[np.ndarray, float],
    x2: Union[np.ndarray, float],
    period: float = 2.0 * np.pi,
) -> np.ndarray:
    """
    Compute the signed minimum-image periodic displacement between ``x1`` and ``x2``.

    Parameters
    ----------
    x1 : numpy.ndarray or float
        First coordinate(s).
    x2 : numpy.ndarray or float
        Second coordinate(s).
    period : float, default ``2 * pi``
        Period of the domain.

    Returns
    -------
    numpy.ndarray
        Signed minimum-image displacement in ``[-period / 2, period / 2)``.
    """
    return np.asarray(
        (np.asarray(x1) - np.asarray(x2) + period / 2.0) % period - period / 2.0
    )


def periodic_norm_distance(
    x1: Union[np.ndarray, float],
    x2: Union[np.ndarray, float],
    period: float = 2.0 * np.pi,
) -> float:
    """
    Compute the Euclidean norm of the periodic minimum-image displacement.

    Parameters
    ----------
    x1 : numpy.ndarray or float
        First coordinate vector.
    x2 : numpy.ndarray or float
        Second coordinate vector.
    period : float, default ``2 * pi``
        Period of each coordinate axis.

    Returns
    -------
    float
        Euclidean distance under periodic boundary conditions.
    """
    return float(np.linalg.norm(periodic_distance(x1, x2, period)))


def periodic_average(
    x: Union[np.ndarray, list], period: float = 2.0 * np.pi
) -> np.ndarray:
    """
    Compute the circular (periodic) mean of a set of points along axis 0.

    Maps coordinates into radians via ``2 * pi / period``, computes the circular
    mean per feature dimension using ``arctan2(mean(sin), mean(cos))``, and
    scales back to ``[-period / 2, period / 2]``.

    Parameters
    ----------
    x : array-like
        Array of points of shape ``(N, D)`` (or 1-D ``(N,)``).
    period : float, default ``2 * pi``
        Period of the coordinate domain (must be strictly positive).

    Returns
    -------
    numpy.ndarray
        Circular mean with shape ``(D,)`` (or scalar array for 1-D input).

    Raises
    ------
    ValueError
        If ``period <= 0`` or ``x`` is empty.
    """
    if period <= 0:
        raise ValueError(f"'period' must be positive, got {period}")
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute periodic_average of an empty array.")
    scale = (2.0 * np.pi) / float(period)
    theta = arr * scale
    mean_angle = np.arctan2(np.mean(np.sin(theta), axis=0), np.mean(np.cos(theta), axis=0))
    return mean_angle / scale


def calculate_transfer_matrix(
    trajectory: np.ndarray, lag: int = 1
) -> np.ndarray:
    """
    Estimate the linear transfer (Koopman) matrix $K(\\tau)$ solving
    $\\min_K \\|X_t K - X_{t+\\tau}\\|_F^2$ directly via SVD least squares
    from one 2-D trajectory ``(T, D)`` or a batch of independent 3-D trajectories
    ``(N, T, D)`` without stitching across trajectory boundaries or squaring
    the condition number via normal equations.

    Parameters
    ----------
    trajectory : numpy.ndarray
        2-D array of shape ``(T, D)`` or 3-D array of shape ``(N, T, D)``.
    lag : int, default 1
        Positive lag time $\\tau$ in frames.

    Returns
    -------
    numpy.ndarray
        Estimated ``(D, D)`` transfer matrix.

    Raises
    ------
    ValueError
        If ``lag <= 0``, ``trajectory`` has unsupported rank, or no valid
        lagged pairs remain.
    """
    lag = int(lag)
    if lag <= 0:
        raise ValueError(f"'lag' must be a positive integer, got {lag}")
    arr = np.asarray(trajectory, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] <= lag:
            raise ValueError(
                f"Trajectory length ({arr.shape[0]}) must exceed lag ({lag})."
            )
        X_t = arr[:-lag]
        X_t1 = arr[lag:]
    elif arr.ndim == 3:
        if arr.shape[1] <= lag:
            raise ValueError(
                f"Sequence length ({arr.shape[1]}) must exceed lag ({lag})."
            )
        X_t = arr[:, :-lag, :].reshape(-1, arr.shape[-1])
        X_t1 = arr[:, lag:, :].reshape(-1, arr.shape[-1])
    else:
        raise ValueError(
            f"Expected 2-D (T, D) or 3-D (N, T, D) trajectory, got shape {arr.shape}."
        )

    valid = np.all(np.isfinite(X_t), axis=1) & np.all(np.isfinite(X_t1), axis=1)
    X_t = X_t[valid]
    X_t1 = X_t1[valid]
    if X_t.shape[0] == 0:
        raise ValueError("No finite lagged snapshot pairs available to estimate transfer matrix.")

    K, _, _, _ = np.linalg.lstsq(X_t, X_t1, rcond=None)
    return np.asarray(K, dtype=np.float64)
