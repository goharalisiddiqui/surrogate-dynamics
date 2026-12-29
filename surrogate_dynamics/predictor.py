import contextlib
import copy
import os
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import collective_encoder.ce_run_base as crb
import numpy as np
import torch
import yaml
from collective_encoder.common.registry import get_module
from collective_encoder.models.neural_nets.base import CENetBase
from gslibs.utils.common import recursive_update

from surrogate_dynamics import CONFIG_PATH as SD_CONFIG_PATH
from surrogate_dynamics.likelihoods.resolver import likelihood_resolver
from surrogate_dynamics.likelihoods.variance_stats import (
    compute_per_dimension_variance,
)

_SETTINGS = {
    "module": "predictor",
    "required_keys": [
        "outpath",
        "outfolder",
        "nexp",
        "overwrite",
        "load_datamodule",
    ],
}


def validate_plotters_for_prediction(test_plotters: Union[dict, list, None]) -> None:
    """
    Validate that configured test plotters do not depend on ground-truth future labels.

    Parameters
    ----------
    test_plotters : dict or list or None
        Test plotter configurations.

    Raises
    ------
    ValueError
        If any plotter specifies ``labels_selection`` or references ground-truth label keys.
    """
    if not test_plotters:
        return

    plotter_items: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(test_plotters, dict):
        for name, args in test_plotters.items():
            plotter_items.append((name, args or {}))
    elif isinstance(test_plotters, list):
        for item in test_plotters:
            if isinstance(item, dict):
                plotter_items.append(
                    (
                        item.get("tester_type", "unknown"),
                        item.get("tester_args", {}) or {},
                    )
                )

    for name, args in plotter_items:
        if args.get("labels_selection"):
            raise ValueError(
                f"Test plotter '{name}' has 'labels_selection' configured, but "
                f"'predictor' generates a free-running rollout without ground-truth labels. "
                f"Ground-truth labels are unavailable during prediction. Please remove "
                f"'labels_selection' or use 'pred_selection' / 'latents_selection'."
            )

        decoded_values = args.get("decoded_values")
        decoded_entries: List[Dict[str, Any]] = []
        if isinstance(decoded_values, list):
            decoded_entries = [e for e in decoded_values if isinstance(e, dict)]
        elif isinstance(decoded_values, dict):
            decoded_entries = [decoded_values]
        for entry in decoded_entries:
            src_dict = str(
                entry.get("source_dict", entry.get("source", ""))
            ).strip().lower()
            if src_dict == "labels":
                raise ValueError(
                    f"Test plotter '{name}' has 'decoded_values' referencing "
                    f"source_dict='labels', but 'predictor' generates a free-running "
                    f"rollout without ground-truth labels. Ground-truth labels are "
                    f"unavailable during prediction. Please use source_dict='pred' "
                    f"or 'latent' instead."
                )

        def _is_label_ref(raw_val: Any) -> bool:
            val = str(raw_val or "").strip().lower()
            return (
                val.startswith("labels:")
                or val.startswith("labels_")
                or (val.startswith("labels") and len(val) == 6)
            )

        def _check_axis_dict(context_label: str, mapping: Dict[str, Any]) -> None:
            for ax in ("x", "y", "z"):
                if ax in mapping and _is_label_ref(mapping[ax]):
                    raise ValueError(
                        f"Test plotter '{name}' {context_label} references ground-truth "
                        f"'{mapping[ax]}', but 'predictor' generates a free-running rollout without "
                        f"ground-truth labels. Ground-truth labels are unavailable during prediction. "
                        f"Please remove references to labels or plot predictions instead."
                    )

        _check_axis_dict("config", args)
        for k, v in args.items():
            if isinstance(v, dict):
                _check_axis_dict(f"'{k}'", v)
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, dict):
                        _check_axis_dict(f"callback '{sub_k}'", sub_v)
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, dict):
                        item_label = item.get("name") or f"{k}[{idx}]"
                        _check_axis_dict(f"'{item_label}'", item)


def prepare_prediction_config(
    config_path: Optional[str] = None, debug: bool = False
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Load default predictor configuration, merge user YAML, and initialize run directory.

    Parameters
    ----------
    config_path : str, optional
        Path to the user prediction configuration file.
    debug : bool, default False
        Whether to enable debug mode.

    Returns
    -------
    tuple
        ``(config, metargs)`` processed configuration and metadata dictionary.
    """
    default_config_path = os.path.join(SD_CONFIG_PATH, "predictor", "defaults.yaml")
    config = crb._read_config(default_config_path)

    if config_path is None:
        args = crb.parse_args()
        config_path = args.config
        debug = args.debug or debug

    user_config = crb._read_config(config_path)
    recursive_update(config, user_config)

    debug_config_path = os.path.join(SD_CONFIG_PATH, "predictor", "debug.yaml")
    if debug or config.get("debug", False):
        config["debug"] = True
        if os.path.isfile(debug_config_path):
            recursive_update(config, crb._read_config(debug_config_path))

    # Validate test plotters before creating run dir or loading models
    validate_plotters_for_prediction(config.get("test_plotters"))

    config, metargs = crb.prepare_from_config(config, _SETTINGS, debug=debug)

    run_dir = metargs["run_dir"]
    run_config_target = os.path.join(run_dir, "run_config.yaml")
    with open(run_config_target, "w", encoding="utf-8") as f:
        try:
            yaml.safe_dump(config, f, sort_keys=False)
        except yaml.representer.RepresenterError:
            yaml.dump(config, f)

    return config, metargs


def _prepare_likelihood_args_for_prediction(
    likelihood_args: Optional[Dict[str, Any]],
    dm: Any,
    model: CENetBase,
    run_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve automatic per-dimension variance statistics in ``likelihood_args``
    before configuring the model's likelihood for prediction.

    When ``noise.type`` is ``"variance_by_dimension_mean"`` or
    ``"variance_by_dimension_sample"`` and ``mu_data_file`` (or ``var_data_file``)
    is omitted or set to ``"auto"``, computes per-dimension variance directly from
    ``dm`` via :func:`compute_per_dimension_variance`, saves the resulting ``.npy``
    array(s) into ``run_dir`` (or a temporary file if ``run_dir`` is unset), and
    populates the file path(s) in the returned copy of ``likelihood_args``.

    Parameters
    ----------
    likelihood_args : dict, optional
        Raw ``likelihood_args`` dictionary from the prediction config.
    dm : BaseDataModule
        Loaded DataModule used to compute per-dimension variance when requested.
    model : CENetBase
        Loaded forecasting model (inspected for ``normIn`` / ``Range`` scaling).
    run_dir : str, optional
        Run output directory where computed ``.npy`` files are persisted.

    Returns
    -------
    dict
        Deep-copied and resolved ``likelihood_args`` dictionary.
    """
    if not isinstance(likelihood_args, dict):
        return {}

    resolved = dict(likelihood_args)
    noise_cfg = resolved.get("noise")
    if not isinstance(noise_cfg, dict):
        return resolved

    noise_type = noise_cfg.get("type")
    if noise_type not in (
        "variance_by_dimension_mean",
        "variance_by_dimension_sample",
    ):
        return resolved

    noise_args = dict(noise_cfg.get("args") or {})
    mu_file = noise_args.get("mu_data_file")
    var_file = noise_args.get("var_data_file")

    needs_mu = mu_file is None or str(mu_file).strip().lower() == "auto"
    needs_var = (
        noise_type == "variance_by_dimension_sample"
        and (var_file is None or str(var_file).strip().lower() == "auto")
    )

    if not (needs_mu or needs_var):
        return resolved

    if dm is None:
        raise ValueError(
            f"Noise type '{noise_type}' requested automatic variance computation "
            "(mu_data_file='auto' or omitted), but no DataModule was provided."
        )

    variance_mode = noise_args.get("variance_mode", "diff")
    variance_split = noise_args.get("split", "auto")

    norm_range = None
    if getattr(model, "normIn", False) and hasattr(model, "Range"):
        norm_range = _tensor_to_numpy(model.Range)

    out_dir = run_dir if run_dir else os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    mu_save_path = os.path.join(out_dir, "dim_variance_mu.npy") if needs_mu else None
    var_save_path = (
        os.path.join(out_dir, "dim_variance_var.npy") if needs_var else None
    )

    mu_var, _ = compute_per_dimension_variance(
        dm,
        mode=variance_mode,
        split=variance_split,
        norm_range=norm_range,
        save_path=mu_save_path,
        save_var_path=var_save_path,
    )

    if needs_mu:
        noise_args["mu_data_file"] = mu_save_path
    if needs_var:
        noise_args["var_data_file"] = var_save_path

    print(
        f"[Predictor] Computed per-dimension variance (mode='{variance_mode}', "
        f"dim={mu_var.shape[0]}, mean={mu_var.mean():.6f}, "
        f"min={mu_var.min():.6f}, max={mu_var.max():.6f}) -> {mu_save_path}",
        flush=True,
    )

    resolved_noise = dict(noise_cfg)
    resolved_noise["args"] = noise_args
    resolved["noise"] = resolved_noise
    return resolved


def _resolve_ckpt_run_config_dir(load_path: str) -> Optional[str]:
    """
    Safely resolve the run directory containing ``run_config.yaml`` for a
    model run directory or ``.ckpt`` file.

    For a ``.ckpt`` file, only checks the grandparent directory when the
    checkpoint resides inside a ``checkpoints/`` subdirectory; standalone
    ``.ckpt`` files only check their immediate parent directory so unrelated
    grandparent ``run_config.yaml`` files are never accidentally loaded.

    Parameters
    ----------
    load_path : str
        Path to a run directory or ``.ckpt`` checkpoint file.

    Returns
    -------
    str or None
        Directory path containing ``run_config.yaml``, or ``None`` if absent.
    """
    abs_path = os.path.abspath(load_path)
    if os.path.isdir(abs_path):
        return (
            abs_path
            if os.path.isfile(os.path.join(abs_path, "run_config.yaml"))
            else None
        )
    if os.path.isfile(abs_path) and abs_path.endswith(".ckpt"):
        parent = os.path.dirname(abs_path)
        if os.path.basename(parent) == "checkpoints":
            grandparent = os.path.dirname(parent)
            if os.path.isfile(os.path.join(grandparent, "run_config.yaml")):
                return grandparent
        if os.path.isfile(os.path.join(parent, "run_config.yaml")):
            return parent
    return None


def _resolve_predictor_precision(
    config: Dict[str, Any],
) -> Tuple[str, str, torch.dtype]:
    """
    Resolve inference precision from ``config['precision']`` or, when omitted/null,
    from the loaded model's ``run_config.yaml`` (defaulting to ``'fp64'``).

    Parameters
    ----------
    config : dict
        Prediction configuration dictionary.

    Returns
    -------
    tuple of (str, str, torch.dtype)
        ``(canonical_name, pl_precision, model_dtype)``.
    """
    spec = config.get("precision", None)
    if spec is None:
        load_path = config.get("load_model") or config.get("load_network")
        if load_path:
            run_config_dir = _resolve_ckpt_run_config_dir(load_path)
            if run_config_dir is not None:
                run_config_file = os.path.join(run_config_dir, "run_config.yaml")
                with open(run_config_file, "r", encoding="utf-8") as f:
                    loaded_cfg = yaml.safe_load(f) or {}
                spec = loaded_cfg.get("precision", None)
    name, pl_prec, model_dtype = crb.resolve_precision(
        spec if spec is not None else "fp64"
    )
    return str(name), str(pl_prec), model_dtype


def _resolve_predictor_device(config: Dict[str, Any]) -> torch.device:
    """
    Resolve execution device for prediction (CUDA when available unless ``nogpu=True``).

    Parameters
    ----------
    config : dict
        Prediction configuration dictionary.

    Returns
    -------
    torch.device
        ``torch.device("cuda")`` if CUDA is available and ``nogpu`` is falsy,
        otherwise ``torch.device("cpu")``.
    """
    if not config.get("nogpu", False) and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_for_prediction(
    config: Dict[str, Any], metargs: Dict[str, Any], dm: Any
) -> CENetBase:
    """
    Load a trained model checkpoint and configure it for autoregressive prediction.

    Parameters
    ----------
    config : dict
        Prediction configuration.
    metargs : dict
        Runtime metadata.
    dm : BaseDataModule
        DataModule instance.

    Returns
    -------
    CENetBase
        Loaded and configured model placed on the resolved device and dtype.
    """
    _, _, model_dtype = _resolve_predictor_precision(config)
    device = _resolve_predictor_device(config)
    prev_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model_dtype)
    try:
        if model_dtype == torch.float32 and device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        load_path = config.get("load_model") or config.get("load_network")
        load_metargs = {
            k: v for k, v in (metargs or {}).items() if k != "map_location"
        }

        if load_path:
            # Determine checkpoint file
            if os.path.isfile(load_path) and load_path.endswith(".ckpt"):
                nn_ckpt = load_path
            else:
                ckpt_path = os.path.join(load_path, "checkpoints")
                if not os.path.isdir(ckpt_path):
                    raise FileNotFoundError(
                        f"Checkpoints directory not found at {ckpt_path}"
                    )
                potential_ckpts = [
                    a for a in os.listdir(ckpt_path) if a.endswith(".ckpt")
                ]
                if not potential_ckpts:
                    raise FileNotFoundError(f"No checkpoint found in {ckpt_path}")
                for name in ["best", "saved", "last"]:
                    if f"{name}.ckpt" in potential_ckpts:
                        nn_ckpt = os.path.join(ckpt_path, f"{name}.ckpt")
                        break
                else:
                    nn_ckpt = os.path.join(ckpt_path, potential_ckpts[0])

            # Determine model type safely (avoid reading unrelated grandparent configs)
            run_config_dir = _resolve_ckpt_run_config_dir(load_path)
            if run_config_dir is not None:
                run_config_file = os.path.join(run_config_dir, "run_config.yaml")
                with open(run_config_file, "r", encoding="utf-8") as f:
                    loaded_config = yaml.safe_load(f) or {}
                nn_type = (
                    loaded_config.get("network_type")
                    or loaded_config.get("model_type")
                    or config.get("network_type")
                    or config.get("model_type")
                )
            else:
                nn_type = config.get("network_type") or config.get("model_type")

            if nn_type is None:
                raise ValueError(
                    f"Could not determine model type from checkpoint '{load_path}'. "
                    "Specify 'model_type' or 'network_type' in the predictor config."
                )

            nn_cls = get_module("models", nn_type)
            ckpt_data = torch.load(
                nn_ckpt, weights_only=False, map_location="cpu"
            )
            nn_args_saved = copy.deepcopy(
                ckpt_data.get("hyper_parameters", {}).get("args", {})
            )

            # Force autoregressive prediction type
            nn_args_saved["prediction_type"] = "autoregressive"

            # Recursively merge user overrides (preserving nested dicts like darts_model_args / lora_args)
            user_model_args = (
                config.get("network_args") or config.get("model_args") or {}
            )
            filtered_user_args = {
                k: copy.deepcopy(v)
                for k, v in user_model_args.items()
                if k != "normIn"
            }
            if filtered_user_args:
                recursive_update(nn_args_saved, filtered_user_args)

            nn_args = nn_cls.extract_args_from_datamodule(dm, nn_args_saved)

            # Instantiate and populate weights from already-loaded ckpt_data (single torch.load)
            has_loading_flag = hasattr(nn_cls, "_LOADING_FROM_CHECKPOINT")
            prev_loading_flag = getattr(nn_cls, "_LOADING_FROM_CHECKPOINT", False)
            if has_loading_flag:
                nn_cls._LOADING_FROM_CHECKPOINT = True
            try:
                model = nn_cls(args=nn_args, **load_metargs)
            finally:
                if has_loading_flag:
                    nn_cls._LOADING_FROM_CHECKPOINT = prev_loading_flag

            if hasattr(model, "on_load_checkpoint"):
                model.on_load_checkpoint(ckpt_data)
            state_dict = ckpt_data.get("state_dict", ckpt_data)
            if isinstance(state_dict, dict):
                model_keys = set(model.state_dict().keys())
                if any(
                    k.startswith("model.") and k not in model_keys
                    for k in state_dict
                ):
                    state_dict = {
                        (
                            k.removeprefix("model.")
                            if k.startswith("model.") and k not in model_keys
                            else k
                        ): v
                        for k, v in state_dict.items()
                    }
                incompatible = model.load_state_dict(state_dict, strict=False)
                if incompatible.missing_keys or incompatible.unexpected_keys:
                    warn_msg = (
                        f"Checkpoint '{nn_ckpt}' loaded with key mismatches: "
                        f"missing_keys={incompatible.missing_keys}, "
                        f"unexpected_keys={incompatible.unexpected_keys}"
                    )
                    if hasattr(model, "log_warn"):
                        model.log_warn(warn_msg)
                    warnings.warn(warn_msg, UserWarning, stacklevel=2)
            del state_dict, ckpt_data
        else:
            nn_type = config.get("network_type") or config.get("model_type")
            if nn_type is None:
                raise ValueError(
                    "Prediction configuration must specify either 'load_model'/'load_network' "
                    "(to load a checkpoint) or 'model_type'/'network_type' (to instantiate a model directly)."
                )
            nn_cls = get_module("models", nn_type)
            nn_args = {
                "lrate": config.get("lrate", 1e-3),
                "weight_decay": config.get("weight_decay", 0.0),
                "normIn": config.get("normIn", False),
                "lr_scheduler": config.get("lr_scheduler", None),
                "lr_scheduler_args": config.get("lr_scheduler_args", {}),
            }
            user_model_args = (
                config.get("network_args") or config.get("model_args") or {}
            )
            nn_args.update(user_model_args)
            # Force autoregressive prediction type
            nn_args["prediction_type"] = "autoregressive"
            nn_args = nn_cls.extract_args_from_datamodule(dm, nn_args)
            model = nn_cls(args=nn_args, **load_metargs)

        # Populate normalization buffers before computing 'auto' variance statistics
        if (
            getattr(model, "normIn", False)
            and not getattr(model, "normSet", True)
            and dm is not None
            and hasattr(model, "set_norm")
        ):
            model.set_norm(dm)

        # Apply likelihood override if specified in config
        if config.get("likelihood") is not None:
            override_likelihood = config["likelihood"]
            override_likelihood_args = _prepare_likelihood_args_for_prediction(
                config.get("likelihood_args", {}),
                dm=dm,
                model=model,
                run_dir=(metargs or {}).get("run_dir"),
            )
            if hasattr(model, "set_likelihood"):
                model.set_likelihood(override_likelihood, override_likelihood_args)
            else:
                model.likelihood = likelihood_resolver(
                    override_likelihood, override_likelihood_args
                )

        # Forward any inference settings
        if config.get("inference_settings") and hasattr(model, "set_inference_settings"):
            model.set_inference_settings(**config["inference_settings"])

        model = model.to(device=device, dtype=model_dtype)
        model.eval()
        return model
    finally:
        torch.set_default_dtype(prev_default_dtype)


def extract_warmup_context_from_datamodule(
    dm: Any, context_length: int
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[int]]:
    """
    Extract the initial warmup window, optional static covariates, and optional
    species ID from the first non-empty split of ``dm``.

    Prioritizes ``predict_data`` (the standard split for prediction datamodules)
    before falling back to ``test_data``, ``val_data``, and ``train_data``.

    Parameters
    ----------
    dm : BaseDataModule
        DataModule instance.
    context_length : int
        Number of context frames required by the model.

    Returns
    -------
    tuple of (torch.Tensor, torch.Tensor or None, int or None)
        - ``warmup``: Context tensor of shape ``(1, context_length, target_dim)``.
        - ``static_cov``: Static covariate tensor of shape ``(1, static_dim)`` or ``None``.
        - ``species_id``: Integer species identifier or ``None``.

    Raises
    ------
    ValueError
        If no non-empty split exists, the batch format is unsupported, or the
        extracted window has fewer than ``context_length`` timesteps.
    """
    if hasattr(dm, "setup"):
        for stage in ("predict", "test", "fit"):
            try:
                dm.setup(stage=stage)
            except Exception:
                continue

    first_batch = None
    candidates = (
        ("predict_data", "predict_dataloader"),
        ("test_data", "test_dataloader"),
        ("val_data", "val_dataloader"),
        ("train_data", "train_dataloader"),
    )
    for data_attr, loader_attr in candidates:
        ds_obj = getattr(dm, data_attr, None)
        if ds_obj is not None:
            try:
                if len(ds_obj) == 0:
                    continue
                first_batch = ds_obj[0]
                break
            except (TypeError, IndexError, KeyError):
                pass
        if not hasattr(dm, loader_attr):
            continue
        try:
            dl = getattr(dm, loader_attr)()
            if dl is None:
                continue
            first_batch = next(iter(dl))
            break
        except (StopIteration, Exception):
            continue

    if first_batch is None:
        raise ValueError(
            "DataModule has no non-empty split (predict/test/val/train) "
            "available for warmup extraction."
        )

    sample_dict: Optional[Dict[str, Any]] = None
    if isinstance(first_batch, dict) and "past_target" in first_batch:
        sample_dict = first_batch
        past = first_batch["past_target"]
    elif isinstance(first_batch, torch.Tensor):
        past = first_batch
    elif isinstance(first_batch, (list, tuple)):
        item0 = first_batch[0]
        if isinstance(item0, dict) and "past_target" in item0:
            sample_dict = item0
            past = item0["past_target"]
        else:
            past = item0
    else:
        raise ValueError(
            f"Unsupported batch format from DataModule: {type(first_batch)}"
        )

    if past.ndim == 2:
        past = past.unsqueeze(0)

    if past.shape[1] < context_length:
        raise ValueError(
            f"DataModule first batch has {past.shape[1]} timesteps, but model requires "
            f"context_length={context_length} timesteps for warmup."
        )

    warmup = past[0:1, :context_length, :]

    static_cov: Optional[torch.Tensor] = None
    species_id: Optional[int] = None
    if sample_dict is not None:
        raw_sc = sample_dict.get("static_covariates")
        if raw_sc is not None:
            sc_t = (
                raw_sc
                if isinstance(raw_sc, torch.Tensor)
                else torch.as_tensor(raw_sc)
            )
            static_cov = sc_t[0:1] if sc_t.ndim >= 2 else sc_t.unsqueeze(0)

        raw_sid = sample_dict.get("species_id")
        if raw_sid is not None:
            if isinstance(raw_sid, torch.Tensor):
                species_id = int(raw_sid.reshape(-1)[0].item())
            elif isinstance(raw_sid, (list, tuple, np.ndarray)):
                species_id = int(np.asarray(raw_sid).reshape(-1)[0])
            else:
                species_id = int(raw_sid)

    if species_id is None and hasattr(dm, "get_species_ids"):
        try:
            dm_sids = dm.get_species_ids()
            if len(dm_sids) == 1:
                species_id = int(dm_sids[0])
        except Exception:
            pass

    return warmup, static_cov, species_id


def extract_warmup_from_datamodule(dm: Any, context_length: int) -> torch.Tensor:
    """
    Extract the initial warmup context window from the loaded DataModule.

    Parameters
    ----------
    dm : BaseDataModule
        DataModule instance.
    context_length : int
        Number of context frames required by the model.

    Returns
    -------
    torch.Tensor
        Warmup context tensor of shape ``(1, context_length, target_dim)``.
    """
    warmup, _, _ = extract_warmup_context_from_datamodule(dm, context_length)
    return warmup


def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert a tensor to a NumPy array, upcasting ``bfloat16`` to ``float32``."""
    t = tensor.detach().cpu()
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.numpy()


def _to_yaml_serializable(val: Any) -> Any:
    """Recursively convert tensors and NumPy scalars/arrays to YAML-safe Python types."""
    if isinstance(val, torch.Tensor):
        return val.item() if val.ndim == 0 else val.detach().cpu().tolist()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, dict):
        return {str(k): _to_yaml_serializable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_yaml_serializable(x) for x in val]
    return val


def predict(config_path: Optional[str] = None, debug: bool = False) -> Dict[str, Any]:
    """
    Execute an arbitrary-length autoregressive prediction rollout and evaluate plotters.

    Parameters
    ----------
    config_path : str, optional
        Path to the predictor YAML configuration file. When ``None``, parsed from
        CLI arguments.
    debug : bool, default False
        Whether to enable debug overrides.

    Returns
    -------
    dict of str to Any
        YAML-serializable dictionary of collected test plotter metrics.
    """
    config, metargs = prepare_prediction_config(config_path=config_path, debug=debug)
    run_dir = metargs["run_dir"]
    precision_name, pl_precision, model_dtype = _resolve_predictor_precision(config)
    device = _resolve_predictor_device(config)

    # Load datamodule (only for initial warmup context)
    dm = crb.load_datamodule(config, metargs)

    # Load model and configure autoregressive mode (on resolved device & dtype)
    model = load_model_for_prediction(config, metargs, dm)
    model.datamodule = dm
    if hasattr(model, "validate_datamodule_lengths"):
        model.validate_datamodule_lengths(datamodule=dm, stage="predict")

    # Determine prediction steps
    predict_steps = config.get("predict_steps")
    if predict_steps is None:
        predict_steps = config.get("inference_args", {}).get("predict_steps", 1000)
    predict_steps = int(predict_steps)
    include_warmup = bool(config.get("include_warmup", False))

    context_length = (
        model.get_context_length()
        if hasattr(model, "get_context_length")
        else getattr(model, "context_length", getattr(model, "input_chunk_length", 10))
    )

    # Extract initial warmup context window, optional static covariates, and species ID
    warmup, static_cov, species_id = extract_warmup_context_from_datamodule(
        dm, context_length
    )

    # Attach test plotters
    test_plotters = config.get("test_plotters", [])
    if isinstance(test_plotters, dict):
        for name, args in test_plotters.items():
            model.add_test_plotter(name, args)
    elif isinstance(test_plotters, list):
        for item in test_plotters:
            if isinstance(item, dict):
                model.add_test_plotter(
                    item.get("tester_type"), item.get("tester_args")
                )

    model._plot_test_start()

    # Streaming callback to feed chunks to test plotters (always outside bf16 autocast)
    def on_chunk_callback(chunk: torch.Tensor) -> None:
        with torch.autocast(device_type=chunk.device.type, enabled=False):
            chunk_2d = chunk.reshape(-1, chunk.shape[-1])
            if chunk_2d.dtype == torch.bfloat16:
                chunk_2d = chunk_2d.float()
            chunk_meta: Dict[str, Any] = {}
            if species_id is not None:
                chunk_meta["species_id"] = torch.full(
                    (chunk_2d.shape[0],),
                    species_id,
                    dtype=torch.long,
                    device=chunk_2d.device,
                )
            model._plot_test_batch(
                inp=chunk_2d,
                latent=chunk_2d,
                output=chunk_2d,
                labels={},
                meta=chunk_meta,
                datamodule=dm,
            )

    # Execute long trajectory rollout
    rollout_kwargs: Dict[str, Any] = {}
    if static_cov is not None:
        rollout_kwargs["static_cov"] = static_cov

    if hasattr(model, "rollout"):
        first_param = next(model.parameters(), None)
        model_device = first_param.device if first_param is not None else device
        active_dtype = first_param.dtype if first_param is not None else model_dtype
        print(
            f"[Predictor] Starting autoregressive rollout of {predict_steps} steps "
            f"(precision={precision_name} [{pl_precision}], device={model_device}, "
            f"dtype={active_dtype})...",
            flush=True,
        )
        autocast_ctx = (
            torch.autocast(device_type=model_device.type, dtype=torch.bfloat16)
            if pl_precision == "bf16-mixed"
            else contextlib.nullcontext()
        )
        prev_default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(model_dtype)
        try:
            with autocast_ctx:
                trajectory = model.rollout(
                    warmup=warmup,
                    n_steps=predict_steps,
                    on_chunk=on_chunk_callback,
                    include_warmup=include_warmup,
                    **rollout_kwargs,
                )
        finally:
            torch.set_default_dtype(prev_default_dtype)
    else:
        raise TypeError(
            f"Model {type(model).__name__} does not implement 'rollout' required by predictor."
        )

    # Finalize test plotters and render plots
    print("[Predictor] Rollout finished; finalizing test plotters...", flush=True)
    model._plot_test_finish()

    # Persist test plotter metrics to metrics.yaml
    plotter_metrics: Dict[str, Any] = {}
    if hasattr(model, "get_test_plotter_metrics"):
        plotter_metrics = _to_yaml_serializable(model.get_test_plotter_metrics() or {})
    metrics_path = os.path.join(run_dir, "metrics.yaml")
    with open(metrics_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(plotter_metrics, f, sort_keys=False)

    # Save trajectories to disk
    pred_path = os.path.join(run_dir, "prediction.npy")
    warmup_path = os.path.join(run_dir, "warmup.npy")
    np.save(pred_path, _tensor_to_numpy(trajectory))
    np.save(warmup_path, _tensor_to_numpy(warmup.squeeze(0)))

    print(
        f"[Predictor] Completed rollout of {predict_steps} steps. "
        f"Saved prediction to {pred_path}, warmup to {warmup_path}, "
        f"and metrics to {metrics_path}.",
        flush=True,
    )
    return plotter_metrics


def main() -> None:
    """Main CLI entry point for predictor."""
    predict()


if __name__ == "__main__":
    main()
