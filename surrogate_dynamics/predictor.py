import os
import shutil
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import yaml

import collective_encoder.ce_run_base as crb
from collective_encoder.common.registry import get_module
from collective_encoder.models.neural_nets.base import CENetBase
from gslibs.utils.common import recursive_update
from surrogate_dynamics import CONFIG_PATH as SD_CONFIG_PATH
from surrogate_dynamics.likelihoods.resolver import likelihood_resolver
from surrogate_dynamics.propagators.base import AutoregressivePropagatorBase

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

        for k, v in args.items():
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, dict):
                        for ax in ["x", "y", "z"]:
                            val = str(sub_v.get(ax, "")).strip().lower()
                            if (
                                val.startswith("labels:")
                                or val.startswith("labels_")
                                or (val.startswith("labels") and len(val) == 6)
                            ):
                                raise ValueError(
                                    f"Test plotter '{name}' callback '{sub_k}' references ground-truth "
                                    f"'{sub_v[ax]}', but 'predictor' generates a free-running rollout without "
                                    f"ground-truth labels. Ground-truth labels are unavailable during prediction. "
                                    f"Please remove references to labels or plot predictions instead."
                                )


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
    if config_path and os.path.isfile(config_path):
        shutil.copy2(config_path, run_config_target)
    else:
        with open(run_config_target, "w") as f:
            yaml.dump(config, f)

    return config, metargs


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
        Loaded and configured model.
    """
    load_path = config.get("load_model") or config.get("load_network")

    if load_path:
        # Determine checkpoint file
        if os.path.isfile(load_path) and load_path.endswith(".ckpt"):
            nn_ckpt = load_path
            run_config_dir = os.path.dirname(os.path.dirname(load_path))
        else:
            ckpt_path = os.path.join(load_path, "checkpoints")
            if not os.path.isdir(ckpt_path):
                raise FileNotFoundError(f"Checkpoints directory not found at {ckpt_path}")
            potential_ckpts = [a for a in os.listdir(ckpt_path) if a.endswith(".ckpt")]
            if not potential_ckpts:
                raise FileNotFoundError(f"No checkpoint found in {ckpt_path}")
            for name in ["best", "saved", "last"]:
                if f"{name}.ckpt" in potential_ckpts:
                    nn_ckpt = os.path.join(ckpt_path, f"{name}.ckpt")
                    break
            else:
                nn_ckpt = os.path.join(ckpt_path, potential_ckpts[0])
            run_config_dir = load_path

        # Determine model type
        run_config_file = os.path.join(run_config_dir, "run_config.yaml")
        if os.path.isfile(run_config_file):
            with open(run_config_file, "r") as f:
                loaded_config = yaml.safe_load(f)
            nn_type = loaded_config.get("network_type") or loaded_config.get(
                "model_type"
            )
        else:
            nn_type = config.get("network_type") or config.get("model_type")

        if nn_type is None:
            raise ValueError(
                f"Could not determine model type from checkpoint directory {run_config_dir}."
            )

        nn_cls = get_module("models", nn_type)
        ckpt_data = torch.load(nn_ckpt, weights_only=False, map_location=torch.device("cpu"))
        nn_args_saved = ckpt_data["hyper_parameters"]["args"]

        # Force autoregressive prediction type
        nn_args_saved["prediction_type"] = "autoregressive"

        # Merge user overrides if any
        user_model_args = (
            config.get("network_args") or config.get("model_args") or {}
        )
        for k, v in user_model_args.items():
            if k != "normIn":
                nn_args_saved[k] = v

        nn_args = nn_cls.extract_args_from_datamodule(dm, nn_args_saved)
        model = nn_cls.load_from_checkpoint(nn_ckpt, args=nn_args, **metargs)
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
        model = nn_cls(args=nn_args, **metargs)

    # Apply likelihood override if specified in config
    if config.get("likelihood") is not None:
        override_likelihood = config["likelihood"]
        override_likelihood_args = config.get("likelihood_args", {})
        if hasattr(model, "set_likelihood"):
            model.set_likelihood(override_likelihood, override_likelihood_args)
        else:
            model.likelihood = likelihood_resolver(
                override_likelihood, override_likelihood_args
            )

    # Forward any inference settings
    if config.get("inference_settings") and hasattr(model, "set_inference_settings"):
        model.set_inference_settings(**config["inference_settings"])

    model.eval()
    return model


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
    dm.setup(stage="test")
    dataloader = None
    if hasattr(dm, "test_dataloader"):
        try:
            dataloader = dm.test_dataloader()
        except Exception:
            dataloader = None
    if dataloader is None and hasattr(dm, "predict_dataloader"):
        dataloader = dm.predict_dataloader()
    if dataloader is None and hasattr(dm, "val_dataloader"):
        dataloader = dm.val_dataloader()
    if dataloader is None:
        dataloader = dm.train_dataloader()

    first_batch = next(iter(dataloader))
    if isinstance(first_batch, dict) and "past_target" in first_batch:
        past = first_batch["past_target"]
    elif isinstance(first_batch, torch.Tensor):
        past = first_batch
    elif isinstance(first_batch, (list, tuple)):
        past = first_batch[0]
        if isinstance(past, dict) and "past_target" in past:
            past = past["past_target"]
    else:
        raise ValueError(f"Unsupported batch format from DataModule: {type(first_batch)}")

    if past.ndim == 2:
        past = past.unsqueeze(0)

    if past.shape[1] < context_length:
        raise ValueError(
            f"DataModule first batch has {past.shape[1]} timesteps, but model requires "
            f"context_length={context_length} timesteps for warmup."
        )

    warmup = past[0:1, :context_length, :]
    return warmup


def predict() -> None:
    """
    Execute an arbitrary-length autoregressive prediction rollout and evaluate plotters.
    """
    config, metargs = prepare_prediction_config()
    run_dir = metargs["run_dir"]

    # Load datamodule (only for initial warmup context)
    dm = crb.load_datamodule(config, metargs)

    # Load model and configure autoregressive mode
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

    # Extract initial warmup context window
    warmup = extract_warmup_from_datamodule(dm, context_length)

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

    # Streaming callback to feed chunks to test plotters
    def on_chunk_callback(chunk: torch.Tensor) -> None:
        chunk_2d = chunk.view(-1, chunk.shape[-1])
        model._plot_test_batch(
            inp=chunk_2d,
            latent=chunk_2d,
            output=chunk_2d,
            labels={},
            meta={},
            datamodule=dm,
        )

    # Execute long trajectory rollout
    if hasattr(model, "rollout"):
        trajectory = model.rollout(
            warmup=warmup,
            n_steps=predict_steps,
            on_chunk=on_chunk_callback,
            include_warmup=include_warmup,
        )
    else:
        raise TypeError(
            f"Model {type(model).__name__} does not implement 'rollout' required by predictor."
        )

    # Finalize test plotters and render plots
    model._plot_test_finish()

    # Save trajectories to disk
    pred_path = os.path.join(run_dir, "prediction.npy")
    warmup_path = os.path.join(run_dir, "warmup.npy")
    np.save(pred_path, trajectory.detach().cpu().numpy())
    np.save(warmup_path, warmup.detach().cpu().squeeze(0).numpy())

    print(
        f"[Predictor] Completed rollout of {predict_steps} steps. "
        f"Saved prediction to {pred_path} and warmup to {warmup_path}."
    )


def main() -> None:
    """Main CLI entry point for predictor."""
    predict()


if __name__ == "__main__":
    main()
