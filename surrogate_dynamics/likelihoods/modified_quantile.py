import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from darts.utils.likelihood_models import QuantileRegression

from surrogate_dynamics.likelihoods.modified_gaussian import (
    _load_npy_cached,
    _require_fields,
)


def _sample_quantiles(
    quantiles: List[float],
    model_output: torch.Tensor,
    probs: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Inverse CDF linear interpolation sampling over predicted quantiles.

    Parameters
    ----------
    quantiles : list of float
        Quantile levels.
    model_output : torch.Tensor
        Model output tensor of shape
        ``(batch_size, n_timesteps, n_components, n_quantiles)``.
    probs : torch.Tensor, optional
        Sampling probabilities in ``[0, 1]``. If ``None``, drawn uniformly at random.
    generator : torch.Generator, optional
        Optional PyTorch random generator used when sampling ``probs``.

    Returns
    -------
    torch.Tensor
        Sampled tensor of shape ``(batch_size, n_timesteps, n_components)``.
    """
    device = model_output.device
    num_samples, n_timesteps, n_components, n_quantiles = model_output.shape
    if n_quantiles == 1:
        return model_output[..., 0]

    if probs is None:
        probs = torch.rand(
            size=(
                num_samples,
                n_timesteps,
                n_components,
                1,
            ),
            device=device,
            dtype=model_output.dtype,
            generator=generator,
        )
    probas = probs.unsqueeze(-2)
    p = torch.tile(probas, (1, 1, 1, n_quantiles, 1)).transpose(4, 3)

    tquantiles = torch.tensor(
        quantiles, device=device, dtype=model_output.dtype
    ).reshape((1, 1, 1, -1))
    left_idx = torch.sum(p > tquantiles, dim=-1)
    right_idx = left_idx + 1

    repeat_count = [1] * n_quantiles
    repeat_count[0] = 2
    repeat_count[-1] = 2
    repeat_count_tensor = torch.tensor(repeat_count, device=device)
    shifted_output = torch.repeat_interleave(model_output, repeat_count_tensor, dim=-1)

    left_value = torch.gather(shifted_output, index=left_idx, dim=-1)
    right_value = torch.gather(shifted_output, index=right_idx, dim=-1)

    ext_quantiles = [0.0] + list(quantiles) + [1.0]
    expanded_q = torch.tile(
        torch.tensor(ext_quantiles, device=device, dtype=model_output.dtype),
        left_idx.shape,
    )

    left_q = torch.gather(expanded_q, index=left_idx, dim=-1)
    right_q = torch.gather(expanded_q, index=right_idx, dim=-1)

    denom = right_q - left_q
    denom = torch.where(denom == 0.0, torch.ones_like(denom), denom)
    weights = (probs - left_q) / denom
    inter = left_value + weights * (right_value - left_value)

    return inter.squeeze(-1)


def fixed_variance(
    quantiles: List[float],
    model_output: torch.Tensor,
    args: Optional[Dict[str, Any]],
) -> torch.Tensor:
    """
    Sample predictions and add Gaussian noise with fixed variance.

    Parameters
    ----------
    quantiles : list of float
        Quantile levels corresponding to the last dimension of ``model_output``.
    model_output : torch.Tensor
        Quantile output tensor of shape
        ``(batch_size, n_timesteps, n_components, n_quantiles)``.
    args : dict, optional
        Noise configuration containing ``"variance"`` and optional
        ``"use_median"`` (bool, default ``False``).

    Returns
    -------
    torch.Tensor
        Sampled tensor of shape ``(batch_size, n_timesteps, n_components)``.

    Raises
    ------
    ValueError
        If ``"variance"`` is missing or negative.
    """
    valid_args = _require_fields(args, ["variance"], "fixed_variance")
    variance = float(valid_args["variance"])
    if variance < 0.0:
        raise ValueError(f"'variance' must be non-negative, got {variance}")
    std = torch.as_tensor(
        variance, device=model_output.device, dtype=model_output.dtype
    ).sqrt()
    if valid_args.get("use_median", False):
        med_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        base = model_output[..., med_idx]
    else:
        base = _sample_quantiles(quantiles, model_output)
    return torch.normal(base, std.expand_as(base))


def scaled_variance(
    quantiles: List[float],
    model_output: torch.Tensor,
    args: Optional[Dict[str, Any]],
) -> torch.Tensor:
    """
    Scale quantile spread around median by ``scale_factor`` then sample via inverse CDF.

    Parameters
    ----------
    quantiles : list of float
        Quantile levels corresponding to the last dimension of ``model_output``.
    model_output : torch.Tensor
        Quantile output tensor of shape
        ``(batch_size, n_timesteps, n_components, n_quantiles)``.
    args : dict, optional
        Noise configuration containing ``"scale_factor"``.

    Returns
    -------
    torch.Tensor
        Sampled tensor of shape ``(batch_size, n_timesteps, n_components)``.

    Raises
    ------
    ValueError
        If ``scale_factor`` is missing or negative.
    """
    valid_args = _require_fields(args, ["scale_factor"], "scaled_variance")
    scale_factor = float(valid_args["scale_factor"])
    if scale_factor < 0.0:
        raise ValueError(f"'scale_factor' must be non-negative, got {scale_factor}")
    med_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
    med = model_output[..., med_idx : med_idx + 1]
    scaled_output = med + (model_output - med) * scale_factor
    return _sample_quantiles(quantiles, scaled_output)


scaled_spread = scaled_variance


def variance_by_dimension_mean(
    quantiles: List[float],
    model_output: torch.Tensor,
    args: Optional[Dict[str, Any]],
) -> torch.Tensor:
    """
    Add dimension-wise Gaussian noise parameterized by mean variances from a ``.npy`` file.

    Parameters
    ----------
    quantiles : list of float
        Quantile levels corresponding to the last dimension of ``model_output``.
    model_output : torch.Tensor
        Quantile output tensor of shape
        ``(batch_size, n_timesteps, n_components, n_quantiles)``.
    args : dict, optional
        Noise configuration containing ``"mu_data_file"``, optional
        ``"scale_factor"`` (default ``1.0``), and optional ``"use_median"``.

    Returns
    -------
    torch.Tensor
        Sampled tensor of shape ``(batch_size, n_timesteps, n_components)``.

    Raises
    ------
    ValueError
        If ``"mu_data_file"`` is missing, the file is missing, ``scale_factor``
        is negative, or its length does not match ``model_output.shape[2]``.
    """
    valid_args = _require_fields(
        args, ["mu_data_file"], "variance_by_dimension_mean"
    )
    mu_data_file = valid_args["mu_data_file"]
    scale_factor = float(valid_args.get("scale_factor", 1.0))
    if scale_factor < 0.0:
        raise ValueError(f"'scale_factor' must be non-negative, got {scale_factor}")
    mu_data = _load_npy_cached(mu_data_file, label="Mu data")
    if mu_data.shape[0] != model_output.shape[2]:
        raise ValueError(
            f"Mu data shape {mu_data.shape} does not match model components {model_output.shape[2]}"
        )
    if valid_args.get("use_median", False):
        med_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        base = model_output[..., med_idx]
    else:
        base = _sample_quantiles(quantiles, model_output)
    if scale_factor == 0.0:
        return base
    mu_scaled = np.clip(mu_data * scale_factor, a_min=0.0, a_max=None)
    sig = torch.sqrt(
        torch.from_numpy(mu_scaled.copy()).to(
            device=model_output.device, dtype=model_output.dtype
        )
    )
    return torch.normal(base, sig.expand_as(base))


def variance_by_dimension_sample(
    quantiles: List[float],
    model_output: torch.Tensor,
    args: Optional[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    torch_rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Add dimension-wise Gaussian noise parameterized by ``mu_data_file`` (mean
    variance) and ``var_data_file`` (variance of the per-dimension variance).

    Parameters
    ----------
    quantiles : list of float
        Quantile levels corresponding to the last dimension of ``model_output``.
    model_output : torch.Tensor
        Quantile output tensor of shape
        ``(batch_size, n_timesteps, n_components, n_quantiles)``.
    args : dict, optional
        Noise configuration containing ``"mu_data_file"``, ``"var_data_file"``,
        optional ``"scale_factor"`` (default ``1.0``), ``"use_median"``, and
        optional ``"seed"``.
    rng : np.random.Generator, optional
        Optional persistent NumPy random generator for drawing per-dimension
        variances across rollout steps.
    torch_rng : torch.Generator, optional
        Optional persistent PyTorch random generator for quantile and Gaussian
        sampling.

    Returns
    -------
    torch.Tensor
        Sampled tensor of shape ``(batch_size, n_timesteps, n_components)``.

    Raises
    ------
    ValueError
        If required keys or files are missing, ``scale_factor`` is negative, or
        shapes do not match ``model_output.shape[2]``.
    """
    valid_args = _require_fields(
        args, ["mu_data_file", "var_data_file"], "variance_by_dimension_sample"
    )
    mu_data_file = valid_args["mu_data_file"]
    var_data_file = valid_args["var_data_file"]
    scale_factor = float(valid_args.get("scale_factor", 1.0))
    if scale_factor < 0.0:
        raise ValueError(f"'scale_factor' must be non-negative, got {scale_factor}")
    mu_data = _load_npy_cached(mu_data_file, label="Mu data")
    var_data = _load_npy_cached(var_data_file, label="Variance data")
    if var_data.shape != mu_data.shape:
        raise ValueError(
            f"Variance data shape {var_data.shape} does not match mu data shape {mu_data.shape}"
        )
    if mu_data.shape[0] != model_output.shape[2]:
        raise ValueError(
            f"Mu data shape {mu_data.shape} does not match model components {model_output.shape[2]}"
        )
    if valid_args.get("use_median", False):
        med_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        base = model_output[..., med_idx]
    else:
        base = _sample_quantiles(quantiles, model_output, generator=torch_rng)
    if scale_factor == 0.0:
        return base
    # var_data stores the variance of the per-dimension variance (var_of_var);
    # normal sampling expects standard deviation (scale = sqrt(var_of_var)).
    std_of_var = np.sqrt(np.clip(var_data, 0.0, None))
    if rng is not None:
        sampled_var = rng.normal(mu_data, std_of_var)
    else:
        seed = valid_args.get("seed")
        if seed is not None:
            sampled_var = np.random.default_rng(int(seed)).normal(
                mu_data, std_of_var
            )
        else:
            sampled_var = np.random.normal(mu_data, std_of_var)
    var = np.clip(sampled_var * scale_factor, a_min=0.0, a_max=None)
    sig = torch.sqrt(
        torch.from_numpy(np.asarray(var, dtype=np.float64)).to(
            device=model_output.device, dtype=model_output.dtype
        )
    )
    if torch_rng is not None:
        return torch.normal(base, sig.expand_as(base), generator=torch_rng)
    return torch.normal(base, sig.expand_as(base))


_REGISTRY = {
    "fixed_variance": fixed_variance,
    "scaled_variance": scaled_variance,
    "scaled_spread": scaled_spread,
    "variance_by_dimension_mean": variance_by_dimension_mean,
    "variance_by_dimension_sample": variance_by_dimension_sample,
}


class ModifiedQuantileRegression(QuantileRegression):
    """
    Quantile regression likelihood extending
    :class:`darts.utils.likelihood_models.QuantileRegression` with configurable
    inference-time noise sampling strategies (``fixed_variance``,
    ``scaled_variance`` / ``scaled_spread``, ``variance_by_dimension_mean``,
    ``variance_by_dimension_sample``).

    Parameters
    ----------
    quantiles : list of float, optional
        List of quantiles centered around ``q = 0.5``.
    args : dict, optional
        Configuration dictionary containing an optional ``"noise"`` dictionary
        ``{'type': '<name>', 'args': {...}}``.
    **kwargs
        Additional keyword arguments (e.g., ``noise``).
    """

    _IDENTIFIER = "ModifiedQuantile"

    def __init__(
        self,
        quantiles: Optional[list[float]] = None,
        args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(quantiles)
        unknown_kwargs = sorted(set(kwargs.keys()) - {"noise"})
        if unknown_kwargs:
            warnings.warn(
                f"Unrecognized keyword argument(s) {unknown_kwargs} passed to "
                f"{type(self).__name__}.",
                UserWarning,
                stacklevel=2,
            )
        self.args = dict(args or {})
        noise_cfg = self.args.get("noise")
        if noise_cfg is None and "noise" in kwargs:
            noise_cfg = kwargs["noise"]
        self.noise_type = (
            noise_cfg.get("type") if isinstance(noise_cfg, dict) else None
        )
        self.noise_args = (
            noise_cfg.get("args", {}) if isinstance(noise_cfg, dict) else {}
        )
        self._rng_seed: Optional[int] = None
        self._np_rng: Optional[np.random.Generator] = None
        self._torch_rngs: Dict[str, torch.Generator] = {}
        raw_seed = (
            self.noise_args.get("seed")
            if isinstance(self.noise_args, dict)
            else None
        )
        if raw_seed is not None:
            self._init_rng(int(raw_seed))

    def _init_rng(self, seed: int) -> None:
        """Initialize persistent NumPy and PyTorch RNG state from ``seed``."""
        self._rng_seed = int(seed)
        self._np_rng = np.random.default_rng(self._rng_seed)
        self._torch_rngs = {}

    def _get_rngs(
        self,
        noise_args: Optional[Dict[str, Any]],
        device: torch.device,
    ) -> Tuple[Optional[np.random.Generator], Optional[torch.Generator]]:
        """
        Return persistent ``(np_rng, torch_rng)`` generators when ``seed`` is
        configured in ``noise_args``, initializing once per seed so consecutive
        rollout calls draw distinct yet reproducible samples.
        """
        raw_seed = (
            noise_args.get("seed") if isinstance(noise_args, dict) else None
        )
        if raw_seed is None:
            return None, None
        seed_int = int(raw_seed)
        if self._np_rng is None or self._rng_seed != seed_int:
            self._init_rng(seed_int)
        dev_key = str(device)
        torch_rng = self._torch_rngs.get(dev_key)
        if torch_rng is None:
            torch_rng = torch.Generator(device=device)
            torch_rng.manual_seed(seed_int)
            self._torch_rngs[dev_key] = torch_rng
        return self._np_rng, torch_rng

    def compute_loss(
        self,
        model_output: torch.Tensor,
        target: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute quantile pinball loss matching Darts' scalar-Tensor contract.

        Parameters
        ----------
        model_output : torch.Tensor
            Predicted quantiles of shape
            ``(batch_size, n_timesteps, n_target_variables, n_quantiles)``.
        target : torch.Tensor
            Target tensor of shape ``(batch_size, n_timesteps, n_target_variables)``.
        sample_weight : torch.Tensor, optional
            Optional sample weights broadcastable to ``(batch_size, n_timesteps, n_target_variables)``.

        Returns
        -------
        torch.Tensor
            Scalar mean quantile loss tensor.
        """
        dim_q = 3
        device = model_output.device

        if getattr(self, "first", False):
            if not (
                len(model_output.shape) == 4
                and len(target.shape) == 3
                and model_output.shape[:2] == target.shape[:2]
            ):
                raise ValueError("mismatch between predicted and target shape")
            if model_output.shape[dim_q] != len(self.quantiles):
                raise ValueError(
                    "mismatch between number of predicted quantiles and target quantiles"
                )
            self.quantiles_tensor = torch.tensor(
                self.quantiles, device=device, dtype=model_output.dtype
            )
            self.first = False
        elif (
            self.quantiles_tensor is None
            or self.quantiles_tensor.device != device
            or self.quantiles_tensor.dtype != model_output.dtype
        ):
            self.quantiles_tensor = torch.tensor(
                self.quantiles, device=device, dtype=model_output.dtype
            )
        errors = target.unsqueeze(-1) - model_output
        losses = torch.max(
            (self.quantiles_tensor - 1) * errors, self.quantiles_tensor * errors
        ).sum(dim=dim_q)

        if sample_weight is not None:
            losses = losses * sample_weight

        return losses.mean()

    def sample(
        self,
        model_output: torch.Tensor,
        noise_type: Optional[str] = None,
        noise_args: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """
        Sample predictions from the predicted quantiles.

        Parameters
        ----------
        model_output : torch.Tensor
            Quantile output tensor of shape
            ``(batch_size, n_timesteps, n_components, n_quantiles)``.
        noise_type : str, optional
            Optional override for the configured noise sampling strategy.
        noise_args : dict, optional
            Optional override for the configured noise arguments.

        Returns
        -------
        torch.Tensor
            Sampled tensor of shape ``(batch_size, n_timesteps, n_components)``.
        """
        effective_noise_type = noise_type if noise_type is not None else self.noise_type
        effective_noise_args = noise_args if noise_args is not None else self.noise_args

        if effective_noise_type is None:
            return _sample_quantiles(self.quantiles, model_output)

        if effective_noise_type not in _REGISTRY:
            raise ValueError(
                f"Unknown noise_type '{effective_noise_type}' for ModifiedQuantile. "
                f"Available: {list(_REGISTRY.keys())}"
            )
        if effective_noise_type == "variance_by_dimension_sample":
            np_rng, torch_rng = self._get_rngs(
                effective_noise_args, model_output.device
            )
            return variance_by_dimension_sample(
                self.quantiles,
                model_output,
                effective_noise_args,
                rng=np_rng,
                torch_rng=torch_rng,
            )
        return _REGISTRY[effective_noise_type](
            self.quantiles, model_output, effective_noise_args
        )
