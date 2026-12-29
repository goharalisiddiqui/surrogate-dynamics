import os
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from collective_encoder.common.config_check import validate_required_fields
from darts.utils.likelihood_models import GaussianLikelihood

_NPY_CACHE: Dict[Tuple[str, float], np.ndarray] = {}


def _load_npy_cached(path: str, label: str = "Data") -> np.ndarray:
    """
    Load a 1-D NumPy array from ``path`` with in-memory caching keyed by
    ``(abspath, mtime)``.

    Parameters
    ----------
    path : str
        Path to a ``.npy`` file.
    label : str, default "Data"
        Human-readable label used in error messages.

    Returns
    -------
    np.ndarray
        Loaded 1-D NumPy array.

    Raises
    ------
    ValueError
        If the file does not exist or the loaded array is not 1-D.
    """
    abs_path = os.path.abspath(str(path))
    try:
        mtime = os.path.getmtime(abs_path)
    except OSError as exc:
        raise ValueError(f"{label} file not found at {path}") from exc

    cache_key = (abs_path, mtime)
    arr = _NPY_CACHE.get(cache_key)
    if arr is None:
        try:
            arr = np.asarray(np.load(abs_path))
        except FileNotFoundError as exc:
            raise ValueError(f"{label} file not found at {path}") from exc
        if arr.ndim != 1:
            raise ValueError(
                f"{label} array at {path} must be 1-D, got shape {arr.shape}"
            )
        _NPY_CACHE[cache_key] = arr
    return arr


def _require_fields(
    args: Optional[Dict[str, Any]],
    fields: List[str],
    strategy: str,
) -> Dict[str, Any]:
    """
    Validate that all required keys are present in ``args`` for ``strategy``.

    Parameters
    ----------
    args : dict or None
        Noise argument dictionary.
    fields : list of str
        Required key names.
    strategy : str
        Name of the noise sampling strategy used in error messages.

    Returns
    -------
    dict of str to Any
        Validated argument dictionary.

    Raises
    ------
    ValueError
        If ``args`` is missing, not a dictionary, or lacks any key in ``fields``.
    """
    if not isinstance(args, dict):
        raise ValueError(
            f"Missing required noise_args {fields} for '{strategy}'."
        )
    missing = validate_required_fields(args, fields)
    if isinstance(missing, list):
        raise ValueError(
            f"Missing required key(s) {missing} in noise_args for '{strategy}'."
        )
    return args


def fixed_variance(
    mu: torch.Tensor, sigma: torch.Tensor, args: Optional[Dict[str, Any]]
) -> torch.Tensor:
    """
    Sample from a Gaussian distribution with a constant user-specified variance.

    Parameters
    ----------
    mu : torch.Tensor
        Predicted mean tensor.
    sigma : torch.Tensor
        Predicted standard deviation tensor (unused; replaced by fixed variance).
    args : dict
        Noise configuration dictionary containing ``"variance"``.

    Returns
    -------
    torch.Tensor
        Sampled tensor of the same shape, device, and dtype as ``mu``.

    Raises
    ------
    ValueError
        If ``"variance"`` is missing from ``args`` or is negative.
    """
    valid_args = _require_fields(args, ["variance"], "fixed_variance")
    variance = float(valid_args["variance"])
    if variance < 0.0:
        raise ValueError(f"'variance' must be non-negative, got {variance}")
    std = torch.as_tensor(variance, device=mu.device, dtype=mu.dtype).sqrt()
    return torch.normal(mu, std.expand_as(mu))


def scaled_variance(
    mu: torch.Tensor, sigma: torch.Tensor, args: Optional[Dict[str, Any]]
) -> torch.Tensor:
    """
    Sample from a Gaussian distribution with predicted standard deviation scaled
    by ``scale_factor``.

    Parameters
    ----------
    mu : torch.Tensor
        Predicted mean tensor.
    sigma : torch.Tensor
        Predicted standard deviation tensor.
    args : dict
        Noise configuration dictionary containing ``"scale_factor"``.

    Returns
    -------
    torch.Tensor
        Sampled tensor of the same shape, device, and dtype as ``mu``.

    Raises
    ------
    ValueError
        If ``scale_factor`` is missing or negative.
    """
    valid_args = _require_fields(args, ["scale_factor"], "scaled_variance")
    scale_factor = float(valid_args["scale_factor"])
    if scale_factor < 0.0:
        raise ValueError(f"'scale_factor' must be non-negative, got {scale_factor}")
    return torch.normal(mu, sigma * scale_factor)


def variance_by_dimension_mean(
    mu: torch.Tensor, sigma: torch.Tensor, args: Optional[Dict[str, Any]]
) -> torch.Tensor:
    """
    Sample from a Gaussian distribution using per-dimension mean variances loaded
    from a ``.npy`` file.

    Parameters
    ----------
    mu : torch.Tensor
        Predicted mean tensor.
    sigma : torch.Tensor
        Predicted standard deviation tensor.
    args : dict
        Noise configuration dictionary containing ``"mu_data_file"`` and optional
        ``"scale_factor"``.

    Returns
    -------
    torch.Tensor
        Sampled tensor of the same shape, device, and dtype as ``mu``.

    Raises
    ------
    ValueError
        If ``"mu_data_file"`` is missing, the file is missing, ``scale_factor``
        is negative, or its shape does not match ``mu.shape[-1]``.
    """
    valid_args = _require_fields(
        args, ["mu_data_file"], "variance_by_dimension_mean"
    )
    mu_data_file = valid_args["mu_data_file"]
    scale_factor = float(valid_args.get("scale_factor", 1.0))
    if scale_factor < 0.0:
        raise ValueError(f"'scale_factor' must be non-negative, got {scale_factor}")

    mu_data = _load_npy_cached(mu_data_file, label="Mu data")
    if mu_data.shape[0] != mu.shape[-1]:
        raise ValueError(
            f"Mu data shape {mu_data.shape} does not match model output shape {mu.shape}"
        )
    if scale_factor == 0.0:
        return mu

    mu_scaled = np.clip(mu_data * scale_factor, a_min=0.0, a_max=None)
    sig = torch.sqrt(
        torch.from_numpy(mu_scaled.copy()).to(device=mu.device, dtype=mu.dtype)
    )

    return torch.normal(mu, sig.expand_as(mu))


def variance_by_dimension_sample(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    args: Optional[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    torch_rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Sample from a Gaussian distribution using per-dimension variances drawn from a
    normal distribution parameterized by ``mu_data_file`` (mean variance) and
    ``var_data_file`` (variance of the per-dimension variance).

    Parameters
    ----------
    mu : torch.Tensor
        Predicted mean tensor.
    sigma : torch.Tensor
        Predicted standard deviation tensor.
    args : dict
        Noise configuration dictionary containing ``"mu_data_file"``,
        ``"var_data_file"``, and optional ``"scale_factor"`` / ``"seed"``.
    rng : np.random.Generator, optional
        Optional persistent NumPy random generator for drawing per-dimension
        variances across rollout steps.
    torch_rng : torch.Generator, optional
        Optional persistent PyTorch random generator for drawing Gaussian noise.

    Returns
    -------
    torch.Tensor
        Sampled tensor of the same shape, device, and dtype as ``mu``.

    Raises
    ------
    ValueError
        If required keys or files are missing, ``scale_factor`` is negative, or
        array shapes do not match ``mu.shape[-1]``.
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

    if mu_data.shape[0] != mu.shape[-1]:
        raise ValueError(
            f"Mu data shape {mu_data.shape} does not match model output shape {mu.shape}"
        )
    if scale_factor == 0.0:
        return mu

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
            device=mu.device, dtype=mu.dtype
        )
    )

    if torch_rng is not None:
        return torch.normal(mu, sig.expand_as(mu), generator=torch_rng)
    return torch.normal(mu, sig.expand_as(mu))


_REGISTRY = {
    "fixed_variance": fixed_variance,
    "scaled_variance": scaled_variance,
    "variance_by_dimension_mean": variance_by_dimension_mean,
    "variance_by_dimension_sample": variance_by_dimension_sample,
}


class ModifiedGaussianLikelihood(GaussianLikelihood):
    """
    Gaussian likelihood extending :class:`darts.utils.likelihood_models.GaussianLikelihood`
    with configurable inference-time noise sampling strategies (``fixed_variance``,
    ``scaled_variance``, ``variance_by_dimension_mean``, ``variance_by_dimension_sample``).

    Parameters
    ----------
    prior_mu : float or torch.Tensor, optional
        Prior mean for the Gaussian distribution.
    prior_sigma : float or torch.Tensor, optional
        Prior standard deviation for the Gaussian distribution.
    prior_strength : float, default 1.0
        Strength of the prior distribution.
    beta_nll : float, default 0.0
        Beta parameter for NLL loss.
    args : dict, optional
        Configuration dictionary containing an optional ``"noise"`` dictionary
        ``{'type': '<name>', 'args': {...}}``.
    **kwargs
        Additional arguments forwarded to :class:`GaussianLikelihood`.
    """

    _IDENTIFIER = "ModifiedGaussian"

    def __init__(
        self,
        prior_mu=None,
        prior_sigma=None,
        prior_strength: float = 1.0,
        beta_nll: float = 0.0,
        args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(
            prior_mu=prior_mu,
            prior_sigma=prior_sigma,
            prior_strength=prior_strength,
            beta_nll=beta_nll,
        )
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

    def sample(
        self,
        model_output: torch.Tensor,
        noise_type: Union[str, None] = None,
        noise_args: Union[Dict[str, Union[str, float, int]], None] = None,
    ) -> torch.Tensor:
        """
        Sample a prediction from the predicted Gaussian distribution parameters.

        Parameters
        ----------
        model_output : torch.Tensor
            Raw model output tensor of shape ``(batch_size, n_timesteps, n_components, 2)``.
        noise_type : str, optional
            Optional inference noise strategy name in ``_REGISTRY``. If ``None``,
            defaults to ``self.noise_type`` configured via ``args['noise']['type']``.
            If both are ``None``, samples from ``Normal(mu, sigma)``.
        noise_args : dict, optional
            Arguments forwarded to the selected noise sampling function. Defaults to
            ``self.noise_args`` configured via ``args['noise']['args']``.

        Returns
        -------
        torch.Tensor
            Sampled prediction tensor of shape ``(batch_size, n_timesteps, n_components)``.
        """
        effective_noise_type = noise_type if noise_type is not None else self.noise_type
        effective_noise_args = noise_args if noise_args is not None else self.noise_args

        mu, sigma = self._params_from_output(model_output)
        if effective_noise_type is None:
            return torch.normal(mu, sigma)
        if effective_noise_type not in _REGISTRY:
            raise ValueError(
                f"Unknown noise_type '{effective_noise_type}'. Available: {list(_REGISTRY.keys())}"
            )
        if effective_noise_type == "variance_by_dimension_sample":
            np_rng, torch_rng = self._get_rngs(
                effective_noise_args, model_output.device
            )
            return variance_by_dimension_sample(
                mu,
                sigma,
                effective_noise_args,
                rng=np_rng,
                torch_rng=torch_rng,
            )
        return _REGISTRY[effective_noise_type](mu, sigma, effective_noise_args)
