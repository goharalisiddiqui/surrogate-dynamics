import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from ase.data import covalent_radii
from darts.utils.likelihood_models import QuantileRegression
from torch.nn.functional import pairwise_distance

from collective_encoder.common.config_check import validate_required_fields


def _sample_quantiles(
    quantiles: List[float],
    model_output: torch.Tensor,
    probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Inverse CDF linear interpolation sampling over predicted quantiles.

    Parameters
    ----------
    quantiles : list of float
        Quantile levels.
    model_output : torch.Tensor
        Model output tensor of shape ``(batch_size, n_timesteps, n_components, n_quantiles)``.
    probs : torch.Tensor, optional
        Sampling probabilities in ``[0, 1]``. If ``None``, drawn uniformly at random.

    Returns
    -------
    torch.Tensor
        Sampled tensor of shape ``(batch_size, n_timesteps, n_components)``.
    """
    device = model_output.device
    num_samples, n_timesteps, n_components, n_quantiles = model_output.shape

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
    """
    validate_required_fields(args or {}, ["variance"])
    variance = float(args["variance"])
    std = torch.as_tensor(
        variance, device=model_output.device, dtype=model_output.dtype
    ).sqrt()
    if args.get("use_median", False):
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
    """
    validate_required_fields(args or {}, ["scale_factor"])
    scale_factor = float(args["scale_factor"])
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
    Add dimension-wise Gaussian noise parameterized by mean variances from a .npy file.
    """
    validate_required_fields(args or {}, ["mu_data_file"])
    mu_data_file = args["mu_data_file"]
    scale_factor = float(args.get("scale_factor", 1.0))
    try:
        mu_data = np.load(mu_data_file)
    except FileNotFoundError:
        raise ValueError(f"Mu data file not found at {mu_data_file}")
    if mu_data.shape[0] != model_output.shape[2]:
        raise ValueError(
            f"Mu data shape {mu_data.shape} does not match model components {model_output.shape[2]}"
        )
    mu_data = np.clip(mu_data * scale_factor, a_min=1e-6, a_max=None)
    sig = torch.sqrt(
        torch.from_numpy(mu_data).to(
            device=model_output.device, dtype=model_output.dtype
        )
    )
    if args.get("use_median", False):
        med_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        base = model_output[..., med_idx]
    else:
        base = _sample_quantiles(quantiles, model_output)
    return torch.normal(base, sig)


def variance_by_dimension_sample(
    quantiles: List[float],
    model_output: torch.Tensor,
    args: Optional[Dict[str, Any]],
) -> torch.Tensor:
    """
    Add dimension-wise Gaussian noise parameterized by mu and var .npy files.
    """
    validate_required_fields(args or {}, ["mu_data_file", "var_data_file"])
    mu_data_file = args["mu_data_file"]
    var_data_file = args["var_data_file"]
    scale_factor = float(args.get("scale_factor", 1.0))
    try:
        mu_data = np.load(mu_data_file)
        var_data = np.load(var_data_file)
    except FileNotFoundError as e:
        raise ValueError(f"Data file not found: {e.filename}")
    if var_data.shape != mu_data.shape:
        raise ValueError(
            f"Variance data shape {var_data.shape} does not match mu data shape {mu_data.shape}"
        )
    if mu_data.shape[0] != model_output.shape[2]:
        raise ValueError(
            f"Mu data shape {mu_data.shape} does not match model components {model_output.shape[2]}"
        )
    var = np.clip(
        np.random.normal(mu_data, var_data) * scale_factor,
        a_min=1e-6,
        a_max=None,
    )
    sig = torch.sqrt(
        torch.from_numpy(var).to(device=model_output.device, dtype=model_output.dtype)
    )
    if args.get("use_median", False):
        med_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        base = model_output[..., med_idx]
    else:
        base = _sample_quantiles(quantiles, model_output)
    return torch.normal(base, sig)


_REGISTRY = {
    "fixed_variance": fixed_variance,
    "scaled_variance": scaled_variance,
    "scaled_spread": scaled_spread,
    "variance_by_dimension_mean": variance_by_dimension_mean,
    "variance_by_dimension_sample": variance_by_dimension_sample,
}


class ModifiedQuantileRegression(QuantileRegression):
    _IDENTIFIER = "ModifiedQuantile"

    def __init__(
        self,
        quantiles: Optional[list[float]] = None,
        enc_ckpt: Optional[str] = None,
        elems: Optional[list[int]] = None,
        bond_connections: Optional[list[tuple[int, int]]] = None,
        args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """
        The "likelihood" corresponding to quantile regression modified to add additional loss
        and configurable noise sampling strategies.

        Parameters
        ----------
        quantiles : list of float, optional
            List of quantiles centered around ``q = 0.5``.
        enc_ckpt : str, optional
            Optional path to an encoder checkpoint for coordinate-space loss terms.
        elems : list of int, optional
            Atomic numbers of the system atoms (required when ``enc_ckpt`` is provided).
        bond_connections : list of tuple of (int, int), optional
            Bonded atom index pairs (required when ``enc_ckpt`` is provided).
        args : dict, optional
            Configuration dictionary containing an optional ``"noise"`` dictionary
            ``{'type': '<name>', 'args': {...}}``.
        **kwargs
            Additional keyword arguments.
        """
        if enc_ckpt is not None and elems is None:
            raise ValueError("elems must be provided if enc_ckpt is provided")
        if enc_ckpt is not None and bond_connections is None:
            raise ValueError(
                "bond_connections must be provided if enc_ckpt is provided")

        super().__init__(quantiles)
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

        self.encoder = None
        self.enc_ckpt = enc_ckpt
        elements = elems
        if elements is not None:
            cov_radii = [covalent_radii[el] for el in elements]
            cov_radii = torch.tensor(cov_radii).float()
            cov_radii = cov_radii.unsqueeze(0)
            cd_t = cov_radii.transpose(0, 1)
            cov_mat = cov_radii.unsqueeze(0) + cd_t.unsqueeze(1)
            self.cov_mat = cov_mat.squeeze(1)
        else:
            self.cov_mat = None
        self.bond_indices = bond_connections

    def load_encoder(self, enc_ckpt: str):
        encoder_id = os.path.basename(enc_ckpt).split("_")[0]
        if encoder_id == "EDVAE":
            from nets.edvae_net import EDVAE as enc_model
        elif encoder_id == "EDVAEGAN":
            from nets.edvae_gan_net import EDVAEGAN as enc_model
        else:
            raise ValueError(f"Unknown encoder model: {encoder_id}")
        self.encoder = enc_model.load_from_checkpoint(enc_ckpt)
        self.encoder.eval()

    def compute_bondlength_deviation_loss(self, model_output: torch.Tensor):
        bonded_indices = self.bond_indices
        
        if True:
            weights = torch.min((1 - self.quantiles_tensor), self.quantiles_tensor)
            weights = weights / weights.sum()
            model_output = torch.sum(model_output * weights, dim=-1)
        else:
            model_output = self.sample(model_output)
            
        # print(f"Model Output Weighted Avg: {model_output_weighted_avg.shape}")
        
        # print(f"Model Output Example: {model_output[0, 0, 0]}")
        # print(f"Model Output weighted Example: {model_output_weighted_avg[0, 0, 0]}")
        # exit()
        if self.encoder is not None:
            # Get the coordinates from the latent space of the encoder
            if self.encoder.device != model_output.device:
                model_output = model_output.to(self.encoder.device)
            if self.cov_mat.device != model_output.device:
                self.cov_mat = self.cov_mat.to(model_output.device)
            coordinates = self.encoder.decode_latent(
                model_output.view(-1, model_output.shape[-1]), keeptensor=True)
        else:
            coordinates = model_output.view(model_output.shape[0], model_output.shape[1], -1, 3)
        # print(f"Coordinates shape: {coordinates.shape}")
        # print(f"Coordinates: {coordinates}")
        
        # Reshape the coordinates to get the flattened coordinates to be used in the pairwise distance
        n_atoms = coordinates.shape[-2]
        flattened_instances = coordinates.reshape(-1, n_atoms, 3)
        n_instances = flattened_instances.shape[0]
        flattened_coordinates = flattened_instances.reshape(-1, 3)
        # print(f"natoms: {n_atoms}")
        # print(f"flattened_instances: {flattened_instances.shape}")
        # print(f"n_instances: {n_instances}")
        # print(f"flattened_coordinates: {flattened_coordinates.shape}")
        
        # print(f"Flattened Coordinates: {flattened_coordinates.shape}")
        # print(f"Number of Instances: {n_instances}")
        # print(f"Number of Atoms: {n_atoms}")
        for bond in bonded_indices:
            if bond[0] >= n_atoms or bond[1] >= n_atoms:
                raise ValueError(
                    f"Invalid bond indices: {bond} for {n_atoms} atoms")
        

        # Mask the non-bonded atoms
        mask1 = torch.zeros(len(bonded_indices), device=model_output.device)
        mask2 = torch.zeros(len(bonded_indices), device=model_output.device)
        cov_distances = torch.zeros(
            len(bonded_indices), device=model_output.device)

        for ind, (i, j) in enumerate(bonded_indices):
            mask1[ind] = i
            mask2[ind] = j
            cov_distances[ind] = self.cov_mat[i, j]
        # print(f"cov_distances shape: {cov_distances.shape}")
        # print(f"cov_distances: {cov_distances}")
        mask1 = mask1.repeat(n_instances)
        mask2 = mask2.repeat(n_instances)
        cov_distances = cov_distances.repeat(n_instances)
        set1 = flattened_coordinates[mask1.long()]
        set2 = flattened_coordinates[mask2.long()]

        # print(f"Set1: {set1.shape}")
        # print(f"Set2: {set2.shape}")

        # Calculate the pairwise distance between the bonded atoms
        dist = pairwise_distance(set1, set2)
        # print(f"Distance shape: {dist.shape}")
        # exit()


        deviation = (dist - cov_distances) ** 2
        # print(f"Deviation: {deviation[:len(bonded_indices)]}")
        # print(f"cov_distances: {cov_distances[:len(bonded_indices)]}")
        # exit()
        
        # print(f"\nDeviation: {deviation.mean()}")
        return deviation.mean()
    
    def compute_steric_loss(self, model_output: torch.Tensor):
        if True:
            weights = torch.min((1 - self.quantiles_tensor), self.quantiles_tensor)
            weights = weights / weights.sum()
            model_output = torch.sum(model_output * weights, dim=-1)
        else:
            model_output = self.sample(model_output)
            
        if self.encoder is not None:
            # Get the coordinates from the latent space of the encoder
            if self.encoder.device != model_output.device:
                model_output = model_output.to(self.encoder.device)
            if self.cov_mat.device != model_output.device:
                self.cov_mat = self.cov_mat.to(model_output.device)
            coordinates = self.encoder.decode_latent(
                model_output.view(-1, model_output.shape[-1]), keeptensor=True)
        else:
            coordinates = model_output.view(model_output.shape[0], model_output.shape[1], -1, 3)
        # print(f"Coordinates: {coordinates}")
        
        # Reshape the coordinates to get the flattened coordinates to be used in the pairwise distance
        n_atoms = coordinates.shape[-2]
        flattened_instances = coordinates.reshape(-1, n_atoms, 3)
        n_instances = flattened_instances.shape[0]
        flattened_coordinates = flattened_instances.reshape(-1, 3)
        # print(f"natoms: {n_atoms}")
        # print(f"flattened_instances: {flattened_instances.shape}")
        # print(f"n_instances: {n_instances}")
        # print(f"flattened_coordinates: {flattened_coordinates.shape}")
        
        # print(f"Flattened Coordinates: {flattened_coordinates.shape}")
        # print(f"Number of Instances: {n_instances}")
        # print(f"Number of Atoms: {n_atoms}")

        n_pairs = n_atoms * (n_atoms - 1)
        mask1 = torch.zeros(n_pairs, device=model_output.device)
        mask2 = torch.zeros(n_pairs, device=model_output.device)
        cov_distances = torch.zeros(
            n_pairs, device=model_output.device)

        # for ind, (i, j) in enumerate(bonded_indices):
        ind = 0
        for i in range(n_atoms):
            for j in range(n_atoms):
                if i == j:
                    continue
                mask1[ind] = i
                mask2[ind] = j
                cov_distances[ind] = self.cov_mat[i, j]
                ind += 1
        mask1 = mask1.repeat(n_instances)
        mask2 = mask2.repeat(n_instances)
        cov_distances = cov_distances.repeat(n_instances)
        set1 = flattened_coordinates[mask1.long()]
        set2 = flattened_coordinates[mask2.long()]

        # print(f"Set1: {set1.shape}")
        # print(f"Set2: {set2.shape}")

        # Calculate the pairwise distance between the bonded atoms
        dist = pairwise_distance(set1, set2)

        steric_mask = torch.where(dist > 0.7 * cov_distances, torch.zeros_like(dist), torch.ones_like(dist))
        
        strain = (dist - cov_distances) ** 2 * steric_mask
        # print(f"Deviation: {deviation[:len(bonded_indices)]}")
        # print(f"cov_distances: {cov_distances[:len(bonded_indices)]}")
        # exit()
        
        # print(f"\nDeviation: {deviation.mean()}")
        return strain.mean()

    def compute_loss(
        self,
        model_output: torch.Tensor,
        target: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ):
        """
        We are re-defining a custom loss (which is not a likelihood loss) compared to Likelihood

        Parameters
        ----------
        model_output
            must be of shape (batch_size, n_timesteps, n_target_variables, n_quantiles)
        target
            must be of shape (n_samples, n_timesteps, n_target_variables)
        sample_weight
            must be of shape (n_samples, n_timesteps, n_target_variables)
        """
        if self.encoder is None and self.enc_ckpt is not None:
            # Dirty fix because log_hyperparameters of PL fails if we do this in __init__
            self.load_encoder(self.enc_ckpt)

        dim_q = 3
        device = model_output.device

        # test if torch model forward produces correct output and store quantiles tensor
        if self.first:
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

        losses = losses.mean()
        
        ## Bond deviation loss 
        # print(f"Model Output: {model_output.shape}")
        # print(f"Model Output eg: {model_output[0, 0, 0]}")
        # print(f"Model Output eg: {model_output[0, 0, 0] * self.quantiles_tensor}")
        # print(f"Model Output eg: {model_output[0, 0, 0] * (self.quantiles_tensor - 1)}")
        # print(f"Model Output eg: {torch.min((1 - self.quantiles_tensor), self.quantiles_tensor)}")
        # exit()
        
        meta = {}
        meta["loss_likelihood"] = losses
        
        # loss_steric = self.compute_steric_loss(model_output) * 1000.0
        # meta["loss_steric"] = loss_steric
        # losses = losses + loss_steric
        
        # loss_deviation = self.compute_bondlength_deviation_loss(model_output) * 1000.0
        # meta["loss_deviation"] = loss_deviation
        # losses = losses + loss_deviation * 100.0

        return losses, meta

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
            return super().sample(model_output)

        if effective_noise_type not in _REGISTRY:
            raise ValueError(
                f"Unknown noise_type '{effective_noise_type}' for ModifiedQuantile. "
                f"Available: {list(_REGISTRY.keys())}"
            )
        return _REGISTRY[effective_noise_type](
            self.quantiles, model_output, effective_noise_args
        )

