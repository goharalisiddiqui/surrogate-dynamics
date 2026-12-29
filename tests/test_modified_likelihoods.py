import numpy as np
import pytest
import torch

from surrogate_dynamics.likelihoods.modified_gaussian import ModifiedGaussianLikelihood
from surrogate_dynamics.likelihoods.modified_quantile import ModifiedQuantileRegression
from surrogate_dynamics.likelihoods.resolver import likelihood_resolver


@pytest.mark.unit
def test_modified_quantile_default_sampling():
    """Verify that default sampling without noise reproduces standard QuantileRegression sampling."""
    quantiles = [0.1, 0.5, 0.9]
    qr = ModifiedQuantileRegression(quantiles=quantiles)
    # Shape: (batch=2, time=3, components=4, quantiles=3)
    model_output = torch.zeros(2, 3, 4, 3)
    model_output[..., 0] = -1.0
    model_output[..., 1] = 0.0
    model_output[..., 2] = 1.0

    sample = qr.sample(model_output)
    assert sample.shape == (2, 3, 4)
    # Samples should fall within [-1.0, 1.0]
    assert (sample >= -1.0).all() and (sample <= 1.0).all()


@pytest.mark.unit
def test_modified_quantile_fixed_variance():
    """Test fixed_variance noise strategy in ModifiedQuantile."""
    quantiles = [0.1, 0.5, 0.9]
    args = {"noise": {"type": "fixed_variance", "args": {"variance": 0.04, "use_median": True}}}
    qr = ModifiedQuantileRegression(quantiles=quantiles, args=args)
    model_output = torch.zeros(2, 3, 4, 3)
    model_output[..., 1] = 5.0  # Median is 5.0

    torch.manual_seed(42)
    sample = qr.sample(model_output)
    assert sample.shape == (2, 3, 4)
    # Mean of sample should be around 5.0
    assert torch.isclose(sample.mean(), torch.tensor(5.0), atol=0.2)


@pytest.mark.unit
def test_modified_quantile_scaled_spread():
    """Test scaled_spread noise strategy: scale_factor=0.0 collapses to median."""
    quantiles = [0.1, 0.5, 0.9]
    args = {"noise": {"type": "scaled_spread", "args": {"scale_factor": 0.0}}}
    qr = ModifiedQuantileRegression(quantiles=quantiles, args=args)
    model_output = torch.zeros(2, 3, 4, 3)
    model_output[..., 0] = -2.0
    model_output[..., 1] = 3.5  # Median
    model_output[..., 2] = 8.0

    sample = qr.sample(model_output)
    assert sample.shape == (2, 3, 4)
    # When scale_factor is 0.0, output collapses to median
    assert torch.allclose(sample, torch.full((2, 3, 4), 3.5), atol=1e-5)


@pytest.mark.unit
def test_modified_quantile_variance_by_dimension(tmp_path):
    """Test variance_by_dimension_mean and sample."""
    quantiles = [0.1, 0.5, 0.9]
    mu_file = tmp_path / "mu.npy"
    var_file = tmp_path / "var.npy"
    np.save(mu_file, np.array([0.01, 0.04, 0.09, 0.16]))
    np.save(var_file, np.array([0.001, 0.002, 0.003, 0.004]))

    # Mean
    args_mean = {
        "noise": {
            "type": "variance_by_dimension_mean",
            "args": {"mu_data_file": str(mu_file), "scale_factor": 1.0, "use_median": True},
        }
    }
    qr_mean = ModifiedQuantileRegression(quantiles=quantiles, args=args_mean)
    model_output = torch.zeros(2, 3, 4, 3)
    sample_mean = qr_mean.sample(model_output)
    assert sample_mean.shape == (2, 3, 4)

    # Sample
    args_sample = {
        "noise": {
            "type": "variance_by_dimension_sample",
            "args": {
                "mu_data_file": str(mu_file),
                "var_data_file": str(var_file),
                "scale_factor": 1.0,
                "use_median": True,
            },
        }
    }
    qr_sample = ModifiedQuantileRegression(quantiles=quantiles, args=args_sample)
    sample_s = qr_sample.sample(model_output)
    assert sample_s.shape == (2, 3, 4)


@pytest.mark.unit
def test_likelihood_resolver_passes_args():
    """Verify likelihood_resolver passes likelihood_args as args to modified likelihoods."""
    # ModifiedQuantile
    lq = likelihood_resolver(
        "ModifiedQuantile",
        likelihood_args={
            "quantiles": [0.1, 0.5, 0.9],
            "noise": {
                "type": "scaled_spread",
                "args": {"scale_factor": 1.5},
            },
        },
    )
    assert isinstance(lq, ModifiedQuantileRegression)
    assert lq.noise_type == "scaled_spread"
    assert lq.noise_args == {"scale_factor": 1.5}
    assert lq.quantiles == [0.1, 0.5, 0.9]

    # ModifiedGaussian
    lg = likelihood_resolver(
        "ModifiedGaussian",
        likelihood_args={
            "noise": {
                "type": "fixed_variance",
                "args": {"variance": 0.1},
            },
        },
    )
    assert isinstance(lg, ModifiedGaussianLikelihood)
    assert lg.noise_type == "fixed_variance"
    assert lg.noise_args == {"variance": 0.1}

    # Unknown noise type raises ValueError on sample
    with pytest.raises(ValueError, match="Unknown noise_type 'unknown_noise'"):
        bad_lq = likelihood_resolver(
            "ModifiedQuantile",
            likelihood_args={"noise": {"type": "unknown_noise", "args": {}}},
        )
        bad_lq.sample(torch.zeros(2, 3, 4, 3))
