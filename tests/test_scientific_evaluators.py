"""Unit tests for scientific evaluator, topology, likelihood, and utility fixes."""

import importlib
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from surrogate_dynamics.likelihoods.modified_gaussian import (
    ModifiedGaussianLikelihood,
)
from surrogate_dynamics.likelihoods.modified_gaussian import (
    variance_by_dimension_sample as gauss_var_sample,
)
from surrogate_dynamics.likelihoods.modified_quantile import (
    ModifiedQuantileRegression,
    _sample_quantiles,
)
from surrogate_dynamics.testplotters.md_energy import InternalEnergyPlotter
from surrogate_dynamics.testplotters.msm import MSMPlotter
from surrogate_dynamics.testplotters.transfer_operator import TransferOperatorPlotter
from surrogate_dynamics.topology_utils import deduplicate_symmetric_columns
from surrogate_dynamics.utils import calculate_transfer_matrix, periodic_average


@pytest.mark.unit
def test_internal_energy_plotter_deduplicates_bidirectional_terms() -> None:
    """InternalEnergyPlotter counts each unique physical bond/angle/torsion exactly once."""
    # Ensure module imports without requiring OpenMM at import time
    mod = importlib.import_module("surrogate_dynamics.testplotters.md_energy")
    assert mod.InternalEnergyPlotter is InternalEnergyPlotter

    # Simulate bidirectional duplicate pairs: (0,1)/(1,0), (0,1,2)/(2,1,0), (0,1,2,3)/(3,2,1,0)
    plotter = InternalEnergyPlotter.__new__(InternalEnergyPlotter)
    plotter.distance_unit = "nm"
    plotter._bond_cols = [0]
    plotter._angle_cols = [0]
    plotter._torsion_cols = [0]
    plotter.bond_r0 = np.array([1.5], dtype=np.float64)
    plotter.bond_k = np.array([100.0], dtype=np.float64)
    plotter.angle_theta0 = np.array([1.8], dtype=np.float64)
    plotter.angle_k = np.array([50.0], dtype=np.float64)
    plotter.torsion_terms = [[(2, 0.0, 10.0)]]

    # 2 frames, 2 identical bidirectional columns per coordinate
    phi = np.array([[0.5, 0.5], [1.0, 1.0]])
    decoded = {
        "bond_dist": np.array([[1.6, 1.6], [1.4, 1.4]]),
        "angle": np.array([[1.9, 1.9], [1.7, 1.7]]),
        "dihedral_cos": np.cos(phi),
        "dihedral_sin": np.sin(phi),
    }

    eb = plotter.calculate_bond_energies(decoded)
    ea = plotter.calculate_angle_energies(decoded)
    et = plotter.calculate_dihedral_energies(decoded)

    # Exact 1x harmonic bond energy: 0.5 * k * (r - r0)^2 = 0.5 * 100 * 0.1^2 = 0.5
    np.testing.assert_allclose(eb, np.array([0.5, 0.5]), atol=1e-12)
    # Exact 1x harmonic angle energy: 0.5 * 50 * 0.1^2 = 0.25
    np.testing.assert_allclose(ea, np.array([0.25, 0.25]), atol=1e-12)
    # Exact 1x torsion energy: k * (1 + cos(n * phi - phase))
    expected_et = 10.0 * (1.0 + np.cos(2.0 * np.array([0.5, 1.0])))
    np.testing.assert_allclose(et, expected_et, atol=1e-12)


@pytest.mark.unit
def test_msm_plotter_recall_denominator_and_periodic_boundary(tmp_path: Path) -> None:
    """MSMPlotter uses n_minima_compare as recall denominator and wraps periodic boundaries."""
    rng = np.random.default_rng(7)
    # Cluster right across the -pi / +pi branch cut near (pi, 0)
    x = np.mod(np.pi + rng.normal(0.0, 0.12, size=200) + np.pi, 2.0 * np.pi) - np.pi
    y = rng.normal(0.0, 0.12, size=200)

    ref_minima = np.array([
        [np.pi - 0.01, 0.0],
        [0.0, 0.0],
        [-1.5, 1.5],
    ])
    plotter = MSMPlotter(
        args={
            "periodic": True,
            "kde_sigma": 0.25,
            "kde_bin_x": 30,
            "kde_bin_y": 30,
            "n_BFGS_runs": 20,
            "minima_tolerance": 0.35,
            "reference_minima": ref_minima,
            "n_minima_compare": 3,
            "random_seed": 42,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    plotter._run_msm_for_pair(x, y)

    # Only 1 of the 3 reference minima exists in the data -> recall must be 1/3, NOT 1.0!
    metrics = plotter.get_metrics()
    assert metrics["n_minima_matched"] == 1
    assert np.isclose(metrics["minima_recall"], 1.0 / 3.0, atol=1e-6)


@pytest.mark.unit
def test_transfer_operator_centering_unstable_and_3d_boundaries(tmp_path: Path) -> None:
    """TransferOperatorPlotter preserves physical modes under centering and flags |lambda| > 1."""
    # Exact 1-D AR(1) decaying process: x_{t+1} = 0.8 * x_t
    t = np.arange(50, dtype=np.float64)
    traj_2d = np.column_stack([0.8**t, 0.5**t]) + np.array([5.0, -3.0])

    plotter = TransferOperatorPlotter(
        args={"lag": 1, "center_data": True, "skip_stationary_mode": True},
        run_dir=str(tmp_path),
        verbose=False,
    )
    centered = plotter._prepare_trajectory(traj_2d)
    evals, _, its = plotter._estimate_spectrum(centered, lag=1)
    # Mean-centered data has leading eigenvalue ~0.8, NOT stationary 1.0 -> must NOT be skipped!
    assert len(its) == 2
    assert np.isfinite(its[0])
    assert np.isclose(its[0], -1.0 / np.log(abs(evals[0])), rtol=1e-4)

    # Unstable growing trajectory (|lambda| = 1.2 > 1) -> its must be NaN, not 1e12
    unstable = np.column_stack([1.2**t, 0.5**t])
    plotter_u = TransferOperatorPlotter(
        args={"lag": 1, "center_data": False, "skip_stationary_mode": False},
        run_dir=str(tmp_path),
        verbose=False,
    )
    _, _, its_u = plotter_u._estimate_spectrum(unstable, lag=1)
    assert np.isnan(its_u[0])

    # Invalid lag raises ValueError
    with pytest.raises(ValueError, match="positive integer"):
        plotter._estimate_spectrum(centered, lag=0)

    # 3-D sequences should not stitch across sequence boundaries
    seq_a = np.column_stack([np.ones(10), np.zeros(10)])
    seq_b = np.column_stack([np.zeros(10), np.ones(10)])
    traj_3d = np.stack([seq_a, seq_b], axis=0)
    K = calculate_transfer_matrix(traj_3d, lag=1)
    np.testing.assert_allclose(K, np.eye(2), atol=1e-10)


@pytest.mark.unit
def test_variance_by_dimension_sample_uses_sqrt_scale_and_quantile_contracts(tmp_path: Path) -> None:
    """variance_by_dimension_sample passes sqrt(var_data) as scale and compute_loss returns scalar Tensor."""
    mu_file = tmp_path / "mu.npy"
    var_file = tmp_path / "var.npy"
    mu_vals = np.array([0.04, 0.09])
    var_vals = np.array([0.0001, 0.0004])
    np.save(mu_file, mu_vals)
    np.save(var_file, var_vals)

    captured_scale = {}

    def _fake_normal(loc, scale, *a, **kw):
        captured_scale["scale"] = np.asarray(scale)
        return np.asarray(loc, dtype=np.float64)

    mu_t = torch.zeros(2, 3, 2)
    sig_t = torch.ones(2, 3, 2)
    with patch("numpy.random.normal", side_effect=_fake_normal):
        gauss_var_sample(
            mu_t,
            sig_t,
            {"mu_data_file": str(mu_file), "var_data_file": str(var_file)},
        )
    np.testing.assert_allclose(captured_scale["scale"], np.sqrt(var_vals), atol=1e-12)

    # ModifiedQuantileRegression: n_quantiles == 1 sampling & scalar Tensor compute_loss
    q1 = _sample_quantiles([0.5], torch.full((2, 3, 4, 1), 7.5))
    assert q1.shape == (2, 3, 4)
    assert torch.allclose(q1, torch.full((2, 3, 4), 7.5))

    qr = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9])
    loss = qr.compute_loss(torch.zeros(2, 3, 4, 3), torch.ones(2, 3, 4))
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0

    # Negative variance rejected
    lg = ModifiedGaussianLikelihood(args={"noise": {"type": "fixed_variance", "args": {"variance": -0.1}}})
    with pytest.raises(ValueError, match="non-negative"):
        lg.sample(torch.zeros(2, 3, 2, 2))


@pytest.mark.unit
def test_deduplicate_symmetric_columns_with_leading_nan_and_periodic_average() -> None:
    """deduplicate_symmetric_columns handles leading NaN columns; periodic_average respects period & dim."""
    arr = np.array([
        [np.nan, 1.5, 1.5],
        [np.nan, 1.6, 1.6],
    ])
    atom_tuples = [[0, 1], [1, 2], [2, 1]]
    clean, kept, labels = deduplicate_symmetric_columns(
        arr, atom_tuples=atom_tuples, coord_prefix="Bond", deduplicate=True
    )
    assert kept == [1]
    assert clean.shape == (2, 1)
    assert "(1-2)" in labels[0]

    # Periodic average with period=360.0 and 3 dimensions
    deg_pts = np.array([
        [350.0, 175.0, 10.0],
        [10.0, -175.0, 30.0],
    ])
    avg = periodic_average(deg_pts, period=360.0)
    assert avg.shape == (3,)
    assert np.isclose(avg[0], 0.0, atol=1e-10)
    assert np.isclose(abs(avg[1]), 180.0, atol=1e-10)
    assert np.isclose(avg[2], 20.0, atol=1e-10)
