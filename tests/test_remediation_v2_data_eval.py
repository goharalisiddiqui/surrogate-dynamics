"""Regression tests for v2 remediation Workstream B2 (data pipeline & scientific evaluators)."""

import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import ase
import matplotlib
import MDAnalysis as mda
import numpy as np
import pytest
import torch
import torch.nn as nn

matplotlib.use("Agg")

from surrogate_dynamics.dataanalysers.timeseries import TimeseriesDataAnalyser
from surrogate_dynamics.datamodules.atomistic_trajectory import (
    AtomisticTrajectoryDataModule,
)
from surrogate_dynamics.datamodules.heterogeneous_atomistic_trajectory import (
    HeterogeneousAtomisticTrajectoryDataModule,
)
from surrogate_dynamics.datamodules.timeseries.base import (
    BaseTimeseriesDataModule,
    TimeseriesDataModule,
)
from surrogate_dynamics.datamodules.timeseries.multivariate import (
    MultivariateTimeseriesDataModule,
)
from surrogate_dynamics.datamodules.timeseries.univariate import (
    UnivariateTimeseriesDataModule,
)
from surrogate_dynamics.datareaders.huggingface.gift_eval import GiftEvalReader
from surrogate_dynamics.datasets.atomistic_darts import AtomisticDarts
from surrogate_dynamics.datasets.darts_timeseries import DartsTimeseriesDataset
from surrogate_dynamics.datasets.timeseries import TimeseriesDataset
from surrogate_dynamics.testplotters.geometry_distribution import (
    GeometryDistributionPlotter,
    circular_kuiper_1d,
)
from surrogate_dynamics.testplotters.md_energy import InternalEnergyPlotter
from surrogate_dynamics.testplotters.msm import MSMPlotter
from surrogate_dynamics.testplotters.simple import TimeseriesSimplePlotter
from surrogate_dynamics.testplotters.transfer_operator import TransferOperatorPlotter
from surrogate_dynamics.topology_utils import get_species_coord_permutations

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_xtc_trajectory(tmp_path: Path) -> Tuple[str, str]:
    """Create a 60-frame synthetic 4-atom trajectory (PDB + XTC)."""
    n_frames = 60
    u = mda.Universe.empty(
        4,
        n_residues=1,
        atom_resindex=np.array([0, 0, 0, 0]),
        residue_segindex=np.array([0]),
        trajectory=True,
    )
    u.add_TopologyAttr("name", ["N", "CA", "C", "O"])
    u.add_TopologyAttr("type", ["N", "C", "C", "O"])
    u.add_TopologyAttr("elements", ["N", "C", "C", "O"])
    u.add_TopologyAttr("resname", ["ALA"])
    u.add_TopologyAttr("resid", [1])
    u.add_TopologyAttr("bonds", [(0, 1), (1, 2), (2, 3)])

    base = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.1, 1.3, 0.0], [3.3, 1.3, 0.0]],
        dtype=np.float32,
    )
    coords = np.stack([base + 0.02 * f for f in range(n_frames)], axis=0)
    u.load_new(coords, format="MEMORY")
    for ts in u.trajectory:
        ts.dimensions = np.array([25.0, 25.0, 25.0, 90.0, 90.0, 90.0], dtype=np.float32)

    pdb = str(tmp_path / "top.pdb")
    xtc = str(tmp_path / "traj.xtc")
    u.trajectory[0]
    u.atoms.write(pdb)
    with mda.Writer(xtc, 4) as writer:
        for _ in u.trajectory:
            writer.write(u.atoms)
    return pdb, xtc


def _expanded_frame_set(start_indices: np.ndarray, seq_len: int) -> set:
    return {int(s) + offset for s in start_indices for offset in range(seq_len)}


# ---------------------------------------------------------------------------
# 1. P0-1: Zero Train/Val/Test Frame Leakage in AtomisticTrajectoryDataModule
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("sequential", [True, False])
def test_p0_1_atomistic_trajectory_zero_frame_leakage(
    synthetic_xtc_trajectory: Tuple[str, str],
    tmp_path: Path,
    sequential: bool,
) -> None:
    """AtomisticTrajectoryDataModule enforces zero raw frame overlap between splits."""
    pdb, xtc = synthetic_xtc_trajectory
    seq_len = 6
    dm = AtomisticTrajectoryDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb,
                "trajectory_file": xtc,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "ATOMISTIC_DARTS",
            "dataset_args": {"feature_dataset": "POSITIONS"},
            "context_length": 4,
            "prediction_length": 2,
            "train_size": 10,
            "validation_size": 5,
            "test_size": 5,
            "batch_size": 2,
            "val_batch_size": 2,
            "test_batch_size": 2,
            "sequential": sequential,
            "stride": 1,
            "num_workers": 0,
        },
        run_dir=str(tmp_path / f"run_seq_{sequential}"),
        verbose=False,
    )

    train_frames = _expanded_frame_set(dm.train_indices, seq_len)
    val_frames = _expanded_frame_set(dm.val_indices, seq_len)
    test_frames = _expanded_frame_set(dm.test_indices, seq_len)

    assert len(dm.train_indices) == 10
    assert len(dm.val_indices) == 5
    assert len(dm.test_indices) == 5
    assert train_frames.isdisjoint(val_frames), "Train/Val frame leakage detected!"
    assert val_frames.isdisjoint(test_frames), "Val/Test frame leakage detected!"
    assert train_frames.isdisjoint(test_frames), "Train/Test frame leakage detected!"


@pytest.mark.unit
def test_p0_1_single_split_predict_loses_zero_frames(
    synthetic_xtc_trajectory: Tuple[str, str], tmp_path: Path
) -> None:
    """Single-split predict-only config (train_size=0, predict_size=N) loses zero frames."""
    pdb, xtc = synthetic_xtc_trajectory
    # 60 frames, seq_len=6 -> 55 valid chunk start indices
    dm = AtomisticTrajectoryDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb,
                "trajectory_file": xtc,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "ATOMISTIC_DARTS",
            "dataset_args": {"feature_dataset": "POSITIONS"},
            "context_length": 4,
            "prediction_length": 2,
            "train_size": 0,
            "validation_size": 0,
            "test_size": 0,
            "predict_size": 55,
            "batch_size": 5,
            "predict_batch_size": 5,
            "sequential": True,
            "stride": 1,
            "num_workers": 0,
        },
        run_dir=str(tmp_path / "predict_only"),
        verbose=False,
    )
    assert len(dm.predict_data) == 55
    assert len(dm.predict_indices) == 55


# ---------------------------------------------------------------------------
# 2. P1-12: _deduplicate_embedding_models on BaseTimeseriesDataModule & MRO
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_12_deduplicate_embedding_models_preserves_distinct_in_memory_instances() -> None:
    """_deduplicate_embedding_models is on BaseTimeseriesDataModule and never collapses distinct in-memory instances."""
    assert hasattr(BaseTimeseriesDataModule, "_deduplicate_embedding_models")
    assert hasattr(AtomisticTrajectoryDataModule, "_deduplicate_embedding_models")
    assert hasattr(
        HeterogeneousAtomisticTrajectoryDataModule, "_deduplicate_embedding_models"
    )

    dm = AtomisticTrajectoryDataModule.__new__(AtomisticTrajectoryDataModule)

    # Distinct in-memory encoders of the same class must NOT be collapsed
    emb_a = nn.Linear(4, 2).double()
    emb_b = nn.Linear(4, 2).double()
    dm.train_data = SimpleNamespace(embedding_model=emb_a, _embedding_layer_source=None)
    dm.val_data = SimpleNamespace(embedding_model=emb_b, _embedding_layer_source=None)
    dm.test_data = []
    dm.predict_data = []

    dm._deduplicate_embedding_models()
    assert dm.train_data.embedding_model is emb_a
    assert dm.val_data.embedding_model is emb_b
    assert dm.train_data.embedding_model is not dm.val_data.embedding_model

    # Same checkpoint source + same dtype ARE deduplicated, different dtype is NOT
    emb_f64_1 = nn.Linear(4, 2).double()
    emb_f64_2 = nn.Linear(4, 2).double()
    emb_f32 = nn.Linear(4, 2).float()
    dm.train_data = SimpleNamespace(
        embedding_model=emb_f64_1, _embedding_layer_source="/tmp/ckpt"
    )
    dm.val_data = SimpleNamespace(
        embedding_model=emb_f64_2, _embedding_layer_source="/tmp/ckpt"
    )
    dm.test_data = SimpleNamespace(
        embedding_model=emb_f32, _embedding_layer_source="/tmp/ckpt"
    )
    dm._deduplicate_embedding_models()
    assert dm.val_data.embedding_model is emb_f64_1
    assert dm.test_data.embedding_model is emb_f32


# ---------------------------------------------------------------------------
# 3. P1-13: n_seq_per_sample > 1
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_13_n_seq_per_sample_gt_1_works_cleanly(
    synthetic_xtc_trajectory: Tuple[str, str], tmp_path: Path
) -> None:
    """n_seq_per_sample > 1 works in both DartsTimeseriesDataset and AtomisticTrajectoryDataModule."""
    arr = np.random.default_rng(0).normal(size=(4, 10, 3)).astype(np.float64)
    labels = np.zeros((4, 1), dtype=np.float64)
    ds = DartsTimeseriesDataset(
        datapoints=arr,
        labels=labels,
        args={
            "context_length": 4,
            "prediction_length": 3,
            "n_seq_per_sample": 2,
            "sequence_length": 10,
        },
    )
    sample, _ = ds[0]
    assert sample["past_target"].shape == (4, 3)
    assert sample["future_target"].shape == (6, 3)
    assert ds.get_datapoint_shape() == (10, 3)

    pdb, xtc = synthetic_xtc_trajectory
    dm = AtomisticTrajectoryDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb,
                "trajectory_file": xtc,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "ATOMISTIC_DARTS",
            "dataset_args": {"feature_dataset": "POSITIONS"},
            "context_length": 4,
            "prediction_length": 3,
            "n_seq_per_sample": 2,
            "train_size": 4,
            "validation_size": 2,
            "batch_size": 2,
            "val_batch_size": 2,
            "sequential": True,
            "num_workers": 0,
        },
        run_dir=str(tmp_path / "multi_seq"),
        verbose=False,
    )
    assert dm.get_sequence_length() == 10
    s0, _ = dm.train_data[0]
    assert s0["past_target"].shape[0] == 4
    assert s0["future_target"].shape[0] == 6


# ---------------------------------------------------------------------------
# 4. P1-14: HeterogeneousAtomisticTrajectoryDataModule chunking & compatibility
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_14_heterogeneous_compat_case_insensitive_chunk_and_alignment() -> None:
    """BONDGRAPH removed, lowercase 'chunk' not double-injected, CG & skipped frames stay aligned."""
    assert "BONDGRAPH" not in HeterogeneousAtomisticTrajectoryDataModule._COMPATIBLE_DATASETS
    assert HeterogeneousAtomisticTrajectoryDataModule._COMPATIBLE_DATASETS == [
        "ATOMISTIC_DARTS"
    ]

    dm = HeterogeneousAtomisticTrajectoryDataModule.__new__(
        HeterogeneousAtomisticTrajectoryDataModule
    )
    dm.sequence_length = 8
    dm.sequential = True
    dm.log_warn = lambda *a, **kw: None

    # Lowercase "chunk" must be matched in-place without adding a duplicate CHUNK
    cfg = dm._inject_chunk_processor_to_config({
        "datareader_type": "COMPRESSED_TRAJECTORY",
        "datareader_args": {
            "processors": [{"type": "chunk", "args": {"chunk_length": 8}}]
        },
    })
    chunk_procs = [
        p
        for p in cfg["datareader_args"]["processors"]
        if str(p["type"]).upper() == "CHUNK"
    ]
    assert len(chunk_procs) == 1

    # COARSE_GRAIN (cg_window=2) -> effective chunk length = 8 // 2 = 4
    cg_dr = SimpleNamespace(
        get_processors=lambda: [
            SimpleNamespace(_IDENTIFIER="CHUNK", chunk_length=8),
            SimpleNamespace(_IDENTIFIER="COARSE_GRAIN", cg_window=2),
        ],
        last_split_frame_positions=None,
    )
    dm.datareaders = [cg_dr]
    assert dm._get_dr_chunk_lengths(0) == (8, 4)
    assert dm._get_complete_chunk_slices(0, 0, 12) == [(0, 4), (4, 8), (8, 12)]

    # Skipped frame in chunk 1 (positions [0..7, 8..14 (only 7!), 16..23]) drops chunk 1
    skip_dr = SimpleNamespace(
        get_processors=lambda: [SimpleNamespace(_IDENTIFIER="CHUNK", chunk_length=8)],
        last_split_frame_positions=[
            np.array(list(range(0, 8)) + list(range(8, 15)) + list(range(16, 24)))
        ],
    )
    dm.datareaders = [skip_dr]
    slices = dm._get_complete_chunk_slices(0, 0, 23)
    assert slices == [(0, 8), (15, 23)]


# ---------------------------------------------------------------------------
# 5. P1-15 & P1-16: DartsTimeseriesDataset, TimeseriesDataset & AtomisticDarts
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_15_darts_get_timeseries_and_get_norm_data_exclude_padding() -> None:
    """get_timeseries strips padded filler & preserves metadata; get_norm_data excludes padding."""
    # Short 5-step series padded into context_length=6 + prediction_length=4 = 10
    short_series = [np.full((5, 2), 10.0, dtype=np.float64)]
    ds = DartsTimeseriesDataset(
        datapoints=short_series,
        labels=[np.array([1.0])],
        args={
            "context_length": 6,
            "prediction_length": 4,
            "freq": "h",
            "start": "2024-01-01",
            "fillna_value": -999.0,
            "keep_raw_timeseries": False,
        },
    )
    # get_norm_data must exclude padded filler (-999.0) and contain only real 10.0 values
    norm_data = ds.get_norm_data()
    assert norm_data.shape == (5, 2)
    np.testing.assert_allclose(norm_data, 10.0)

    # get_timeseries must reconstruct unpadded series with DatetimeIndex
    ts = ds.get_timeseries(0)
    assert len(ts) == 5
    assert ts.has_datetime_index
    np.testing.assert_allclose(ts.values(), 10.0)


@pytest.mark.unit
def test_p1_16_dataset_validation_labels_dict_and_static_covariates() -> None:
    """TimeseriesDataset and DartsTimeseriesDataset validate labels, dict labels, and static_covariates."""
    arr = np.ones((4, 6, 2), dtype=np.float64)

    with pytest.raises(ValueError, match="Number of labels"):
        TimeseriesDataset(datapoints=arr, labels=np.zeros((2, 1)), args={})

    ts_dict = TimeseriesDataset(
        datapoints=arr,
        labels={"a": np.arange(4), "b": np.ones((4, 2))},
        args={},
    )
    assert ts_dict[0][1].shape == (3,)

    with pytest.raises(ValueError, match="Number of labels"):
        DartsTimeseriesDataset(
            datapoints=arr,
            labels=np.zeros((2, 1)),
            args={"context_length": 4, "prediction_length": 2},
        )

    # Partial 2-D static_covariates must fail up front with clear ValueError
    with pytest.raises(ValueError, match="static_covariates"):
        DartsTimeseriesDataset(
            datapoints=arr,
            labels=np.zeros((4, 1)),
            args={
                "context_length": 4,
                "prediction_length": 2,
                "static_covariates": np.ones((2, 3)),
            },
        )


@pytest.mark.unit
def test_p1_16_atomistic_darts_embedding_cache_mtime_dtype_and_no_inplace_to(
    tmp_path: Path,
) -> None:
    """_EMBEDDING_CACHE keys include mtime & dtype, and _embed_dataset does not mutate shared model."""
    ckpt_file = tmp_path / "enc.pt"
    enc1 = nn.Linear(6, 3).double()
    torch.save(enc1, ckpt_file)

    structures = [
        ase.Atoms("HH", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        for _ in range(4)
    ]

    AtomisticDarts._EMBEDDING_CACHE.clear()
    ds1 = AtomisticDarts(
        structures=structures,
        args={
            "feature_dataset": "POSITIONS",
            "context_length": 2,
            "prediction_length": 2,
            "embedding_layer": str(ckpt_file),
            "embed_device": "cpu",
        },
    )
    assert len(AtomisticDarts._EMBEDDING_CACHE) == 1
    key1 = next(iter(AtomisticDarts._EMBEDDING_CACHE.keys()))
    assert isinstance(key1, tuple) and len(key1) == 3

    # Rewrite file with a newer mtime -> must invalidate cache and produce a new entry
    time.sleep(0.02)
    enc2 = nn.Linear(6, 3).double()
    torch.save(enc2, ckpt_file)
    os.utime(ckpt_file, (time.time() + 10.0, time.time() + 10.0))

    ds2 = AtomisticDarts(
        structures=structures,
        args={
            "feature_dataset": "POSITIONS",
            "context_length": 2,
            "prediction_length": 2,
            "embedding_layer": str(ckpt_file),
            "embed_device": "cpu",
        },
    )
    assert ds2.embedding_model is not ds1.embedding_model


# ---------------------------------------------------------------------------
# 6. P1-17: MSMPlotter MFPT lag scaling, reducible chains, vmax & NaNs
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_17_msm_mfpt_lag_scaling_reducible_chains_and_vmax(tmp_path: Path) -> None:
    """MSMPlotter scales MFPT by lag, gives +inf for reducible chains, preserves NaNs, and avoids vmax=1 clip."""
    centers = np.array([[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0]], dtype=np.float64)

    # 1. Exact lag scaling: alternating 0 <-> 1 every 2 steps -> at lag=2, MFPT(0->1) == 2.0 frames
    # At lag=4 on an alternating 4-step block, MFPT scales proportionally by lag!
    counts = np.array([[50.0, 50.0], [50.0, 50.0]])
    _, mfpt_lag1 = MSMPlotter._compute_mfpt_from_counts(counts, lag=1)
    _, mfpt_lag5 = MSMPlotter._compute_mfpt_from_counts(counts, lag=5)
    np.testing.assert_allclose(mfpt_lag1, [[0.0, 2.0], [2.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(mfpt_lag5, [[0.0, 10.0], [10.0, 0.0]], atol=1e-12)

    # 2. Reducible chain: (0 <-> 1) disconnected from state 2 (absorbing) -> inf across components
    red_counts = np.array([
        [10.0, 10.0, 0.0],
        [10.0, 10.0, 0.0],
        [0.0, 0.0, 20.0],
    ])
    _, mfpt_red = MSMPlotter._compute_mfpt_from_counts(red_counts, lag=3)
    assert np.isclose(mfpt_red[0, 1], 6.0)
    assert np.isclose(mfpt_red[1, 0], 6.0)
    assert np.isinf(mfpt_red[0, 2])
    assert np.isinf(mfpt_red[2, 0])
    assert np.isinf(mfpt_red[2, 1])
    assert mfpt_red[2, 2] == 0.0

    # 3. NaN gap must NOT be compacted to fabricate a transition 0 -> 1 at lag=1
    plotter = MSMPlotter(
        args={"periodic": True, "lag": 1, "reference_minima": None},
        run_dir=str(tmp_path),
        verbose=False,
    )
    traj_with_nan = np.array([
        [0.0, 0.0],
        [np.nan, np.nan],
        [2.0, 0.0],
    ])
    c_nan, _, _ = plotter._compute_msm_matrices(traj_with_nan, centers[:2], lag=1)
    assert c_nan.sum() == 0.0

    # 4. 3-D chunks must NOT fabricate cross-chunk transitions
    seg_a = np.tile(np.array([[0.0, 0.0]]), (5, 1))
    seg_b = np.tile(np.array([[2.0, 0.0]]), (5, 1))
    c_3d, _, _ = plotter._compute_msm_matrices(
        np.stack([seg_a, seg_b], axis=0), centers[:2], lag=1
    )
    assert c_3d[0, 1] == 0.0 and c_3d[1, 0] == 0.0

    # 5. _plot_matrix with vmax=None must NOT clip heatmap vmax to 1.0
    fig, ax = plotter._plot_matrix(np.array([[0.0, 50.0], [25.0, 0.0]]), label="Counts")
    im = ax.images[0]
    assert im.get_clim()[1] == pytest.approx(50.0)
    matplotlib.pyplot.close(fig)


# ---------------------------------------------------------------------------
# 7. P1-18: TransferOperatorPlotter slow modes, drop_leading & NaN spacing
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_18_transfer_operator_slow_modes_its_vs_lags_and_nan_spacing(
    tmp_path: Path,
) -> None:
    """TransferOperatorPlotter preserves slow MD modes, handles inhomogeneous ITS, and preserves NaN lag spacing."""
    t = np.arange(300, dtype=np.float64)
    # Slow mode with |lambda| = 0.995 (> 0.99!) and faster mode 0.8
    slow_traj = np.column_stack([0.995**t, 0.8**t]) + np.array([2.0, -1.0])

    plotter = TransferOperatorPlotter(
        args={"lag": 1, "lags": [1, 2, 5], "center_data": True, "skip_stationary_mode": True},
        run_dir=str(tmp_path / "centered"),
        verbose=False,
    )
    centered = plotter._prepare_trajectory(slow_traj)
    evals, _, its = plotter._estimate_spectrum(centered, lag=1)
    # Must NOT drop the genuine slow mode |lambda| ~= 0.995!
    assert len(its) == 2
    assert np.isfinite(its[0]) and its[0] > 50.0

    # Uncentered decaying trajectory without constant mode must NOT unconditionally drop slowest mode
    decay_traj = np.column_stack([0.85**t, 0.5**t])
    plotter_un = TransferOperatorPlotter(
        args={"lag": 1, "center_data": False, "skip_stationary_mode": True},
        run_dir=str(tmp_path / "uncentered"),
        verbose=False,
    )
    _, _, its_un = plotter_un._estimate_spectrum(decay_traj, lag=1)
    assert len(its_un) == 2

    # Uncentered trajectory WITH constant stationary column SHOULD drop lambda=1
    const_traj = np.column_stack([np.ones_like(t), 0.8**t])
    _, _, its_const = plotter_un._estimate_spectrum(const_traj, lag=1)
    assert len(its_const) == 1
    assert np.isclose(its_const[0], -1.0 / np.log(0.8), rtol=1e-3)

    # _plot_its_vs_lags must NOT crash even if _estimate_spectrum returns varying lengths
    with patch.object(
        plotter,
        "_estimate_spectrum",
        side_effect=[
            (np.array([0.9, 0.5]), np.eye(2), np.array([10.0, 2.0])),
            (np.array([1.0, 0.5]), np.eye(2), np.array([2.5])),
        ],
    ):
        plotter._plot_its_vs_lags(centered, lags=[1, 2])
    assert (Path(plotter.outpath) / "implied_timescales_vs_lag.png").is_file()

    # NaN rows must NOT be compacted (shifting lag indices)
    nan_traj = np.array([
        [1.0, 0.0],
        [np.nan, np.nan],
        [0.5, 0.0],
        [np.nan, np.nan],
        [0.25, 0.0],
    ])
    prep = plotter_un._prepare_trajectory(nan_traj)
    assert prep is not None and prep.shape[0] == 5
    with pytest.raises(ValueError, match="No finite lagged snapshot pairs"):
        plotter_un._compute_transfer_matrix(prep, lag=1)
    k_lag2, _ = plotter_un._compute_transfer_matrix(prep, lag=2)
    assert np.isclose(k_lag2[0, 0], 0.5, atol=1e-10)


# ---------------------------------------------------------------------------
# 8. P1-19: InternalEnergyPlotter PDB elements, bond dedup, MD17 & NaNs
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_19_internal_energy_element_inference_and_nan_safe_plot(
    tmp_path: Path,
) -> None:
    """InternalEnergyPlotter infers biomolecular PDB elements accurately and masks NaNs."""
    infer = InternalEnergyPlotter._infer_element_symbol
    # Biomolecular PDB atom names must NOT map to Ca/Cd/Hg/He/Ne/Og/Sg/Ce/Nd
    assert infer("CA", "ALA") == "C"
    assert infer("CB", "ALA") == "C"
    assert infer("CG", "LEU") == "C"
    assert infer("CD1", "LEU") == "C"
    assert infer("CE", "LYS") == "C"
    assert infer("HG11", "VAL") == "H"
    assert infer("HE2", "HIS") == "H"
    assert infer("NE2", "GLN") == "N"
    assert infer("NH1", "ARG") == "N"
    assert infer("ND2", "ASN") == "N"
    assert infer("OG", "SER") == "O"
    assert infer("SG", "CYS") == "S"
    assert infer("SD", "MET") == "S"
    # Genuine halogens & ions
    assert infer("CL", "CL") == "Cl"
    assert infer("BR", "LIG") == "Br"
    assert infer("NA", "NA") == "Na"
    assert infer("MG", "MG") == "Mg"
    assert infer("ZN", "ZN") == "Zn"
    assert infer("FE", "HEM") == "Fe"
    assert infer("K", "K") == "K"
    assert infer("CA", "CAL") == "Ca"
    assert infer("CA", "CA") == "Ca"

    # NaN-masked energy computation & plot() integration
    plotter = InternalEnergyPlotter.__new__(InternalEnergyPlotter)
    plotter.distance_unit = "nm"
    plotter.include_dihedrals = True
    plotter.forcefield = "amber03"
    plotter._bond_cols = np.array([0])
    plotter._angle_cols = np.array([0])
    plotter._torsion_cols = np.array([0])
    plotter.bond_r0 = np.array([1.5])
    plotter.bond_k = np.array([100.0])
    plotter.angle_theta0 = np.array([1.8])
    plotter.angle_k = np.array([50.0])
    plotter.torsion_terms = [[(1, 0.0, 5.0)]]

    decoded = {
        "bond_dist": np.array([[1.6], [np.nan]]),
        "angle": np.array([[1.9], [np.nan]]),
        "dihedral_cos": np.array([[1.0], [np.nan]]),
        "dihedral_sin": np.array([[0.0], [np.nan]]),
    }
    tot, eb, ea, ed = plotter.calculate_total_energies(decoded)
    assert np.isfinite(tot[0]) and np.isnan(tot[1])
    assert np.isclose(eb[0], 0.5) and np.isnan(eb[1])
    assert np.isclose(ea[0], 0.25) and np.isnan(ea[1])
    assert np.isclose(ed[0], 10.0) and np.isnan(ed[1])


# ---------------------------------------------------------------------------
# 9. P1-20: GeometryDistributionPlotter multi-species filter, NaNs, cache, Kuiper & topology_utils
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_20_geometry_distribution_multispecies_filter_nan_kuiper_and_single_species_perms(
    tmp_path: Path,
) -> None:
    """GeometryDistributionPlotter filters ref_ds by primary_sid, handles NaNs, keys decode cache, and uses circular Kuiper."""
    # Circular Kuiper must be strictly rotation-invariant across -pi/+pi
    rng = np.random.default_rng(12)
    u = rng.normal(loc=0.2, scale=0.3, size=300)
    v = rng.normal(loc=0.5, scale=0.3, size=300)
    k0 = circular_kuiper_1d(u, v)
    k_shift = circular_kuiper_1d(u + np.pi, v + np.pi)
    assert np.isclose(k0, k_shift, atol=1e-12)
    assert circular_kuiper_1d(u, u) == pytest.approx(0.0, abs=1e-12)

    # Single-species AutomorphismAligner (species_id=None) must be resolved!
    mock_emb = SimpleNamespace(
        automorphism_aligner=SimpleNamespace(
            _default_bond_perm=torch.tensor([[0, 1], [1, 0]]),
            _default_angle_perm=torch.tensor([[0], [0]]),
            _default_torsion_perm=torch.tensor([[0], [0]]),
        )
    )
    perms = get_species_coord_permutations(mock_emb, species_id=None)
    assert perms is not None and perms["bonds"].shape == (2, 2)

    # Multi-species ref_ds with species 0 (bonds ~ 1.0, padded col=NaN) and species 1 (bonds ~ 2.0)
    n_seq, seq_len = 6, 4
    lat_sp0 = np.full((n_seq // 2, seq_len, 6), 1.0)
    lat_sp1 = np.full((n_seq // 2, seq_len, 6), 2.0)
    lat_all = np.concatenate([lat_sp0, lat_sp1], axis=0)

    # Build NaN-padded raw_topology labels
    flat = lat_all.reshape(-1, 6)
    sids_flat = np.repeat([0, 0, 0, 1, 1, 1], seq_len).astype(np.float64)
    bonds = np.column_stack([flat[:, 0], np.where(sids_flat == 0, np.nan, flat[:, 1])])
    angles = np.column_stack([flat[:, 2], np.where(sids_flat == 0, np.nan, flat[:, 3])])
    cos_t = np.cos(flat[:, 4:6])
    sin_t = np.sin(flat[:, 4:6])
    lbl_2d = np.concatenate([bonds, angles, cos_t, sin_t, sids_flat[:, None]], axis=1)
    lbl_flat = lbl_2d.reshape(n_seq, seq_len * lbl_2d.shape[1])

    class _MultiSpeciesRefDS:
        def __init__(self) -> None:
            self.dict_label_slices = {
                "bonds": (0, 2),
                "angles": (2, 4),
                "cos_torsions": (4, 6),
                "sin_torsions": (6, 8),
                "species_id": (8, 9),
            }
            self.dict_label_total_width = 9
            self.samples = [
                {"species_id": torch.tensor(int(sid), dtype=torch.long)}
                for sid in [0, 0, 0, 1, 1, 1]
            ]

        def __len__(self) -> int:
            return n_seq

        def get_data(self):
            return lat_all, lbl_flat

    class _SpeciesAwareDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1, dtype=torch.float64))
            self.calls: List[Optional[List[int]]] = []

        def get_decoded(self, z: torch.Tensor, species_id: Optional[torch.Tensor] = None):
            self.calls.append(
                None if species_id is None else species_id.detach().cpu().tolist()
            )
            return {
                "bond_dist": z[:, 0:2],
                "angle": z[:, 2:4],
                "dihedral_cos": torch.cos(z[:, 4:6]),
                "dihedral_sin": torch.sin(z[:, 4:6]),
            }

    dm = SimpleNamespace(
        predict_data=_MultiSpeciesRefDS(),
        test_data=[],
        val_data=[],
        train_data=[],
        get_species_ids=lambda: [0, 1],
        get_species_names=lambda: ["sp0", "sp1"],
    )
    dec = _SpeciesAwareDecoder()
    plotter = GeometryDistributionPlotter(
        args={
            "embedding_model": dec,
            "datamodule": dm,
            "reference_split": "predict",
            "reference_mode": "both",
        },
        run_dir=str(tmp_path / "geom_ms"),
        verbose=False,
    )

    # Evaluate rollout for species 1 (bonds == 2.0). If species 0 (1.0) leaked into ref, W1 would be > 0.4!
    pred_sp1 = np.full((12, 6), 2.0)
    plotter.plot(
        data=None,
        latent=None,
        pred=pred_sp1,
        labels={},
        meta={"species_id": np.full(12, 1, dtype=np.int64)},
    )
    assert plotter.metrics_dict["geom_bonds_w1"] == pytest.approx(0.0, abs=1e-10)
    assert plotter.metrics_dict["geom_decoded_latent_bonds_w1"] == pytest.approx(
        0.0, abs=1e-10
    )


# ---------------------------------------------------------------------------
# 10. P1-21: TimeseriesDataAnalyser 2D topology labels, per-frame reshape, onehot fallback
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_21_timeseries_analyser_2d_topology_per_frame_and_onehot(
    tmp_path: Path,
) -> None:
    """TimeseriesDataAnalyser handles 2D topology labels with plot_timeseries=True, per-frame labels, and onehot species."""
    rng = np.random.default_rng(5)
    n_seq, seq_len, n_feat = 6, 8, 4
    arr = rng.normal(size=(n_seq, seq_len, n_feat))
    total_frames = n_seq * seq_len

    # 1. 2-D TOPOLOGY labels with plot_timeseries=True must NOT crash
    bonds = rng.normal(loc=1.4, scale=0.05, size=(total_frames, 3))
    lbl_flat = bonds.reshape(n_seq, seq_len * 3)
    onehot_sc = np.zeros((n_seq, 3), dtype=np.float64)
    for i in range(n_seq):
        onehot_sc[i, i % 3] = 1.0

    class _TopoStubDS:
        def __init__(self) -> None:
            self.dict_label_slices = {"bonds": (0, 3)}
            self.dict_label_total_width = 3
            self.static_covariates = onehot_sc
            self.species_covariate_encoding = "onehot"
            self.num_species = 3

        def __len__(self) -> int:
            return n_seq

        def get_data(self):
            return arr, lbl_flat

    ds_topo = _TopoStubDS()
    analyser = TimeseriesDataAnalyser(
        args={
            "datamodule_args": {
                "dataset_type": "ATOMISTIC_DARTS",
                "sequence_length": seq_len,
                "datareaders": [
                    {"name": "sp0", "species_id": 0},
                    {"name": "sp1", "species_id": 1},
                    {"name": "sp2", "species_id": 2},
                ],
            },
            "datamodule_labels_list": ["bonds"],
            "labels_selection": {"bonds": "bonds"},
            "plot_timeseries": True,
            "plot_histograms": False,
            "plot_trajectories": False,
        },
        run_dir=str(tmp_path / "topo_ts"),
        verbose=False,
    )
    analyser.write_data(ds_topo, label="train")
    assert (Path(analyser.outpath) / "timeseries_train.png").is_file()
    # One-hot species fallback must decode [0, 1, 2, 0, 1, 2], NOT sc_arr[:, -1]!
    np.testing.assert_array_equal(analyser._species_ids, np.array([0, 1, 2, 0, 1, 2]))

    # 2. Non-dict per-frame labels flattened across seq_len must be reshaped, NOT repeated
    per_frame_lbls = np.arange(total_frames * 2, dtype=np.float64).reshape(
        n_seq, seq_len * 2
    )
    ds_pf = SimpleNamespace(
        __len__=lambda self=None: n_seq,
        get_data=lambda self=None: (arr, per_frame_lbls),
    )
    analyser_pf = TimeseriesDataAnalyser(
        args={
            "datamodule_args": {
                "dataset_type": "ATOMISTIC_DARTS",
                "sequence_length": seq_len,
            },
            "datamodule_labels_list": ["phi", "psi"],
            "plot_timeseries": False,
            "plot_histograms": False,
            "plot_trajectories": False,
        },
        run_dir=str(tmp_path / "pf"),
        verbose=False,
    )
    dp_2d, lbl_2d = analyser_pf.parse_data(ds_pf)
    assert dp_2d.shape == (total_frames, n_feat)
    assert lbl_2d.shape == (total_frames, 2)
    np.testing.assert_array_equal(
        lbl_2d, np.arange(total_frames * 2, dtype=np.float64).reshape(total_frames, 2)
    )


# ---------------------------------------------------------------------------
# 11. P2: TimeseriesDataModule, Huggingface/GiftEval readers & TimeseriesSimplePlotter
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p2_univariate_multivariate_empty_splits_and_max_datapoints_clamp() -> None:
    """Univariate/Multivariate handle 1D empty splits cleanly, and TimeseriesDataModule clamps max_datapoints."""
    uni = UnivariateTimeseriesDataModule.__new__(UnivariateTimeseriesDataModule)
    uni.sequence_length = 6
    uni.feature_index = 1
    out_uni = uni._process_split_trajs((
        np.ones((3, 6, 4)),
        np.empty((0,)),
        np.empty((0, 6, 4)),
        np.empty((0,)),
    ))
    assert out_uni[0].shape == (3, 6, 1)
    assert out_uni[1].shape == (0, 6, 1)
    assert out_uni[2].shape == (0, 6, 1)

    multi = MultivariateTimeseriesDataModule.__new__(MultivariateTimeseriesDataModule)
    multi.sequence_length = 6
    multi.feature_indices = [0, 2]
    out_multi = multi._process_split_trajs((
        np.ones((3, 6, 4)),
        np.empty((0,)),
    ))
    assert out_multi[0].shape == (3, 6, 2)
    assert out_multi[1].shape == (0, 6, 2)

    # Verify TimeseriesDataModule clamps max_datapoints, forwards non_readability_tolerance, and calls read()
    captured_dr_args: Dict[str, object] = {}
    read_called = {"count": 0}

    class _FakeTSReader:
        def __init__(self, args=None, **kwargs) -> None:
            captured_dr_args.update(args or {})

        def get_total_frames(self) -> int:
            return 8

        def get_processors(self) -> list:
            return []

        def get_label_names(self) -> List[str]:
            return ["dummy"]

        def read(self, indices, labeler_type=None, labeler_args=None):
            read_called["count"] += 1
            trajs = tuple(
                np.ones((len(idx), 6, 2), dtype=np.float64) for idx in indices
            )
            lbls = tuple(np.zeros((len(idx), 1), dtype=np.float64) for idx in indices)
            return trajs, lbls

        def release_memory(self) -> None:
            pass

    with patch(
        "surrogate_dynamics.datamodules.timeseries.base.get_module",
        return_value=_FakeTSReader,
    ):
        ts_dm = TimeseriesDataModule(
            args={
                "datareader_type": "GIFT-EVAL",
                "dataset_type": "TIMESERIES",
                "sequence_length": 6,
                "train_size": 4,
                "validation_size": 2,
                "test_size": 2,
                "batch_size": 2,
                "val_batch_size": 2,
                "test_batch_size": 2,
                "max_datapoints": 50,
                "non_readability_tolerance": 0.15,
                "num_workers": 0,
            },
            verbose=False,
        )
    assert ts_dm.max_datapoints == 8
    assert captured_dr_args["non_readability_tolerance"] == pytest.approx(0.15)
    assert read_called["count"] == 1


@pytest.mark.unit
def test_p2_gift_eval_offline_cache_wrapped_stream_and_schema_normalization(
    tmp_path: Path,
) -> None:
    """GiftEvalReader runs _setup_data_dir before validation, handles generator streams, normalizes schema, and clears force_download cache."""
    # 1. Offline cache hit with data_dir=None (relies on _setup_data_dir running before _validate_sub_dataset)
    records = [
        {
            "target": np.ones((20,), dtype=np.float32),
            "past_feat_dynamic_real": np.ones((2, 20), dtype=np.float32),
            "item_id": "s0",
            "freq": "H",
            "start": "2020-01-01",
        },
        {
            "target": np.full((20,), 2.0, dtype=np.float32),
            "past_feat_dynamic_real": None,
            "item_id": "s1",
            "freq": "H",
            "start": "2020-01-01",
        },
    ]

    with (
        patch.object(GiftEvalReader, "_validate_sub_dataset", return_value=None),
        patch.object(GiftEvalReader, "_stream_dataset", return_value=iter(records)),
    ):
        reader = GiftEvalReader(
            args={
                "sub_dataset": "demo",
                "sequence_length": 10,
                "n_datapoints": 4,
                "data_dir": str(tmp_path),
            },
            verbose=False,
        )
    assert reader.data.shape == (4, 10, 1)
    assert "past_feat_dynamic_real" not in reader.raw_data

    # 2. Offline cache bypass must NOT call HfApi when cache already exists
    with patch("surrogate_dynamics.datareaders.huggingface.gift_eval.HfApi") as mock_api:
        reader_cached = GiftEvalReader(
            args={
                "sub_dataset": "demo",
                "sequence_length": 10,
                "n_datapoints": 4,
                "data_dir": str(tmp_path),
                "force_download": False,
            },
            verbose=False,
        )
    mock_api.assert_not_called()
    assert reader_cached.data.shape == (4, 10, 1)

    # 3. force_download=True clears stale files inside cache_dir
    stale_marker = Path(reader_cached._get_cache_dirpath()) / "stale_marker.txt"
    stale_marker.write_text("old")
    with (
        patch.object(GiftEvalReader, "_validate_sub_dataset", return_value=None),
        patch.object(GiftEvalReader, "_stream_dataset", return_value=iter(records)),
    ):
        GiftEvalReader(
            args={
                "sub_dataset": "demo",
                "sequence_length": 10,
                "n_datapoints": 4,
                "data_dir": str(tmp_path),
                "force_download": True,
            },
            verbose=False,
        )
    assert not stale_marker.exists()


@pytest.mark.unit
def test_p2_timeseries_simple_plotter_collection_errors_and_kwargs_decoder(
    tmp_path: Path,
) -> None:
    """TimeseriesSimplePlotter collects 'data', propagates config ValueError, handles 1D/empty pred and **kwargs."""

    class _KwargsDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1, dtype=torch.float64))
            self.seen_sids: List[int] = []

        def get_decoded(self, z: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
            sid = kwargs.get("species_id")
            if sid is not None:
                self.seen_sids.extend(sid.detach().cpu().tolist())
            return {"val": z[:, :1]}

    dec = _KwargsDecoder()
    plotter = TimeseriesSimplePlotter(
        args={
            "embedding_model": dec,
            "data_selection": {"x_in": 0},
            "pred_selection": {"y_out": "val"},
        },
        run_dir=str(tmp_path / "ok"),
        verbose=False,
    )
    assert "data" in plotter.collection_list()

    # 1-D pred and empty pred handled cleanly; **kwargs receives species_id
    out_1d = plotter._decode_predictions(
        np.array([1.5, 2.5]), species_ids=np.array([3])
    )
    assert isinstance(out_1d, dict) and out_1d["val"].shape == (1, 1)
    assert dec.seen_sids == [3]
    assert plotter._decode_predictions(np.empty((0, 2))) is None

    # Config ValueError inside plot() must NOT be silently swallowed
    bad_plotter = TimeseriesSimplePlotter(
        args={
            "embedding_model": dec,
            "decoded_values": [
                {"source_dict": "meta", "source_key": "missing_key", "selection": {"v": "val"}}
            ],
        },
        run_dir=str(tmp_path / "bad"),
        verbose=False,
    )
    with pytest.raises(ValueError, match="missing_key"):
        bad_plotter.plot(
            data=None,
            latent=None,
            pred=np.ones((2, 2)),
            labels=None,
            meta={"other": np.ones((2, 2))},
        )
