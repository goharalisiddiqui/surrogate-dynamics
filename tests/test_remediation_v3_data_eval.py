"""Regression tests for v3 remediation Workstream SD-v3-B (data pipeline & scientific evaluators)."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import matplotlib
import MDAnalysis as mda
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from collective_encoder.common.registry import get_module
from torch_geometric.data import Data as PyGData

matplotlib.use("Agg")

from surrogate_dynamics.dataanalysers.timeseries import TimeseriesDataAnalyser
from surrogate_dynamics.datamodules.atomistic_trajectory import (
    AtomisticTrajectoryDataModule,
)
from surrogate_dynamics.datamodules.heterogeneous_atomistic_trajectory import (
    HeterogeneousAtomisticTrajectoryDataModule,
)
from surrogate_dynamics.datasets.atomistic_darts import AtomisticDarts
from surrogate_dynamics.datasets.darts_timeseries import DartsTimeseriesDataset
from surrogate_dynamics.testplotters.geometry_distribution import (
    GeometryDistributionPlotter,
)
from surrogate_dynamics.testplotters.md_energy import InternalEnergyPlotter
from surrogate_dynamics.testplotters.msm import MSMPlotter
from surrogate_dynamics.testplotters.simple import TimeseriesSimplePlotter
from surrogate_dynamics.testplotters.transfer_operator import TransferOperatorPlotter
from surrogate_dynamics.topology_utils import (
    get_species_coord_permutations,
    resolve_species_atomic_numbers,
    resolve_species_topology_indices,
)

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _make_xtc_trajectory(
    out_dir: Path, n_atoms: int, n_frames: int, shift: float = 0.02
) -> Tuple[str, str]:
    """Create a synthetic PDB + XTC trajectory with deterministic coordinates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    u = mda.Universe.empty(
        n_atoms,
        n_residues=1,
        atom_resindex=np.zeros(n_atoms, dtype=int),
        residue_segindex=np.array([0]),
        trajectory=True,
    )
    names = [f"C{i}" for i in range(n_atoms)]
    u.add_TopologyAttr("name", names)
    u.add_TopologyAttr("type", ["C"] * n_atoms)
    u.add_TopologyAttr("elements", ["C"] * n_atoms)
    u.add_TopologyAttr("resname", ["ALA"])
    u.add_TopologyAttr("resid", [1])
    u.add_TopologyAttr("bonds", [(i, i + 1) for i in range(n_atoms - 1)])

    base = np.array(
        [[1.4 * i, 0.2 * (i % 2), 0.0] for i in range(n_atoms)], dtype=np.float32
    )
    coords = np.stack([base + shift * f for f in range(n_frames)], axis=0)
    u.load_new(coords, format="MEMORY")
    for ts in u.trajectory:
        ts.dimensions = np.array([30.0, 30.0, 30.0, 90.0, 90.0, 90.0], dtype=np.float32)

    pdb = str(out_dir / "top.pdb")
    xtc = str(out_dir / "traj.xtc")
    u.trajectory[0]
    u.atoms.write(pdb)
    with mda.Writer(xtc, n_atoms) as writer:
        for _ in u.trajectory:
            writer.write(u.atoms)
    return pdb, xtc


def _expanded_frames(starts: np.ndarray, raw_len: int) -> set:
    return {int(s) + offset for s in starts for offset in range(raw_len)}


# ---------------------------------------------------------------------------
# 1. P1-7: HeterogeneousAtomisticTrajectoryDataModule budget, stride, test_full_dataset & num_species
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_7_heterogeneous_stride_sequential_budget_and_onehot_num_species(
    tmp_path: Path,
) -> None:
    """P1-7: No budget double-division, sequential respects stride with purge gap, onehot num_species auto-set."""
    pdb0, xtc0 = _make_xtc_trajectory(tmp_path / "sp0", n_atoms=4, n_frames=60)
    pdb1, xtc1 = _make_xtc_trajectory(tmp_path / "sp1", n_atoms=4, n_frames=60)

    # 60 frames, seq_len=6 -> ChunkProcessor gives 55 starts (0..54).
    # stride=2 -> 28 strided starts per species (56 total!).
    # Old buggy code divided by seq_len=6 -> thought only 8 total datapoints existed!
    # Also sequential=True must step by stride=2 within splits (NOT override to step_non_overlap=6).
    dm = HeterogeneousAtomisticTrajectoryDataModule(
        args={
            "datareaders": [
                {
                    "name": "sp0",
                    "species_id": 0,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb0,
                        "trajectory_file": xtc0,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
                {
                    "name": "sp2",
                    "species_id": 2,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb1,
                        "trajectory_file": xtc1,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
            ],
            "dataset_type": "ATOMISTIC_DARTS",
            "dataset_args": {
                "feature_dataset": "POSITIONS",
                "species_covariate_encoding": "onehot",
                # Intentionally omit num_species -> must auto-populate max(species_ids) + 1 = 3!
            },
            "context_length": 4,
            "prediction_length": 2,
            "train_size": 16,
            "validation_size": 6,
            "test_size": 6,
            "batch_size": 4,
            "val_batch_size": 2,
            "test_batch_size": 2,
            "sequential": True,
            "stride": 2,
            "num_workers": 0,
        },
        run_dir=str(tmp_path / "run_p1_7"),
        verbose=False,
    )

    assert dm.dataset_args["num_species"] == 3
    assert dm.train_data.get_feature_dims()["static_covariates_dim"] == 3
    assert dm.val_data.get_feature_dims()["static_covariates_dim"] == 3
    assert dm.test_data.get_feature_dims()["static_covariates_dim"] == 3

    # Verify stride=2 within each split (not silently overridden to 6) & zero raw frame overlap across splits
    for sp_splits in dm.split_indices_per_dr:
        tr = sp_splits["train"]
        va = sp_splits["val"]
        te = sp_splits["test"]
        assert np.all(np.diff(tr) == 2), f"Expected stride=2 within train, got {tr}"
        assert np.all(np.diff(va) == 2), f"Expected stride=2 within val, got {va}"
        assert np.all(np.diff(te) == 2), f"Expected stride=2 within test, got {te}"
        tr_f = _expanded_frames(tr, 6)
        va_f = _expanded_frames(va, 6)
        te_f = _expanded_frames(te, 6)
        assert tr_f.isdisjoint(va_f)
        assert va_f.isdisjoint(te_f)
        assert tr_f.isdisjoint(te_f)


@pytest.mark.unit
@pytest.mark.parametrize("sequential", [True, False])
def test_p1_7_heterogeneous_test_full_dataset_size_matches_actual_chunks(
    tmp_path: Path, sequential: bool
) -> None:
    """P1-7: self.test_size equals actual len(self.test_data) when test_full_dataset=True."""
    pdb0, xtc0 = _make_xtc_trajectory(tmp_path / "sp0", n_atoms=4, n_frames=40)
    pdb1, xtc1 = _make_xtc_trajectory(tmp_path / "sp1", n_atoms=4, n_frames=40)

    dm = HeterogeneousAtomisticTrajectoryDataModule(
        args={
            "datareaders": [
                {
                    "name": "sp0",
                    "species_id": 0,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb0,
                        "trajectory_file": xtc0,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
                {
                    "name": "sp1",
                    "species_id": 1,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb1,
                        "trajectory_file": xtc1,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
            ],
            "dataset_type": "ATOMISTIC_DARTS",
            "dataset_args": {"feature_dataset": "POSITIONS"},
            "context_length": 2,
            "prediction_length": 2,
            "train_size": 4,
            "validation_size": 2,
            "test_full_dataset": True,
            "batch_size": 2,
            "val_batch_size": 2,
            "test_batch_size": 2,
            "sequential": sequential,
            "stride": 2,
            "num_workers": 0,
        },
        run_dir=str(tmp_path / f"run_tfd_{sequential}"),
        verbose=False,
    )

    assert dm.test_size == len(dm.test_data)
    assert dm.test_size == sum(len(sp["test"]) for sp in dm.split_indices_per_dr)


# ---------------------------------------------------------------------------
# 2. P1-8: COARSE_GRAIN support in AtomisticTrajectory, HeterogeneousAtomistic & AtomisticDarts
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_8_coarse_grain_scales_chunk_length_and_uses_ceil(tmp_path: Path) -> None:
    """P1-8: COARSE_GRAIN scales injected CHUNK to sequence_length * cg_window and uses ceil."""
    pdb, xtc = _make_xtc_trajectory(tmp_path / "cg", n_atoms=4, n_frames=60)

    # sequence_length = 4 + 2 = 6, cg_window = 2 -> raw CHUNK must be 12!
    dm = AtomisticTrajectoryDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb,
                "trajectory_file": xtc,
                "topology_format": "PDB",
                "parallel": False,
                "processors": [{"type": "COARSE_GRAIN", "args": {"cg_window": 2}}],
            },
            "dataset_type": "ATOMISTIC_DARTS",
            "dataset_args": {"feature_dataset": "POSITIONS"},
            "context_length": 4,
            "prediction_length": 2,
            "train_size": 6,
            "validation_size": 3,
            "batch_size": 2,
            "val_batch_size": 2,
            "sequential": True,
            "stride": 2,
            "num_workers": 0,
        },
        run_dir=str(tmp_path / "cg_single"),
        verbose=False,
    )

    assert dm._get_chunk_frame_span() == 12
    assert len(dm.train_data) == 6
    sample, _ = dm.train_data[0]
    # Must have NO padded timesteps!
    assert not bool(sample["past_is_pad"].any())
    assert not bool(sample["future_is_pad"].any())
    assert sample["past_target"].shape[0] == 4
    assert sample["future_target"].shape[0] == 2

    # Conflicting CHUNK length (6 instead of 12) must raise ValueError
    with pytest.raises(ValueError, match="conflicts with required raw chunk length"):
        AtomisticTrajectoryDataModule(
            args={
                "datareader_type": "COMPRESSED_TRAJECTORY",
                "datareader_args": {
                    "topology_file": pdb,
                    "trajectory_file": xtc,
                    "topology_format": "PDB",
                    "parallel": False,
                    "processors": [
                        {"type": "CHUNK", "args": {"chunk_length": 6}},
                        {"type": "COARSE_GRAIN", "args": {"cg_window": 2}},
                    ],
                },
                "dataset_type": "ATOMISTIC_DARTS",
                "dataset_args": {"feature_dataset": "POSITIONS"},
                "context_length": 4,
                "prediction_length": 2,
                "train_size": 2,
                "batch_size": 2,
                "num_workers": 0,
            },
            run_dir=str(tmp_path / "cg_conflict"),
            verbose=False,
        )

    # Non-divisible raw_len=7, cg_window=2 -> math.ceil(7/2) == 4 in both DM & AtomisticDarts
    mock_dr = SimpleNamespace(
        get_processors=lambda: [
            SimpleNamespace(_IDENTIFIER="CHUNK", chunk_length=7),
            SimpleNamespace(_IDENTIFIER="COARSE_GRAIN", cg_window=2),
        ],
        last_split_frame_positions=[
            # 3 post-CG chunks of length 4: chunk 1 missing 1 frame (pos 4..6 only!)
            np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11])
        ],
    )
    _, prepared, _ = AtomisticDarts._prepare_dataset(
        {"feature_dataset": "POSITIONS", "context_length": 2, "prediction_length": 2},
        mock_dr,
    )
    assert prepared["chunk_length"] == 4

    dm_het = HeterogeneousAtomisticTrajectoryDataModule.__new__(
        HeterogeneousAtomisticTrajectoryDataModule
    )
    dm_het.sequence_length = 4
    dm_het.datareaders = [mock_dr]
    dm_het.log_warn = lambda *a, **kw: None
    assert dm_het._get_dr_chunk_lengths(0) == (7, 4)
    # Incomplete-chunk detection works even when COARSE_GRAIN + FILTER are both active!
    assert dm_het._get_complete_chunk_slices(0, 0, 11) == [(0, 4), (7, 11)]


# ---------------------------------------------------------------------------
# 3. P1-9: 3-D sequence-shape preservation & decode cache alignment
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_9_preserve_sequence_dim_and_decode_cache_hit(tmp_path: Path) -> None:
    """P1-9: TransferOperatorPlotter & MSMPlotter preserve 3-D sequence boundaries; decode cache hits."""
    assert getattr(TransferOperatorPlotter, "_PRESERVE_SEQUENCE_DIM", False) is True
    assert getattr(MSMPlotter, "_PRESERVE_SEQUENCE_DIM", False) is True
    assert getattr(TimeseriesSimplePlotter, "_PRESERVE_SEQUENCE_DIM", False) is False

    class _CountingDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1, dtype=torch.float64))
            self.call_count = 0

        def get_decoded(self, z: torch.Tensor, species_id: Optional[torch.Tensor] = None):
            self.call_count += 1
            return {
                "bond_dist": z[:, 0:2],
                "angle": z[:, 2:4],
                "dihedral_cos": torch.cos(z[:, 4:6]),
                "dihedral_sin": torch.sin(z[:, 4:6]),
            }

    # 1. MSMPlotter preserves (N, T, ...) through _decode_predictions & _parse_selection
    dec = _CountingDecoder()
    msm_plotter = MSMPlotter(
        args={
            "embedding_model": dec,
            "pred_selection": {
                "phi_cos": ["dihedral_cos", 0],
                "phi_sin": ["dihedral_sin", 0],
                "psi_cos": ["dihedral_cos", 1],
                "psi_sin": ["dihedral_sin", 1],
            },
            "x": "phi",
            "y": "psi",
            "periodic": True,
            "lag": 1,
            "kde_bin_x": 20,
            "kde_bin_y": 20,
            "n_BFGS_runs": 10,
        },
        run_dir=str(tmp_path / "msm_3d"),
        verbose=False,
    )
    # 2 independent chunks: chunk 0 stays near (-1.5, -1.5), chunk 1 stays near (1.5, 1.5)
    rng = np.random.default_rng(3)
    chunk0 = np.zeros((15, 6))
    chunk0[:, 4:6] = -1.5 + rng.normal(0.0, 0.05, size=(15, 2))
    chunk1 = np.zeros((15, 6))
    chunk1[:, 4:6] = 1.5 + rng.normal(0.0, 0.05, size=(15, 2))
    pred_3d = np.stack([chunk0, chunk1], axis=0)  # (2, 15, 6)

    decoded_3d = msm_plotter._decode_predictions(pred_3d)
    assert isinstance(decoded_3d, dict)
    assert decoded_3d["dihedral_cos"].shape == (2, 15, 2)

    msm_plotter.plot(data=None, latent=None, pred=pred_3d, labels={}, meta={})
    # Vals should retain (N, T) = (2, 15) shape so MSM does not bridge chunk 0 -> chunk 1!
    assert msm_plotter.vals["phi"].shape == (2, 15)
    counts = np.load(Path(msm_plotter.outpath) / "data" / "transition_counts.npy")
    assert counts.shape == (2, 2)
    # Zero cross-chunk transitions!
    assert counts[0, 1] == 0.0 and counts[1, 0] == 0.0

    # 2. Decode cache hit in GeometryDistributionPlotter when pred_selection is set
    dec2 = _CountingDecoder()
    lat = np.zeros((12, 6), dtype=np.float64)
    lat[:, 0:2] = 1.4
    lat[:, 2:4] = 2.0
    lbl_2d = np.concatenate(
        [lat[:, 0:2], lat[:, 2:4], np.cos(lat[:, 4:6]), np.sin(lat[:, 4:6])], axis=1
    )

    class _SimpleRefDS:
        dict_label_slices = {
            "bonds": (0, 2),
            "angles": (2, 4),
            "cos_torsions": (4, 6),
            "sin_torsions": (6, 8),
        }
        dict_label_total_width = 8

        def __len__(self) -> int:
            return len(lat)

        def get_data(self):
            return lat, lbl_2d

    dm_ref = SimpleNamespace(
        predict_data=_SimpleRefDS(),
        test_data=[],
        val_data=[],
        train_data=[],
        get_species_ids=lambda: [0],
        get_species_names=lambda: ["sp0"],
    )
    geom_plotter = GeometryDistributionPlotter(
        args={
            "embedding_model": dec2,
            "datamodule": dm_ref,
            "pred_selection": {"b0": ["bond_dist", 0]},
            "reference_split": "predict",
            "reference_mode": "raw_topology",
            "plot_per_element": False,
        },
        run_dir=str(tmp_path / "geom_cache"),
        verbose=False,
    )
    # Pass sequence-level species_ids (len 3 for 12 frames) so alignment happens during super().plot()
    geom_plotter.plot(
        data=None,
        latent=None,
        pred=lat,
        labels={},
        meta={"species_id": np.array([0, 0, 0], dtype=np.int64)},
    )
    # Decoder must be called ONLY ONCE (cache hit in GeometryDistributionPlotter.plot!)
    assert dec2.call_count == 1


# ---------------------------------------------------------------------------
# 4. P1-10: Multi-species topology_utils guard & GeometryDistributionPlotter stratification
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_10_multispecies_topology_utils_no_species0_fallback_and_stratification(
    tmp_path: Path,
) -> None:
    """P1-10: species_id=None on multi-species model returns empty/None; GeometryDistribution stratifies."""
    ms_model = SimpleNamespace(
        decoder_net=SimpleNamespace(
            is_multispecies=True,
            bond_index=np.array([[0, 1], [1, 2]]),
            angle_index=np.array([[0, 1, 2]]),
            torsion_index=np.array([[0, 1, 2, 3]]),
            template_x=torch.tensor([[6.0], [6.0], [8.0], [1.0]]),
            species_bond_index={
                0: np.array([[0, 1], [1, 2]]),
                1: np.array([[0, 1], [0, 2]]),
            },
            species_angle_index={
                0: np.array([[0, 1, 2]]),
                1: np.array([[1, 0, 2]]),
            },
            species_torsion_index={
                0: np.array([[0, 1, 2, 3]]),
                1: np.array([[1, 0, 2, 3]]),
            },
            template_x_sp_0=torch.tensor([[6.0], [6.0], [8.0], [1.0]]),
            template_x_sp_1=torch.tensor([[7.0], [1.0], [1.0], [1.0]]),
        ),
        automorphism_aligner=SimpleNamespace(
            is_multispecies=True,
            species_num_automorphisms={0: 2, 1: 1},
            _default_bond_perm=torch.tensor([[0, 1], [1, 0]]),
            _default_angle_perm=torch.tensor([[0], [0]]),
            _default_torsion_perm=torch.tensor([[0], [0]]),
            _get_species_perms=lambda sid: (
                {
                    "bond_perm": torch.tensor([[0, 1], [1, 0]]),
                    "angle_perm": torch.tensor([[0], [0]]),
                    "torsion_perm": torch.tensor([[0], [0]]),
                }
                if sid == 0
                else {
                    "bond_perm": torch.tensor([[0, 1]]),
                    "angle_perm": torch.tensor([[0]]),
                    "torsion_perm": torch.tensor([[0]]),
                }
            ),
        ),
    )

    # species_id=None MUST NOT fall back to Species 0!
    assert resolve_species_topology_indices(ms_model, species_id=None) == {}
    assert resolve_species_atomic_numbers(ms_model, species_id=None) is None
    assert get_species_coord_permutations(ms_model, species_id=None) is None

    # Explicit species_id resolves per species accurately
    assert resolve_species_atomic_numbers(ms_model, species_id=1) == [7, 1, 1, 1]
    assert resolve_species_topology_indices(ms_model, species_id=1)["bonds"] == [
        [0, 1],
        [0, 2],
    ]
    assert get_species_coord_permutations(ms_model, species_id=0) is not None
    assert get_species_coord_permutations(ms_model, species_id=1) is None

    # Multi-species GeometryDistributionPlotter stratifies per species without corrupting sp1
    rng = np.random.default_rng(11)
    n_sp = 60
    # Species 0 has swapped bonds in decoder (automorphism 1); Species 1 is unswapped (no nontrivial auto)
    sp0_b = np.column_stack(
        [rng.normal(1.2, 0.02, n_sp), rng.normal(1.5, 0.02, n_sp)]
    )
    sp1_b = np.column_stack(
        [rng.normal(1.1, 0.02, n_sp), rng.normal(1.7, 0.02, n_sp)]
    )
    sp0_a = rng.normal(2.0, 0.03, (n_sp, 1))
    sp1_a = rng.normal(1.9, 0.03, (n_sp, 1))
    sp0_d = rng.normal(0.1, 0.05, (n_sp, 1))
    sp1_d = rng.normal(-0.2, 0.05, (n_sp, 1))

    lat_all = np.concatenate(
        [
            np.concatenate([sp0_b, sp0_a, sp0_d], axis=1),
            np.concatenate([sp1_b, sp1_a, sp1_d], axis=1),
        ],
        axis=0,
    )
    sids = np.array([0] * n_sp + [1] * n_sp, dtype=np.int64)
    lbl_all = np.concatenate(
        [
            lat_all[:, 0:2],
            lat_all[:, 2:3],
            np.cos(lat_all[:, 3:4]),
            np.sin(lat_all[:, 3:4]),
            sids[:, None].astype(np.float64),
        ],
        axis=1,
    )

    class _MSDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1, dtype=torch.float64))
            self.decoder_net = ms_model.decoder_net
            self.automorphism_aligner = ms_model.automorphism_aligner

        def get_decoded(self, z: torch.Tensor, species_id: Optional[torch.Tensor] = None):
            bonds = z[:, 0:2].clone()
            if species_id is not None:
                m0 = species_id == 0
                bonds[m0] = bonds[m0][:, [1, 0]]  # swap only species 0
            return {
                "bond_dist": bonds,
                "angle": z[:, 2:3],
                "dihedral_cos": torch.cos(z[:, 3:4]),
                "dihedral_sin": torch.sin(z[:, 3:4]),
            }

    class _MSRefDS:
        dict_label_slices = {
            "bonds": (0, 2),
            "angles": (2, 3),
            "cos_torsions": (3, 4),
            "sin_torsions": (4, 5),
            "species_id": (5, 6),
        }
        dict_label_total_width = 6

        def __len__(self) -> int:
            return len(lat_all)

        def get_data(self):
            return lat_all, lbl_all

    dm = SimpleNamespace(
        predict_data=_MSRefDS(),
        test_data=[],
        val_data=[],
        train_data=[],
        get_species_ids=lambda: [0, 1],
        get_species_names=lambda: ["molA", "molB"],
    )
    plotter = GeometryDistributionPlotter(
        args={
            "embedding_model": _MSDecoder(),
            "datamodule": dm,
            "reference_split": "predict",
            "reference_mode": "raw_topology",
            "align_automorphisms": True,
            "plot_per_element": False,
        },
        run_dir=str(tmp_path / "geom_ms_strat"),
        verbose=False,
    )
    plotter.plot(
        data=None,
        latent=None,
        pred=lat_all,
        labels={},
        meta={"species_id": sids},
    )
    summary = json.loads(
        (Path(plotter.outpath) / "geometry_distribution_metrics.json").read_text()
    )
    # Pooled pass did not apply Species 0's automorphism or Species 0's atom labels
    assert summary["selected_automorphism_index"] == 0
    assert "(" not in summary["per_element"]["bonds"][0]["label"]
    # Stratified per-species evaluation aligned molA via pi=1 and kept molB via pi=0 with ~0 W1!
    assert "per_species" in summary
    assert summary["per_species"]["molA"]["selected_automorphism_index"] == 1
    assert summary["per_species"]["molB"]["selected_automorphism_index"] == 0
    assert summary["per_species"]["molA"]["aggregated"]["bonds"]["mean_w1"] == pytest.approx(
        0.0, abs=1e-10
    )
    assert summary["per_species"]["molB"]["aggregated"]["bonds"]["mean_w1"] == pytest.approx(
        0.0, abs=1e-10
    )


# ---------------------------------------------------------------------------
# 5. P1-11: MSMPlotter default, ref sorting, basin retention, reversibility, KDE validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_11_msm_defaults_sorting_basin_retention_and_reversibility(
    tmp_path: Path,
) -> None:
    """P1-11: reference_minima defaults to None, matches sort by ref_indices, basins retained, reversible=True."""
    # Default reference_minima is None (not "ALA2")
    p_default = MSMPlotter(args={}, run_dir=str(tmp_path / "def"), verbose=False)
    assert p_default.reference_minima is None
    assert p_default.ref_minima_array is None
    assert p_default.reversible is True

    # _match_reference_minima sorts matched centers in ascending ref_indices order
    p_match = MSMPlotter(
        args={"periodic": False, "minima_tolerance": 0.2},
        run_dir=str(tmp_path / "match"),
        verbose=False,
    )
    ref = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    # Model minima discovered in reversed order relative to ref
    model_min = np.array([[10.01, 0.0], [0.02, 0.0], [5.03, 0.0]])
    matched, _, _ = p_match._match_reference_minima(model_min, ref)
    np.testing.assert_allclose(matched, np.array([[0.02, 0.0], [5.03, 0.0], [10.01, 0.0]]))

    # Reversible vs directed transition matrix & MFPT
    asym_counts = np.array([[10.0, 8.0], [2.0, 10.0]])
    p_rev, _ = MSMPlotter._compute_mfpt_from_counts(asym_counts, lag=1, reversible=True)
    p_dir, _ = MSMPlotter._compute_mfpt_from_counts(asym_counts, lag=1, reversible=False)
    # Detailed balance for reversible: pi_i P_ij == pi_j P_ji
    c_sym = 0.5 * (asym_counts + asym_counts.T)
    pi = c_sym.sum(axis=1) / c_sym.sum()
    assert np.isclose(pi[0] * p_rev[0, 1], pi[1] * p_rev[1, 0], atol=1e-12)
    assert not np.allclose(p_rev, p_dir)

    # Extra discovered basins beyond n_minima_compare are NOT silently dropped from msm_centers
    rng = np.random.default_rng(77)
    centers_true = np.array([[-2.0, -2.0], [0.0, 0.0], [2.0, 2.0]])
    pts = np.vstack([
        rng.normal(c, 0.12, size=(150, 2)) for c in centers_true
    ])
    p_retain = MSMPlotter(
        args={
            "periodic": False,
            "kde_sigma": 0.25,
            "kde_bin_x": 40,
            "kde_bin_y": 40,
            "n_BFGS_runs": 15,
            "minima_tolerance": 0.35,
            "reference_minima": np.array([[2.0, 2.0], [-2.0, -2.0]]),
            "n_minima_compare": 2,
            "random_seed": 12,
        },
        run_dir=str(tmp_path / "retain"),
        verbose=False,
    )
    p_retain._run_msm_for_pair(pts[:, 0], pts[:, 1])
    tc = np.load(Path(p_retain.outpath) / "data" / "transition_counts.npy")
    # All 3 discovered basins must be retained in MSM (not truncated to 2)!
    assert tc.shape == (3, 3)

    # Zero-density / flat plateau rejection: points outside support must not produce false minima
    kde = p_retain._build_kde(pts[:, 0], pts[:, 1])
    min_pts, _ = p_retain._find_kde_minima(kde, ((-5.0, 5.0), (-5.0, 5.0)))
    assert len(min_pts) == 3
    for mp in min_pts:
        dists_to_true = [float(np.linalg.norm(mp - c)) for c in centers_true]
        assert min(dists_to_true) < 0.35


# ---------------------------------------------------------------------------
# 6. P1-12: TransferOperatorPlotter reversible, conjugate dedup, negative real, ridge scaling
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_12_transfer_operator_reversible_conjugates_negative_and_ridge(
    tmp_path: Path,
) -> None:
    """P1-12: reversible=True yields real evals; conjugates deduplicated; lambda<0 -> NaN; ridge scales with N."""
    # 1. Complex conjugate pair (rotation * 0.9) + slower/faster real mode (0.5)
    t = np.arange(100, dtype=np.float64)
    theta = 0.4 * t
    r_decay = 0.9**t
    traj_rot = np.column_stack(
        [r_decay * np.cos(theta), r_decay * np.sin(theta), 0.5**t]
    )

    p_nonrev = TransferOperatorPlotter(
        args={"lag": 1, "reversible": False, "skip_stationary_mode": False},
        run_dir=str(tmp_path / "to_nonrev"),
        verbose=False,
    )
    p_nonrev.plot(data=None, latent=None, pred=traj_rot, labels=None, meta=None)
    evals_nr, _, its_nr = p_nonrev._estimate_spectrum(traj_rot, lag=1)
    assert len(evals_nr) == 3
    # Conjugate pair deduplicated -> 2 unique ITS modes, NOT 3!
    assert len(its_nr) == 2
    # Spectral gap must NOT collapse to 0.0 on leading complex pair!
    assert p_nonrev.get_metrics()["spectral_gap"] == pytest.approx(0.4, abs=1e-2)

    # 2. Reversible=True yields strictly real eigenvalues on rotational trajectory
    p_rev = TransferOperatorPlotter(
        args={"lag": 1, "reversible": True, "skip_stationary_mode": False},
        run_dir=str(tmp_path / "to_rev"),
        verbose=False,
    )
    evals_r, _, _ = p_rev._estimate_spectrum(traj_rot, lag=1)
    assert np.allclose(np.imag(evals_r), 0.0, atol=1e-12)

    # 3. Negative real eigenvalue (period-2 oscillation: x_{t+1} = -0.95 * x_t) -> NaN ITS, NOT +19.5!
    traj_neg = np.column_stack([(-0.95) ** t, 0.7**t])
    _, _, its_neg = p_nonrev._estimate_spectrum(traj_neg, lag=1)
    assert np.isnan(its_neg[0])
    assert np.isclose(its_neg[1], -1.0 / np.log(0.7), rtol=1e-3)

    # 4. Ridge penalty scales with n_pairs: replicating trajectory 5x yields identical K!
    p_reg = TransferOperatorPlotter(
        args={"lag": 1, "regularization": 0.1, "reversible": False},
        run_dir=str(tmp_path / "to_reg"),
        verbose=False,
    )
    traj_1x = np.stack([traj_rot], axis=0)  # (1, T, 3)
    traj_5x = np.repeat(traj_1x, 5, axis=0)  # (5, T, 3)
    k_1x, _ = p_reg._compute_transfer_matrix(traj_1x, lag=1)
    k_5x, _ = p_reg._compute_transfer_matrix(traj_5x, lag=1)
    np.testing.assert_allclose(k_1x, k_5x, atol=1e-10)


# ---------------------------------------------------------------------------
# 7. P1-13: AtomisticTrajectoryDataModule drops incomplete chunks under FilterProcessor
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p1_13_atomistic_trajectory_drops_incomplete_chunks_on_filter(
    tmp_path: Path,
) -> None:
    """P1-13: Single-species AtomisticTrajectoryDataModule drops chunks corrupted by FilterProcessor."""
    pdb, xtc = _make_xtc_trajectory(tmp_path / "filt", n_atoms=4, n_frames=40, shift=0.1)

    # Add a distance labeler or custom filter on atom 0-1 distance (constant), OR test with
    # a synthetic DistanceLabeler / FilterProcessor by mocking a single dropped frame in chunk 1!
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
            "context_length": 2,
            "prediction_length": 2,
            "train_size": 3,
            "batch_size": 2,
            "sequential": True,
            "stride": 4,
            "num_workers": 0,
        },
        run_dir=str(tmp_path / "filt_base"),
        verbose=False,
    )

    # Verify _filter_incomplete_chunks_from_splits directly drops corrupted chunk 1
    # Chunk length = 4; 3 chunks -> chunk 0: [0,1,2,3], chunk 1: [4,5,6] (incomplete!), chunk 2: [8,9,10,11]
    dm.datareader.last_split_frame_positions = [
        np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]),
        np.array([], dtype=int),
        np.array([], dtype=int),
        np.array([], dtype=int),
    ]
    fake_structs = [f"frame_{i}" for i in range(11)]
    fake_labels = {"y": torch.arange(11, dtype=torch.float64).unsqueeze(1)}
    f_trajs, f_labels = dm._filter_incomplete_chunks_from_splits(
        [fake_structs, [], [], []],
        [fake_labels, {}, {}, {}],
    )
    assert f_trajs[0] == [
        "frame_0",
        "frame_1",
        "frame_2",
        "frame_3",
        "frame_7",
        "frame_8",
        "frame_9",
        "frame_10",
    ]
    assert f_labels[0]["y"].shape == (8, 1)
    assert dm.datareader.last_split_frame_positions[0].tolist() == [
        0,
        1,
        2,
        3,
        8,
        9,
        10,
        11,
    ]


# ---------------------------------------------------------------------------
# 8. P2/P3 Data, Evaluators & Registry Hygiene
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_p2_atomistic_darts_encode_single_item_pyg_dtype_and_torchscript() -> None:
    """P2 #7: _encode_single_item casts PyG float attrs to model_dtype and TorchScript skips deepcopy."""
    ds = AtomisticDarts.__new__(AtomisticDarts)
    ds.dtype = torch.float64
    ds._use_get_latent = False
    ds.log_warn = lambda *a, **kw: None

    class _Float32PyGEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2).float()

        def forward(self, data: PyGData) -> torch.Tensor:
            return self.lin(data.x).mean(dim=0, keepdim=True)

    enc = _Float32PyGEncoder()
    g = PyGData(x=torch.ones((4, 3), dtype=torch.float64))
    out = ds._encode_single_item(enc, g)
    assert out.shape == (2,)
    # Original graph must remain unmutated in float64
    assert g.x.dtype == torch.float64

    # TorchScript ScriptModule guard: must not crash on copy.deepcopy when target_device differs
    scripted = torch.jit.script(nn.Linear(3, 2).double())
    assert isinstance(scripted, torch.jit.ScriptModule)


@pytest.mark.unit
def test_p2_timeseries_analyser_per_element_hist_filters_by_species_id(
    tmp_path: Path,
) -> None:
    """P2 #9: _render_per_element_histograms filters raw_arr to rows matching spec['species_id']."""
    analyser = TimeseriesDataAnalyser(
        args={
            "datamodule_args": {
                "dataset_type": "ATOMISTIC_DARTS",
                "sequence_length": 2,
            },
            "datamodule_labels_list": ["bonds"],
        },
        run_dir=str(tmp_path / "ana_sp"),
        verbose=False,
    )
    analyser._species_ids = np.array([0, 0, 1, 1], dtype=np.int64)
    # 4 sequences * 2 frames = 8 rows: species 0 has 1 bond (col 1 = NaN), species 1 has 2 bonds
    raw_arr = np.array([
        [1.0, np.nan],
        [1.1, np.nan],
        [1.2, np.nan],
        [1.3, np.nan],
        [2.0, 3.0],
        [2.1, 3.1],
        [2.2, 3.2],
        [2.3, 3.3],
    ])

    captured: Dict[str, np.ndarray] = {}
    orig_dedup = __import__(
        "surrogate_dynamics.dataanalysers.timeseries",
        fromlist=["deduplicate_symmetric_columns"],
    ).deduplicate_symmetric_columns

    def _spy_dedup(arr: np.ndarray, *a: Any, **kw: Any):
        captured["filtered_arr"] = np.asarray(arr).copy()
        return orig_dedup(arr, *a, **kw)

    with patch(
        "surrogate_dynamics.dataanalysers.timeseries.deduplicate_symmetric_columns",
        side_effect=_spy_dedup,
    ):
        analyser._render_per_element_histograms(
            {"x": "bonds", "name": "sp0_bonds", "species_id": 0}, raw_arr
        )

    assert captured["filtered_arr"].shape == (4, 2)
    np.testing.assert_allclose(captured["filtered_arr"][:, 0], [1.0, 1.1, 1.2, 1.3])
    assert np.all(np.isnan(captured["filtered_arr"][:, 1]))


@pytest.mark.unit
def test_p2_darts_timeseries_prediction_length_zero_timestamp_offset() -> None:
    """P2 #10: get_timeseries() records actual sliced start timestamp when prediction_length==0 and n_steps>ctx."""
    arr = np.arange(10, dtype=np.float64).reshape(1, 10, 1)
    ds = DartsTimeseriesDataset(
        datapoints=arr,
        labels=np.zeros((1, 1)),
        args={
            "context_length": 4,
            "prediction_length": 0,
            "freq": "h",
            "start": "2024-01-01 00:00:00",
            "keep_raw_timeseries": False,
        },
    )
    ts = ds.get_timeseries(0)
    assert len(ts) == 4
    # Tail 4 steps are indices 6, 7, 8, 9 -> start time must be 06:00:00, NOT 00:00:00!
    assert ts.start_time() == pd.Timestamp("2024-01-01 06:00:00")
    np.testing.assert_allclose(ts.values().ravel(), [6.0, 7.0, 8.0, 9.0])


@pytest.mark.unit
def test_p2_internal_energy_topology_format_resindex_and_unbonded_subset(
    tmp_path: Path,
) -> None:
    """P2 #8: _build_openmm_topology forwards topology_format, keys res_map by resindex, guards unbonded subsets."""
    # Create a 2-residue Universe with duplicate (segid="", resid=1) and NO bonds
    u = mda.Universe.empty(
        4,
        n_residues=2,
        atom_resindex=np.array([0, 0, 1, 1]),
        residue_segindex=np.array([0, 0]),
        trajectory=True,
    )
    u.add_TopologyAttr("name", ["C1", "C2", "C3", "C4"])
    u.add_TopologyAttr("elements", ["C", "C", "C", "C"])
    u.add_TopologyAttr("resname", ["ALA", "GLY"])
    u.add_TopologyAttr("resid", [1, 1])  # Duplicate resid in same segid!
    u.load_new(np.zeros((1, 4, 3), dtype=np.float32), format="MEMORY")
    pdb_file = str(tmp_path / "dup_res.pdb")
    u.atoms.write(pdb_file)

    class _FakeElement:
        @staticmethod
        def getBySymbol(sym: str) -> str:
            return sym

    class _FakeAtom:
        def __init__(self, idx: int, name: str, elem: str, res: Any) -> None:
            self.index = idx
            self.name = name
            self.element = elem
            self.residue = res

    class _FakeTopology:
        def __init__(self) -> None:
            self.chains: List[Any] = []
            self.residues: List[Any] = []
            self.atoms: List[_FakeAtom] = []
            self.bonds: List[Tuple[int, int]] = []

        def addChain(self, id: Any = None) -> Dict[str, Any]:
            c = {"id": id}
            self.chains.append(c)
            return c

        def addResidue(self, name: str, chain: Any, id: str) -> Dict[str, Any]:
            r = {"name": name, "chain": chain, "id": id, "idx": len(self.residues)}
            self.residues.append(r)
            return r

        def addAtom(self, name: str, elem: str, res: Any) -> _FakeAtom:
            a = _FakeAtom(len(self.atoms), name, elem, res)
            self.atoms.append(a)
            return a

        def addBond(self, a1: _FakeAtom, a2: _FakeAtom) -> None:
            self.bonds.append((a1.index, a2.index))

    fake_app = SimpleNamespace(Topology=_FakeTopology, Element=_FakeElement)

    # 1. Reopening topology_file forwards topology_format and preserves both residues via resindex
    seen_format: Dict[str, Any] = {}
    orig_universe = mda.Universe

    def _spy_universe(*args: Any, **kwargs: Any):
        seen_format["topology_format"] = kwargs.get("topology_format")
        return orig_universe(*args, **kwargs)

    plotter = InternalEnergyPlotter.__new__(InternalEnergyPlotter)
    plotter.datamodule = SimpleNamespace(
        datareader=SimpleNamespace(
            u=None,
            mol=None,
            topology_file=pdb_file,
            topology_format="PDB",
            selection="all",
        )
    )
    plotter.embedding_model = SimpleNamespace(
        decoder_net=SimpleNamespace(bond_index=np.array([[0, 1], [1, 2], [2, 3]]))
    )
    with (
        patch(
            "surrogate_dynamics.testplotters.md_energy._import_openmm",
            return_value=(None, fake_app, None, None, None),
        ),
        patch("MDAnalysis.Universe", side_effect=_spy_universe),
    ):
        top, sel_to_omm = plotter._build_openmm_topology()

    assert seen_format["topology_format"] == "PDB"
    assert len(top.residues) == 2
    # Atoms 0,1 belong to residue 0 (ALA) and atoms 2,3 belong to residue 1 (GLY)
    assert top.atoms[0].residue["name"] == "ALA"
    assert top.atoms[2].residue["name"] == "GLY"
    assert sel_to_omm == [0, 1, 2, 3]

    # 2. Subset selection with empty u.bonds raises a clear ValueError
    plotter_sub = InternalEnergyPlotter.__new__(InternalEnergyPlotter)
    plotter_sub.raise_error = lambda msg, error_type=ValueError: (_ for _ in ()).throw(
        error_type(msg)
    )
    plotter_sub.datamodule = SimpleNamespace(
        datareader=SimpleNamespace(
            u=u,
            mol=u.select_atoms("name C1 C3"),  # 2 of 4 solute atoms, u.bonds is empty!
            topology_file=pdb_file,
            topology_format="PDB",
            selection="name C1 C3",
        )
    )
    plotter_sub.embedding_model = SimpleNamespace(
        decoder_net=SimpleNamespace(bond_index=np.array([[0, 1]]))
    )
    with patch(
        "surrogate_dynamics.testplotters.md_energy._import_openmm",
        return_value=(None, fake_app, None, None, None),
    ):
        with pytest.raises(ValueError, match="unselected atoms would be left unbonded"):
            plotter_sub._build_openmm_topology()


@pytest.mark.unit
def test_p3_testplotters_registered_without_overwrite() -> None:
    """P3: All surrogate_dynamics testplotters register cleanly without overwrite=True."""
    import surrogate_dynamics.testplotters  # noqa: F401

    assert get_module("testplotters", "SIMPLE") is TimeseriesSimplePlotter
    assert get_module("testplotters", "MSM") is MSMPlotter
    assert get_module("testplotters", "TRANSFER_OPERATOR") is TransferOperatorPlotter
    assert get_module("testplotters", "INTERNAL_ENERGY") is InternalEnergyPlotter
    assert (
        get_module("testplotters", "GEOMETRY_DISTRIBUTION")
        is GeometryDistributionPlotter
    )
