import os

import MDAnalysis as mda
import numpy as np
import pytest
import torch
from collective_encoder.common.registry import get_module
from collective_encoder.datamodules.coordinates_hetro import (
    HeterogeneousCoordinatesDataModule,
)

from surrogate_dynamics.datamodules.atomistic_trajectory import (
    AtomisticTrajectoryDataModule,
)
from surrogate_dynamics.datamodules.heterogeneous_atomistic_trajectory import (
    HeterogeneousAtomisticTrajectoryDataModule,
    HetrogenousAtomisticTrajectoryDataModule,
)
from surrogate_dynamics.testplotters.simple import TimeseriesSimplePlotter


class MockGraphEncoder(torch.nn.Module):
    def forward(self, data):
        if hasattr(data, "x") and data.x is not None:
            return data.x.mean(dim=0, keepdim=True)
        return torch.zeros((1, 3), dtype=torch.float32)

    def get_decoded(self, latent, species_id=None):
        n = latent.shape[0]
        return {
            "dihedral_cos": latent[:, :1].expand(n, 2),
            "dihedral_sin": latent[:, 1:2].expand(n, 2),
        }


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "run"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


@pytest.fixture
def metargs(run_dir):
    return {
        "run_dir": run_dir,
        "verbose": False,
        "root_logger_name": "surrogate_dynamics_test",
    }


@pytest.fixture
def two_species_trajectories(tmp_path):
    # Molecule 0: 6 atoms, 20 frames
    u0 = mda.Universe.empty(
        6,
        n_residues=2,
        atom_resindex=np.array([0, 0, 0, 1, 1, 1]),
        residue_segindex=np.array([0, 0]),
        trajectory=True,
    )
    u0.add_TopologyAttr("name", ["N", "CA", "C", "N", "CA", "C"])
    u0.add_TopologyAttr("type", ["N", "C", "C", "N", "C", "C"])
    u0.add_TopologyAttr("elements", ["N", "C", "C", "N", "C", "C"])
    u0.add_TopologyAttr("resname", ["ALA", "ALA"])
    u0.add_TopologyAttr("resid", [1, 2])
    u0.add_TopologyAttr("bonds", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])

    base0 = np.array([
        [0.0, 0.0, 0.0],
        [1.45, 0.0, 0.0],
        [2.10, 1.35, 0.0],
        [3.40, 1.50, 0.2],
        [4.15, 2.75, 0.1],
        [5.50, 2.80, -0.2],
    ], dtype=np.float32)
    coords0 = np.zeros((20, 6, 3), dtype=np.float32)
    for f in range(20):
        coords0[f] = base0 + 0.05 * f
    u0.load_new(coords0, format="MEMORY")
    for ts in u0.trajectory:
        ts.dimensions = np.array([25.0, 25.0, 25.0, 90.0, 90.0, 90.0], dtype=np.float32)

    dir0 = tmp_path / "sp0"
    dir0.mkdir(parents=True, exist_ok=True)
    pdb0 = str(dir0 / "topol0.pdb")
    xtc0 = str(dir0 / "traj0.xtc")
    u0.trajectory[0]
    u0.atoms.write(pdb0)
    with mda.Writer(xtc0, 6) as writer:
        for _ in u0.trajectory:
            writer.write(u0.atoms)

    # Molecule 1: 9 atoms, 20 frames
    u1 = mda.Universe.empty(
        9,
        n_residues=3,
        atom_resindex=np.array([0, 0, 0, 1, 1, 1, 2, 2, 2]),
        residue_segindex=np.array([0, 0, 0]),
        trajectory=True,
    )
    u1.add_TopologyAttr("name", ["N", "CA", "C", "N", "CA", "C", "N", "CA", "C"])
    u1.add_TopologyAttr("type", ["N", "C", "C", "N", "C", "C", "N", "C", "C"])
    u1.add_TopologyAttr("elements", ["N", "C", "C", "N", "C", "C", "N", "C", "C"])
    u1.add_TopologyAttr("resname", ["ALA", "ALA", "ALA"])
    u1.add_TopologyAttr("resid", [1, 2, 3])
    u1.add_TopologyAttr("bonds", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)])

    base1 = np.array([
        [0.0, 0.0, 0.0],
        [1.46, 0.0, 0.0],
        [2.05, 1.40, 0.0],
        [3.35, 1.55, 0.25],
        [4.05, 2.85, 0.15],
        [5.45, 2.95, -0.20],
        [6.15, 4.15, 0.10],
        [7.55, 4.25, 0.35],
        [8.25, 5.55, 0.05],
    ], dtype=np.float32)
    coords1 = np.zeros((20, 9, 3), dtype=np.float32)
    for f in range(20):
        coords1[f] = base1 + 0.04 * f
    u1.load_new(coords1, format="MEMORY")
    for ts in u1.trajectory:
        ts.dimensions = np.array([30.0, 30.0, 30.0, 90.0, 90.0, 90.0], dtype=np.float32)

    dir1 = tmp_path / "sp1"
    dir1.mkdir(parents=True, exist_ok=True)
    pdb1 = str(dir1 / "topol1.pdb")
    xtc1 = str(dir1 / "traj1.xtc")
    u1.trajectory[0]
    u1.atoms.write(pdb1)
    with mda.Writer(xtc1, 9) as writer:
        for _ in u1.trajectory:
            writer.write(u1.atoms)

    return (pdb0, xtc0), (pdb1, xtc1)


@pytest.mark.unit
def test_heterogeneous_atomistic_trajectory_datamodule(two_species_trajectories, metargs):
    (pdb0, xtc0), (pdb1, xtc1) = two_species_trajectories

    assert issubclass(HeterogeneousAtomisticTrajectoryDataModule, HeterogeneousCoordinatesDataModule)
    assert issubclass(HeterogeneousAtomisticTrajectoryDataModule, AtomisticTrajectoryDataModule)
    assert HetrogenousAtomisticTrajectoryDataModule is HeterogeneousAtomisticTrajectoryDataModule
    for key in (
        "HETEROGENEOUS_ATOMISTIC_TRAJECTORY",
        "HETROGENOUS_ATOMISTIC_TRAJECTORY",
        "HETRO_ATOMISTIC_TRAJECTORY",
    ):
        assert get_module("datamodules", key) is HeterogeneousAtomisticTrajectoryDataModule

    seq_len = 4
    ctx_len = 2
    pred_len = 2

    dmod = HeterogeneousAtomisticTrajectoryDataModule(
        args={
            "datareaders": [
                {
                    "name": "mol6",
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
                    "name": "mol9",
                    "species_id": 1,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb1,
                        "trajectory_file": xtc1,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                    "labeler_type": "DIHEDRAL",
                    "labeler_args": {
                        "label_dihedrals": [
                            {
                                "phi_2": "(resid 1 and name C) or (resid 2 and (name N or name CA or name C))"
                            },
                            {
                                "psi_2": "(resid 2 and (name N or name CA or name C)) or (resid 3 and name N)"
                            },
                        ],
                    },
                },
            ],
            "dataset_type": "ATOMISTIC_DARTS",
            "dataset_args": {
                "feature_dataset": "BONDGRAPH",
                "feature_dataset_args": {
                    "precompute_graphs": False,
                },
                "embedding_layer": MockGraphEncoder(),
            },
            "sequence_length": seq_len,
            "context_length": ctx_len,
            "prediction_length": pred_len,
            "train_size": 4,
            "batch_size": 2,
            "validation_size": 2,
            "val_batch_size": 2,
            "test_size": 2,
            "test_batch_size": 2,
            "sequential": False,
            "mixing_strategy": "balanced",
            "num_workers": 0,
        },
        **metargs,
    )

    assert dmod.get_context_length() == ctx_len
    assert dmod.get_prediction_length() == pred_len
    assert dmod.get_num_species() == 2
    assert dmod.get_species_names() == ["mol6", "mol9"]
    assert dmod.get_label_names() == ["phi_2", "psi_2", "species_id"]

    # Verify underlying Darts TimeSeries has static_covariates attached natively
    ts0 = dmod.train_data.get_timeseries(0)
    assert ts0.has_static_covariates

    loader = dmod.train_dataloader()
    batch = next(iter(loader))
    sample, labels = batch
    assert "species_id" in sample
    assert "static_covariates" in sample
    assert "past_target" in sample
    assert "future_target" in sample
    assert sample["past_target"].shape[1] == ctx_len
    assert sample["future_target"].shape[1] == pred_len

    all_sids = [s["species_id"].item() for s in dmod.train_data.samples]
    assert set(all_sids) == {0, 1}


@pytest.mark.unit
def test_timeseries_simple_plotter_species_distribution(tmp_path, metargs):
    """
    Verify TimeseriesSimplePlotter generates species count, boxplot, violin, and
    histogram plots, auto-extracts species_id when omitted from labels_selection,
    filters NaNs for species-specific variables, and colors scatter plots by species_id.
    """
    plotter = TimeseriesSimplePlotter(
        args={
            "embedding_model": MockGraphEncoder(),
            # Notice 'species_id' is intentionally omitted from labels_selection
            "labels_selection": {
                "val": 0,
                "phi_3": 1,
            },
            "decode_selection": {
                "pred_phi_cos": ["dihedral_cos", 0],
                "pred_phi_sin": ["dihedral_sin", 0],
            },
            "plots_2dscatter_cb": [
                {
                    "name": "val_vs_pred_colored_by_species",
                    "x": "val",
                    "y": "pred_phi",
                    "color": "species_id",
                }
            ],
            "plots_species_cb": [
                {
                    "name": "species_counts",
                    "type": "count",
                    "title": "Species Counts",
                    "species_names": ["2Ala", "3Ala"],
                },
                {
                    "name": "val_by_species_box",
                    "type": "boxplot",
                    "variable": "val",
                    "species_names": ["2Ala", "3Ala"],
                },
                {
                    "name": "val_by_species_violin",
                    "type": "violin",
                    "variable": "val",
                    "species_names": ["2Ala", "3Ala"],
                },
                {
                    "name": "phi3_by_species_hist",
                    "type": "hist",
                    "label": "phi_3",
                    "species_names": ["2Ala", "3Ala"],
                },
            ],
        },
        **metargs,
    )

    # Synthetic collected batches: 2 species (0 and 1)
    # phi_3 is NaN for species 0 (2Ala) and valid for species 1 (3Ala)
    plotter.add_batch(
        data=None,
        latent=None,
        pred=np.array([[1.0, 0.0, 0.5], [0.8, 0.2, 0.1], [0.0, 1.0, -0.2], [-0.5, 0.5, 0.3]]),
        labels={
            "val": np.array([1.0, 2.0, 3.0, 4.0]),
            "phi_3": np.array([np.nan, np.nan, -1.2, -1.1]),
            "species_id": np.array([0, 0, 1, 1]),
        },
        meta={},
    )
    plotter.add_batch(
        data=None,
        latent=None,
        pred=np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.2], [-0.2, 0.8, 0.4], [-0.7, 0.3, 0.1]]),
        labels={
            "val": np.array([1.5, 2.5, 3.5, 4.5]),
            "phi_3": np.array([np.nan, -0.9, -1.0, -1.3]),
            "species_id": np.array([0, 1, 1, 1]),
        },
        meta={},
    )

    plotter.finish()

    for fname in (
        "species_counts.png",
        "val_by_species_box.png",
        "val_by_species_violin.png",
        "phi3_by_species_hist.png",
        "val_vs_pred_colored_by_species.png",
    ):
        assert os.path.exists(os.path.join(plotter.outpath, fname)), f"Missing {fname}"

    metrics = plotter.get_metrics()
    assert metrics["species_counts_2Ala_count"] == 3.0
    assert metrics["species_counts_3Ala_count"] == 5.0
    assert np.isclose(metrics["species_counts_2Ala_fraction"], 3.0 / 8.0)
    assert np.isclose(metrics["val_by_species_box_2Ala_val_mean"], 1.5)
    assert np.isclose(metrics["val_by_species_box_3Ala_val_mean"], 3.5)
    # phi_3 is NaN for 2Ala, so only 3Ala should have a finite mean recorded
    assert "phi3_by_species_hist_2Ala_phi_3_mean" not in metrics
    assert np.isclose(metrics["phi3_by_species_hist_3Ala_phi_3_mean"], -1.1)
