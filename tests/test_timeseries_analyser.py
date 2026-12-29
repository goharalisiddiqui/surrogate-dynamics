"""Unit tests for extended multi-species diagnostics in TimeseriesDataAnalyser."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

from surrogate_dynamics.dataanalysers.timeseries import TimeseriesDataAnalyser


class _StubTimeseriesDataset:
    """Lightweight stub dataset mimicking AtomisticDartsDataset / TimeseriesDataset."""

    def __init__(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        species_ids: Optional[List[int]] = None,
    ) -> None:
        """Initialize stub dataset with 3-D trajectories and optional species IDs."""
        self._data = np.asarray(data, dtype=np.float64)
        if labels is None:
            self._labels = np.zeros((len(self._data), 1), dtype=np.float64)
        else:
            self._labels = np.asarray(labels, dtype=np.float64)
        if species_ids is not None:
            self.samples: List[Dict[str, Any]] = [
                {"species_id": torch.tensor(sid, dtype=torch.long)} for sid in species_ids
            ]
        else:
            self.samples = [{"idx": i} for i in range(len(self._data))]

    def __len__(self) -> int:
        return int(self._data.shape[0])

    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._data, self._labels


def _make_multispecies_trajectories(
    n_per_species: int = 20,
    n_species: int = 3,
    seq_len: int = 24,
    n_features: int = 16,
    seed: int = 0,
) -> Tuple[np.ndarray, List[int]]:
    """Generate smooth synthetic multi-species latent trajectories with 2 dead dims."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, seq_len)
    trajs = []
    sids: List[int] = []
    for sid in range(n_species):
        center = rng.normal(loc=sid * 4.0, scale=0.5, size=(1, n_features))
        for _ in range(n_per_species):
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_features))
            freq = 0.5 + 0.3 * sid
            noise = rng.normal(scale=0.05, size=(seq_len, n_features))
            seq = center + np.sin(freq * t[:, None] + phase) + noise
            # Include 2 dead (zero-variance) latent dimensions to verify safety
            seq[:, -2:] = 0.0
            trajs.append(seq)
            sids.append(sid)
    return np.stack(trajs, axis=0), sids


def _base_dm_args(with_datareaders: bool = True) -> Dict[str, Any]:
    """Build a minimal datamodule_args dictionary for TimeseriesDataAnalyser."""
    dm_args: Dict[str, Any] = {
        "dataset_type": "ATOMISTIC_DARTS",
        "dataset_args": {
            "context_length": 16,
            "prediction_length": 8,
        },
    }
    if with_datareaders:
        dm_args["datareaders"] = [
            {"name": "aspirin", "species_id": 0},
            {"name": "benzene", "species_id": 1},
            {"name": "ethanol", "species_id": 2},
        ]
    return dm_args


def test_default_flags_backward_compatibility(tmp_path: Path) -> None:
    """Default configuration generates only legacy plots and none of plots 1-5."""
    arr, sids = _make_multispecies_trajectories(n_per_species=10, n_species=2, seed=1)
    ds = _StubTimeseriesDataset(arr, species_ids=sids)

    analyser = TimeseriesDataAnalyser(
        args={
            "datamodule_args": _base_dm_args(with_datareaders=True),
            "datamodule_labels_list": ["dummy"],
            "max_features": 4,
            "n_samples": 3,
        },
        run_dir=str(tmp_path),
    )
    analyser.write_data(ds, label="train")

    out = Path(analyser.outpath)
    assert (out / "trajectories_train.png").is_file()
    assert (out / "timeseries_train.png").is_file()
    assert (out / "histograms_train.png").is_file()

    for new_name in (
        "temporal_diagnostics_train.png",
        "latent_embedding_pca_train.png",
        "species_pc_trajectories_train.png",
        "variance_spectrum_train.png",
        "scale_audit_train.png",
    ):
        assert not (out / new_name).exists()


def test_multispecies_five_plots_and_shared_pca(tmp_path: Path) -> None:
    """All 5 diagnostic plots render cleanly across train/val and share the train PCA basis."""
    train_arr, train_sids = _make_multispecies_trajectories(
        n_per_species=20, n_species=3, seq_len=24, n_features=16, seed=10
    )
    val_arr, val_sids = _make_multispecies_trajectories(
        n_per_species=8, n_species=3, seq_len=24, n_features=16, seed=20
    )
    train_ds = _StubTimeseriesDataset(train_arr, species_ids=train_sids)
    val_ds = _StubTimeseriesDataset(val_arr, species_ids=val_sids)

    analyser = TimeseriesDataAnalyser(
        args={
            "datamodule_args": _base_dm_args(with_datareaders=True),
            "datamodule_labels_list": ["dummy"],
            "max_features": 4,
            "n_samples": 3,
            "plot_trajectories": True,
            "plot_timeseries": False,
            "plot_histograms": False,
            "plot_temporal_diagnostics": True,
            "plot_latent_embedding": True,
            "plot_species_pc_trajectories": True,
            "plot_variance_spectrum": True,
            "plot_scale_audit": True,
            "n_pcs": 3,
            "n_embedding_trajectories": 2,
            "embedding_method": "pca",
        },
        run_dir=str(tmp_path),
    )

    analyser.write_data(train_ds, label="train")
    assert analyser._species_names_map == {0: "aspirin", 1: "benzene", 2: "ethanol"}
    assert analyser._resolve_chunk_lengths() == (16, 8, 1)
    train_pca = analyser._shared_pca_2d
    assert train_pca is not None
    train_components = train_pca.components_.copy()

    analyser.write_data(val_ds, label="val")
    assert analyser._shared_pca_2d is train_pca
    np.testing.assert_array_equal(analyser._shared_pca_2d.components_, train_components)

    out = Path(analyser.outpath)
    for split in ("train", "val"):
        for stem in (
            "trajectories",
            "temporal_diagnostics",
            "latent_embedding_pca",
            "species_pc_trajectories",
            "variance_spectrum",
            "scale_audit",
        ):
            img = out / f"{stem}_{split}.png"
            assert img.is_file() and img.stat().st_size > 0, f"Missing or empty {img}"


def test_single_species_fallback_without_species_id(tmp_path: Path) -> None:
    """All 5 diagnostic plots work cleanly when dataset has no species_id metadata."""
    arr, _ = _make_multispecies_trajectories(
        n_per_species=12, n_species=1, seq_len=20, n_features=8, seed=42
    )
    ds = _StubTimeseriesDataset(arr, species_ids=None)

    analyser = TimeseriesDataAnalyser(
        args={
            "datamodule_args": _base_dm_args(with_datareaders=False),
            "datamodule_labels_list": ["dummy"],
            "plot_trajectories": False,
            "plot_timeseries": False,
            "plot_histograms": False,
            "plot_temporal_diagnostics": True,
            "plot_latent_embedding": True,
            "plot_species_pc_trajectories": True,
            "plot_variance_spectrum": True,
            "plot_scale_audit": True,
        },
        run_dir=str(tmp_path),
    )
    analyser.write_data(ds, label="test")

    out = Path(analyser.outpath)
    for stem in (
        "temporal_diagnostics",
        "latent_embedding_pca",
        "species_pc_trajectories",
        "variance_spectrum",
        "scale_audit",
    ):
        img = out / f"{stem}_test.png"
        assert img.is_file() and img.stat().st_size > 0, f"Missing or empty {img}"


def test_topology_dict_label_slices_histograms(tmp_path: Path) -> None:
    """TimeseriesDataAnalyser reconstructs TOPOLOGY dict labels and plots bond/angle/dihedral histograms."""
    rng = np.random.default_rng(7)
    n_seq, seq_len, n_feat = 10, 24, 8
    arr = rng.normal(size=(n_seq, seq_len, n_feat))
    total_frames = n_seq * seq_len
    bonds = rng.normal(loc=1.40, scale=0.03, size=(total_frames, 3))
    angles = rng.normal(loc=2.09, scale=0.04, size=(total_frames, 4))
    dih = rng.uniform(-np.pi, np.pi, size=(total_frames, 5))
    lbl_2d = np.concatenate([bonds, angles, np.cos(dih), np.sin(dih)], axis=1)
    lbl_flat = lbl_2d.reshape(n_seq, seq_len * lbl_2d.shape[1])

    ds = _StubTimeseriesDataset(arr, labels=lbl_flat, species_ids=[2] * n_seq)
    ds.dict_label_slices = {
        "bonds": (0, 3),
        "angles": (3, 7),
        "cos_torsions": (7, 12),
        "sin_torsions": (12, 17),
    }
    ds.dict_label_total_width = 17

    analyser = TimeseriesDataAnalyser(
        args={
            "datamodule_args": _base_dm_args(with_datareaders=True),
            "datamodule_labels_list": ["bonds", "angles", "cos_torsions", "sin_torsions"],
            "parallel": False,
            "plot_trajectories": False,
            "plot_timeseries": False,
            "plot_histograms": False,
            "plot_temporal_diagnostics": True,
            "plot_scale_audit": True,
            "labels_selection": {
                "bonds": "bonds",
                "angles": "angles",
                "dihedrals_cos": "cos_torsions",
                "dihedrals_sin": "sin_torsions",
            },
            "plots_hist_cb": [
                {"name": "hist_bond_lengths", "x": "bonds", "xlabel": "Bond Length (Å)", "bins": 30},
                {"name": "hist_bond_angles", "x": "angles", "xlabel": "Bond Angle (rad)", "bins": 30},
                {"name": "hist_dihedrals", "x": "dihedrals", "xlabel": "Dihedral Angle (rad)", "angles": True, "bins": 30},
            ],
        },
        run_dir=str(tmp_path),
    )
    analyser.write_data(ds, label="predict")

    out = Path(analyser.outpath)
    for fname in (
        "hist_bond_lengths_predict.png",
        "hist_bond_angles_predict.png",
        "hist_dihedrals_predict.png",
        "temporal_diagnostics_predict.png",
        "scale_audit_predict.png",
    ):
        img = out / fname
        assert img.is_file() and img.stat().st_size > 0, f"Missing or empty {img}"


def test_per_element_topology_histograms_grid_and_dedup(tmp_path: Path) -> None:
    """per_element=True deduplicates bidirectional angle/dihedral pairs and renders grids & files."""
    rng = np.random.default_rng(11)
    n_seq, seq_len, n_feat = 8, 24, 6
    arr = rng.normal(size=(n_seq, seq_len, n_feat))
    total_frames = n_seq * seq_len

    bonds = rng.normal(loc=1.40, scale=0.03, size=(total_frames, 3))
    # Duplicate each angle and dihedral consecutively (mimicking angle_and_torsion_edges)
    angles_uniq = rng.normal(loc=2.09, scale=0.04, size=(total_frames, 2))
    angles = np.repeat(angles_uniq, 2, axis=1)
    dih_uniq = rng.uniform(-np.pi, np.pi, size=(total_frames, 2))
    dih = np.repeat(dih_uniq, 2, axis=1)

    lbl_2d = np.concatenate([bonds, angles, np.cos(dih), np.sin(dih)], axis=1)
    lbl_flat = lbl_2d.reshape(n_seq, seq_len * lbl_2d.shape[1])

    ds = _StubTimeseriesDataset(arr, labels=lbl_flat, species_ids=[4] * n_seq)
    ds.dict_label_slices = {
        "bonds": (0, 3),
        "angles": (3, 7),
        "cos_torsions": (7, 11),
        "sin_torsions": (11, 15),
    }
    ds.dict_label_total_width = 15

    analyser = TimeseriesDataAnalyser(
        args={
            "datamodule_args": _base_dm_args(with_datareaders=True),
            "datamodule_labels_list": ["bonds", "angles", "cos_torsions", "sin_torsions"],
            "parallel": False,
            "plot_trajectories": False,
            "plot_timeseries": False,
            "plot_histograms": False,
            "labels_selection": {
                "bonds": "bonds",
                "angles": "angles",
                "dihedrals_cos": "cos_torsions",
                "dihedrals_sin": "sin_torsions",
            },
            "plots_hist_cb": [
                {
                    "name": "hist_bond_lengths",
                    "x": "bonds",
                    "xlabel": "Bond Length (Å)",
                    "per_element": True,
                    "per_element_layout": "both",
                    "bins": 25,
                },
                {
                    "name": "hist_bond_angles",
                    "x": "angles",
                    "xlabel": "Bond Angle (rad)",
                    "per_element": True,
                    "per_element_layout": "both",
                    "bins": 25,
                },
                {
                    "name": "hist_dihedrals",
                    "x": "dihedrals",
                    "xlabel": "Dihedral Angle (rad)",
                    "angles": True,
                    "per_element": True,
                    "per_element_layout": "grid",
                    "bins": 25,
                },
            ],
        },
        run_dir=str(tmp_path),
    )
    analyser.write_data(ds, label="predict")

    out = Path(analyser.outpath)
    assert (out / "hist_bond_lengths_per_element_predict.png").is_file()
    assert (out / "hist_bond_angles_per_element_predict.png").is_file()
    assert (out / "hist_dihedrals_per_element_predict.png").is_file()
    # 3 bonds, and 4 angle cols deduplicated -> 2 unique individual files
    assert len(list((out / "hist_bond_lengths_elements").glob("*.png"))) == 3
    assert len(list((out / "hist_bond_angles_elements").glob("*.png"))) == 2
