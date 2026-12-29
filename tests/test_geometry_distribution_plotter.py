"""Unit tests for one-hot species covariates, predictor warmup/rollout, and GeometryDistributionPlotter."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ase
import matplotlib
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")

from surrogate_dynamics.datasets.atomistic_darts import AtomisticDarts
from surrogate_dynamics.predictor import (
    extract_warmup_context_from_datamodule,
    validate_plotters_for_prediction,
)
from surrogate_dynamics.propagators.base import AutoregressivePropagatorBase
from surrogate_dynamics.testplotters.geometry_distribution import (
    GeometryDistributionPlotter,
    circular_wasserstein_1d,
    histogram_jsd,
)


class _StubDecoder(nn.Module):
    """Stub multi-species decoder mapping latent vectors directly to bonds/angles/dihedrals."""

    def __init__(self, shift_bonds: float = 0.0) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.shift_bonds = shift_bonds
        self.seen_species_ids: List[int] = []

    def get_decoded(
        self, latent: torch.Tensor, species_id: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        if species_id is not None:
            self.seen_species_ids.extend(
                int(x) for x in species_id.detach().cpu().view(-1).tolist()
            )
        # First 2 dims = bonds, next 2 dims = angles, next 2 dims = dihedral angle (rad)
        bonds = latent[:, 0:2] + self.shift_bonds
        angles = latent[:, 2:4]
        dih = latent[:, 4:6]
        return {
            "bond_dist": bonds,
            "angle": angles,
            "dihedral_cos": torch.cos(dih),
            "dihedral_sin": torch.sin(dih),
        }


class _StubPredictDataset:
    """Stub dataset mimicking AtomisticDarts with predict_data and TOPOLOGY dict_label_slices."""

    def __init__(
        self,
        latents_3d: np.ndarray,
        species_id: int = 2,
        include_topology_labels: bool = True,
    ) -> None:
        self._latents = np.asarray(latents_3d, dtype=np.float64)
        n_seq, seq_len, _ = self._latents.shape
        flat = self._latents.reshape(n_seq * seq_len, -1)

        if include_topology_labels:
            bonds = flat[:, 0:2]
            angles = flat[:, 2:4]
            cos_t = np.cos(flat[:, 4:6])
            sin_t = np.sin(flat[:, 4:6])
            sid_col = np.full((n_seq * seq_len, 1), float(species_id), dtype=np.float64)
            lbl_2d = np.concatenate([bonds, angles, cos_t, sin_t, sid_col], axis=1)
            self._labels = lbl_2d.reshape(n_seq, seq_len * lbl_2d.shape[1])
            self.dict_label_slices = {
                "bonds": (0, 2),
                "angles": (2, 4),
                "cos_torsions": (4, 6),
                "sin_torsions": (6, 8),
                "species_id": (8, 9),
            }
            self.dict_label_total_width = 9
        else:
            self._labels = np.full((n_seq, seq_len), float(species_id), dtype=np.float64)
            self.dict_label_slices = {}
            self.dict_label_total_width = 0

        onehot = np.zeros(10, dtype=np.float64)
        onehot[species_id] = 1.0
        self.samples: List[Dict[str, torch.Tensor]] = []
        for i in range(n_seq):
            self.samples.append({
                "past_target": torch.tensor(self._latents[i, :16], dtype=torch.float64),
                "future_target": torch.tensor(self._latents[i, 16:], dtype=torch.float64),
                "static_covariates": torch.tensor(onehot, dtype=torch.float64),
                "species_id": torch.tensor(species_id, dtype=torch.long),
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        return self.samples[idx], torch.tensor(self._labels[idx], dtype=torch.float64)

    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._latents, self._labels


class _StubPredictDataModule:
    """Stub single-species DataModule with empty train/val/test and non-empty predict_data."""

    def __init__(self, predict_ds: _StubPredictDataset, species_id: int = 2) -> None:
        self.train_data: List[Any] = []
        self.val_data: List[Any] = []
        self.test_data: List[Any] = []
        self.predict_data = predict_ds
        self._species_id = species_id

    def setup(self, stage: Optional[str] = None) -> None:
        pass

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_data, batch_size=4)

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(self.predict_data, batch_size=4, shuffle=False)

    def get_species_ids(self) -> List[int]:
        return [self._species_id]

    def get_species_names(self) -> List[str]:
        return ["benzene"]


class _StaticCovRecordingPropagator(AutoregressivePropagatorBase):
    """Propagator stub recording static_cov forwarded by AutoregressivePropagatorBase.rollout."""

    _IDENTIFIER = "STATIC_COV_RECORDER"
    _REQUIRED_ARGS = ["target_dim", "context_length", "prediction_length"]
    _OPTIONAL_ARGS = AutoregressivePropagatorBase._OPTIONAL_ARGS.copy()

    def __init__(self, args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        super().__init__(args=args, **kwargs)
        self.linear = nn.Linear(self.target_dim, self.target_dim)
        self.received_static_covs: List[Optional[torch.Tensor]] = []

    def get_context_length(self) -> int:
        return self.context_length

    def get_prediction_length(self) -> int:
        return self.prediction_length

    def forward(self, data: Any) -> Tuple[Any, Any, Dict[str, Any]]:
        return data, data, {}

    def _rollout_step(self, context: torch.Tensor, **kwargs) -> torch.Tensor:
        self.received_static_covs.append(kwargs.get("static_cov"))
        return context[:, -1:, :].repeat(1, self.prediction_length, 1)

    def _default_point_prediction(self, raw: torch.Tensor) -> torch.Tensor:
        return raw

    def get_norm_len(self) -> int:
        return self.target_dim

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_circular_wasserstein_and_jsd_properties() -> None:
    """Circular W1 is invariant to -pi/+pi branch cut and JSD is 0 for identical samples."""
    a = np.full(100, -np.pi + 0.05)
    b = np.full(100, np.pi - 0.05)
    assert circular_wasserstein_1d(a, a) == pytest.approx(0.0, abs=1e-12)
    assert circular_wasserstein_1d(a, b) == pytest.approx(0.10, abs=1e-6)
    assert circular_wasserstein_1d(np.zeros(50), np.full(50, np.pi)) == pytest.approx(
        np.pi, abs=1e-6
    )

    rng = np.random.default_rng(7)
    x = rng.normal(loc=1.4, scale=0.05, size=500)
    assert histogram_jsd(x, x) == pytest.approx(0.0, abs=1e-12)
    y = rng.normal(loc=5.0, scale=0.05, size=500)
    assert histogram_jsd(x, y) > 0.65


def test_atomistic_darts_onehot_static_covariates_and_dict_label_slices() -> None:
    """AtomisticDarts encodes 10-D one-hot species static_covariates and preserves label slices."""
    n_seq, seq_len = 3, 6
    structures: List[ase.Atoms] = []
    for seq_i in range(n_seq):
        sid = 2  # benzene
        for _ in range(seq_len):
            atoms = ase.Atoms("HH", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
            atoms.info["species_id"] = sid
            structures.append(atoms)

    total_frames = n_seq * seq_len
    dict_labels = {
        "bonds": torch.ones((total_frames, 2), dtype=torch.float64),
        "angles": torch.full((total_frames, 3), 2.0, dtype=torch.float64),
        "cos_torsions": torch.ones((total_frames, 4), dtype=torch.float64),
        "sin_torsions": torch.zeros((total_frames, 4), dtype=torch.float64),
        "species_id": torch.full((total_frames,), 2.0, dtype=torch.float64),
    }

    ds = AtomisticDarts(
        structures=structures,
        labels=dict_labels,
        args={
            "feature_dataset": "POSITIONS",
            "context_length": 4,
            "prediction_length": 2,
            "sequence_length": seq_len,
            "species_covariate_encoding": "onehot",
            "num_species": 10,
        },
    )

    assert ds.get_feature_dims()["static_covariates_dim"] == 10
    sc = ds.samples[0]["static_covariates"].detach().cpu().numpy()
    expected = np.zeros(10, dtype=np.float64)
    expected[2] = 1.0
    np.testing.assert_allclose(sc, expected)

    assert ds.dict_label_slices == {
        "bonds": (0, 2),
        "angles": (2, 5),
        "cos_torsions": (5, 9),
        "sin_torsions": (9, 13),
        "species_id": (13, 14),
    }
    assert ds.dict_label_total_width == 14


def test_predictor_extract_warmup_context_prefers_predict_data_and_forwards_static_cov() -> None:
    """extract_warmup_context_from_datamodule handles test_size=0 and forwards static_cov."""
    rng = np.random.default_rng(1)
    latents = rng.normal(size=(5, 24, 6))
    dm = _StubPredictDataModule(_StubPredictDataset(latents, species_id=2), species_id=2)

    warmup, static_cov, species_id = extract_warmup_context_from_datamodule(
        dm, context_length=16
    )
    assert warmup.shape == (1, 16, 6)
    assert static_cov is not None and static_cov.shape == (1, 10)
    assert float(static_cov[0, 2].item()) == 1.0
    assert species_id == 2

    model = _StaticCovRecordingPropagator(
        args={"target_dim": 6, "context_length": 16, "prediction_length": 8}
    )
    traj = model.rollout(warmup=warmup, n_steps=16, static_cov=static_cov)
    assert traj.shape == (16, 6)
    assert len(model.received_static_covs) == 2
    assert model.received_static_covs[0] is not None
    assert model.received_static_covs[0].shape == (1, 10)


def test_geometry_distribution_plotter_raw_topology_and_shifted_metrics(
    tmp_path: Path,
) -> None:
    """GeometryDistributionPlotter computes exact W1/JSD/KS and writes overlay, drift, and JSON."""
    rng = np.random.default_rng(42)
    n_seq, seq_len = 15, 24
    latents = np.zeros((n_seq, seq_len, 6), dtype=np.float64)
    latents[:, :, 0:2] = rng.normal(loc=1.40, scale=0.04, size=(n_seq, seq_len, 2))
    latents[:, :, 2:4] = rng.normal(loc=2.09, scale=0.05, size=(n_seq, seq_len, 2))
    latents[:, :, 4:6] = rng.uniform(low=-np.pi, high=np.pi, size=(n_seq, seq_len, 2))

    dm = _StubPredictDataModule(
        _StubPredictDataset(latents, species_id=2, include_topology_labels=True),
        species_id=2,
    )
    pred_rollout = latents.reshape(-1, 6)  # identical distribution -> W1=0 before shift

    # 1. Identical distribution with reference_mode="both"
    stub_exact = _StubDecoder(shift_bonds=0.0)
    plotter_exact = GeometryDistributionPlotter(
        args={
            "embedding_model": stub_exact,
            "datamodule": dm,
            "reference_split": "predict",
            "reference_mode": "both",
            "decode_batch_size": 128,
            "n_drift_windows": 3,
        },
        run_dir=str(tmp_path / "exact"),
    )
    validate_plotters_for_prediction([
        {"tester_type": "GEOMETRY_DISTRIBUTION", "tester_args": {"reference_split": "predict"}}
    ])
    plotter_exact.plot(
        data=None,
        latent=None,
        pred=pred_rollout,
        labels={},
        meta={"species_id": np.full(len(pred_rollout), 2, dtype=np.int64)},
    )

    assert set(stub_exact.seen_species_ids) == {2}
    assert plotter_exact.metrics_dict["geom_bonds_w1"] == pytest.approx(0.0, abs=1e-10)
    assert plotter_exact.metrics_dict["geom_angles_w1"] == pytest.approx(0.0, abs=1e-10)
    assert plotter_exact.metrics_dict["geom_dihedrals_w1"] == pytest.approx(0.0, abs=1e-10)
    assert plotter_exact.metrics_dict["geom_bonds_jsd"] == pytest.approx(0.0, abs=1e-10)

    out_dir = Path(plotter_exact.outpath)
    assert (out_dir / "geometry_distributions_overlay.png").is_file()
    assert (out_dir / "geometry_rollout_drift.png").is_file()
    assert (out_dir / "per_element_bonds_overlay.png").is_file()
    assert (out_dir / "per_element_angles_overlay.png").is_file()
    assert (out_dir / "per_element_dihedrals_overlay.png").is_file()
    assert (out_dir / "geometry_evaluation_summary.png").is_file()
    json_file = out_dir / "geometry_distribution_metrics.json"
    assert json_file.is_file()
    summary = json.loads(json_file.read_text())
    assert summary["species"] == "benzene"
    assert "raw_topology" in summary["metrics"]
    assert "decoded_latent" in summary["metrics"]
    assert summary["aggregated"]["overall"]["overall_js_sim"] == pytest.approx(1.0, abs=1e-6)
    assert len(summary["per_element"]["bonds"]) == 2
    assert len(summary["per_element"]["angles"]) == 2
    assert len(summary["per_element"]["dihedrals"]) == 2

    # 2. Shifted bond distribution (+0.25 A) -> W1 == 0.25 and lowered JS similarity
    stub_shifted = _StubDecoder(shift_bonds=0.25)
    plotter_shifted = GeometryDistributionPlotter(
        args={
            "embedding_model": stub_shifted,
            "datamodule": dm,
            "reference_split": "auto",
            "reference_mode": "raw_topology",
        },
        run_dir=str(tmp_path / "shifted"),
    )
    plotter_shifted.plot(
        data=None,
        latent=None,
        pred=pred_rollout,
        labels={},
        meta={"species_id": np.full(len(pred_rollout), 2, dtype=np.int64)},
    )
    assert plotter_shifted.metrics_dict["geom_bonds_w1"] == pytest.approx(0.25, abs=1e-6)
    assert plotter_shifted.metrics_dict["geom_bonds_mean_diff"] == pytest.approx(0.25, abs=1e-6)
    assert plotter_shifted.metrics_dict["geom_elem_bonds_mean_w1"] == pytest.approx(0.25, abs=1e-6)
    assert plotter_shifted.metrics_dict["geom_elem_bonds_mean_js_sim"] < 0.5
    assert plotter_shifted.metrics_dict["geom_elem_angles_mean_js_sim"] == pytest.approx(1.0, abs=1e-6)


def test_per_element_dedup_and_automorphism_alignment(tmp_path: Path) -> None:
    """Global automorphism alignment recovers W1~0 when symmetric bonds are swapped."""
    from types import SimpleNamespace

    rng = np.random.default_rng(99)
    n_frames = 200
    # Two distinct bond distributions (e.g. symmetric pair swapped by decoder)
    b0 = rng.normal(loc=1.25, scale=0.02, size=(n_frames, 1))
    b1 = rng.normal(loc=1.45, scale=0.02, size=(n_frames, 1))
    a0 = rng.normal(loc=2.05, scale=0.03, size=(n_frames, 1))
    d0 = rng.normal(loc=0.0, scale=0.1, size=(n_frames, 1))

    ref_bonds = np.concatenate([b0, b1], axis=1)
    # Duplicate angle and dihedral pairs (width 2 -> deduplicates to 1)
    ref_angles = np.repeat(a0, 2, axis=1)
    ref_dih = np.repeat(d0, 2, axis=1)

    class _SwappedDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1, dtype=torch.float64))
            # Provide automorphism aligner with identity [0, 1] and swap [1, 0]
            self.automorphism_aligner = SimpleNamespace(
                _get_species_perms=lambda sid: {
                    "bond_perm": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
                    "angle_perm": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
                    "torsion_perm": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
                }
            )
            self.decoder_net = SimpleNamespace(
                is_multispecies=True,
                species_bond_index={4: np.array([[0, 1], [1, 2]])},
                species_angle_index={4: np.array([[0, 1, 2], [0, 1, 2]])},
                species_torsion_index={4: np.array([[0, 1, 2, 3], [0, 1, 2, 3]])},
            )

        def get_decoded(self, latent: torch.Tensor, species_id: Optional[torch.Tensor] = None):
            # Intentionally return bonds SWAPPED [b1, b0]
            return {
                "bond_dist": latent[:, [1, 0]],
                "angle": latent[:, 2:4],
                "dihedral_cos": torch.cos(latent[:, 4:6]),
                "dihedral_sin": torch.sin(latent[:, 4:6]),
            }

    latents = np.concatenate([ref_bonds, ref_angles, ref_dih], axis=1)  # (200, 6)
    lbl_2d = np.concatenate([ref_bonds, ref_angles, np.cos(ref_dih), np.sin(ref_dih)], axis=1)

    class _RefDS:
        def __init__(self) -> None:
            self.dict_label_slices = {
                "bonds": (0, 2),
                "angles": (2, 4),
                "cos_torsions": (4, 6),
                "sin_torsions": (6, 8),
            }
            self.dict_label_total_width = 8

        def __len__(self) -> int:
            return n_frames

        def get_data(self):
            return latents, lbl_2d

    dm = SimpleNamespace(
        predict_data=_RefDS(),
        test_data=[],
        val_data=[],
        train_data=[],
        get_species_ids=lambda: [4],
        get_species_names=lambda: ["malonaldehyde"],
    )

    plotter = GeometryDistributionPlotter(
        args={
            "embedding_model": _SwappedDecoder(),
            "datamodule": dm,
            "reference_split": "predict",
            "reference_mode": "raw_topology",
            "align_automorphisms": True,
            "deduplicate_pairs": True,
        },
        run_dir=str(tmp_path / "aut_align"),
    )
    plotter.plot(
        data=None,
        latent=None,
        pred=latents,
        labels={},
        meta={"species_id": np.full(n_frames, 4, dtype=np.int64)},
    )

    summary = json.loads((Path(plotter.outpath) / "geometry_distribution_metrics.json").read_text())
    assert summary["selected_automorphism_index"] == 1
    assert summary["aggregated"]["bonds"]["mean_w1"] == pytest.approx(0.0, abs=1e-10)
    assert summary["aggregated"]["overall"]["overall_js_sim"] == pytest.approx(1.0, abs=1e-6)
    # Deduplicated: 2 bonds, 1 unique angle, 1 unique dihedral
    assert len(summary["per_element"]["bonds"]) == 2
    assert len(summary["per_element"]["angles"]) == 1
    assert len(summary["per_element"]["dihedrals"]) == 1
    assert summary["per_element"]["bonds"][0]["label"] == "Bond 0 (0-1)"
