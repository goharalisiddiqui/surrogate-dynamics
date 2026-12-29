"""Unit tests for TimeseriesSimplePlotter decoded_values configuration."""

from pathlib import Path
from typing import Dict, Optional

import matplotlib
import numpy as np
import pytest
import torch
import torch.nn as nn

matplotlib.use("Agg")

from surrogate_dynamics.testplotters.simple import TimeseriesSimplePlotter


class _StubBGE(nn.Module):
    """Lightweight multi-species decoder stub recording call batch sizes."""

    def __init__(self, max_bonds: int = 4, scale: float = 1.0) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.max_bonds = max_bonds
        self.scale = scale
        self.call_sizes = []

    def get_decoded(
        self, latent: torch.Tensor, species_id: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        bsz = int(latent.shape[0])
        self.call_sizes.append(bsz)
        bonds = latent[:, : self.max_bonds].clone() * self.scale
        angles = latent[:, : self.max_bonds].clone() * 0.5
        cos_d = torch.cos(latent[:, : self.max_bonds])
        sin_d = torch.sin(latent[:, : self.max_bonds])
        if species_id is not None:
            mask = species_id.view(-1) == 0
            bonds[mask, -1] = float("nan")
            angles[mask, -1] = float("nan")
            cos_d[mask, -1] = float("nan")
            sin_d[mask, -1] = float("nan")
        return {
            "bond_dist": bonds,
            "angle": angles,
            "dihedral_cos": cos_d,
            "dihedral_sin": sin_d,
        }


class _StubDataset:
    def __init__(self, embedding_model: Optional[nn.Module]) -> None:
        self.embedding_model = embedding_model


class _StubDataModule:
    def __init__(self, embedding_model: Optional[nn.Module]) -> None:
        self._ds = _StubDataset(embedding_model)

    def get_any_dataset(self) -> _StubDataset:
        return self._ds


def test_decoded_values_datamodule_fallback_and_parity_plots(tmp_path: Path) -> None:
    """decoded_values resolves embedding_model from datamodule, chunks decoding, and plots."""
    rng = np.random.default_rng(0)
    n_seq, t_out, d_lat = 6, 4, 8
    pred = rng.normal(size=(n_seq * t_out, d_lat))
    future_target = rng.normal(size=(n_seq, t_out, d_lat))
    species_ids = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)

    stub = _StubBGE(max_bonds=4)
    plotter = TimeseriesSimplePlotter(
        args={
            "datamodule": _StubDataModule(stub),
            "decoded_values": [
                {
                    "source_dict": "meta",
                    "source_key": "future_target",
                    "decode_batch_size": 10,
                    "selection": {
                        "true_bonds": "bond_dist",
                        "true_dihedrals_cos": "dihedral_cos",
                        "true_dihedrals_sin": "dihedral_sin",
                    },
                },
                {
                    "source_dict": "pred",
                    "source_key": None,
                    "decode_batch_size": 10,
                    "selection": {
                        "pred_bonds": "bond_dist",
                        "pred_dihedrals_cos": "dihedral_cos",
                        "pred_dihedrals_sin": "dihedral_sin",
                    },
                },
            ],
            "plots_2dscatter_cb": [
                {
                    "name": "true_vs_pred_bonds",
                    "x": "true_bonds",
                    "y": "pred_bonds",
                    "diagonal": True,
                    "group_by": "species_id",
                    "group_names": {0: "aspirin", 1: "benzene"},
                },
                {
                    "name": "true_vs_pred_dihedrals",
                    "x": "true_dihedrals",
                    "y": "pred_dihedrals",
                    "angles": True,
                    "diagonal": True,
                    "group_by": "species_id",
                },
            ],
        },
        run_dir=str(tmp_path),
    )

    plotter.plot(
        data=None,
        latent=None,
        pred=pred,
        labels={"species_id": species_ids},
        meta={"future_target": future_target},
    )

    assert stub.call_sizes == [10, 10, 4, 10, 10, 4]
    assert plotter.vals["true_bonds"].shape == (n_seq * t_out, 4)
    assert plotter.vals["pred_bonds"].shape == (n_seq * t_out, 4)
    assert plotter.vals["species_id"].shape == (n_seq * t_out,)
    assert np.isnan(plotter.vals["true_bonds"][plotter.vals["species_id"] == 0, -1]).all()

    out = Path(plotter.outpath)
    assert (out / "true_vs_pred_bonds.png").is_file()
    assert (out / "true_vs_pred_dihedrals.png").is_file()


def test_decoded_values_per_block_embedding_override(tmp_path: Path) -> None:
    """Each decoded_values block can supply its own embedding_model without a datamodule."""
    pred = np.ones((4, 6), dtype=np.float64)
    stub_a = _StubBGE(max_bonds=2, scale=2.0)
    stub_b = _StubBGE(max_bonds=2, scale=5.0)

    plotter = TimeseriesSimplePlotter(
        args={
            "decoded_values": [
                {
                    "source_dict": "meta",
                    "source_key": "future_target",
                    "embedding_model": stub_a,
                    "selection": {"a_bonds": "bond_dist"},
                },
                {
                    "source_dict": "pred",
                    "embedding_model": stub_b,
                    "selection": {"b_bonds": "bond_dist"},
                },
            ],
        },
        run_dir=str(tmp_path),
    )
    plotter.plot(
        data=None,
        latent=None,
        pred=pred,
        labels=None,
        meta={"future_target": pred},
    )

    np.testing.assert_allclose(plotter.vals["a_bonds"], 2.0)
    np.testing.assert_allclose(plotter.vals["b_bonds"], 5.0)


def test_decoded_values_errors_without_embedding_or_datamodule(tmp_path: Path) -> None:
    """Raises ValueError when neither embedding_model nor datamodule provides a decoder."""
    with pytest.raises(ValueError, match="embedding_model"):
        TimeseriesSimplePlotter(
            args={
                "decoded_values": [
                    {
                        "source_dict": "pred",
                        "selection": {"pred_bonds": "bond_dist"},
                    }
                ],
            },
            run_dir=str(tmp_path),
        )


def test_decoded_values_errors_on_duplicate_names_and_bad_source_key(
    tmp_path: Path,
) -> None:
    """Rejects duplicate output variable names and non-null source_key on plain arrays."""
    stub = _StubBGE(max_bonds=2)
    plotter_dup = TimeseriesSimplePlotter(
        args={
            "embedding_model": stub,
            "decoded_values": [
                {"source_dict": "pred", "selection": {"same_name": "bond_dist"}},
                {
                    "source_dict": "meta",
                    "source_key": "future_target",
                    "selection": {"same_name": "bond_dist"},
                },
            ],
        },
        run_dir=str(tmp_path / "dup"),
    )
    arr = np.ones((4, 6), dtype=np.float64)
    with pytest.raises(ValueError, match="Duplicate variable name"):
        plotter_dup._extract_decoded_values(
            sources={"pred": arr, "meta": {"future_target": arr}}
        )

    plotter_bad_key = TimeseriesSimplePlotter(
        args={
            "embedding_model": stub,
            "decoded_values": [
                {
                    "source_dict": "pred",
                    "source_key": "UNKNOWN",
                    "selection": {"pred_bonds": "bond_dist"},
                }
            ],
        },
        run_dir=str(tmp_path / "badkey"),
    )
    with pytest.raises(ValueError, match="not a dict"):
        plotter_bad_key._extract_decoded_values(sources={"pred": arr})


def test_legacy_decode_selection_backward_compatibility(tmp_path: Path) -> None:
    """Legacy decode_selection continues decoding only pred and ignoring meta."""
    pred = np.random.default_rng(1).normal(size=(8, 6))
    stub = _StubBGE(max_bonds=3)
    plotter = TimeseriesSimplePlotter(
        args={
            "embedding_model": stub,
            "decode_selection": {"pred_bonds": ["bond_dist", 0]},
            "plots_2dscatter_cb": [],
        },
        run_dir=str(tmp_path),
    )
    plotter.plot(
        data=None,
        latent=None,
        pred=pred,
        labels={"species_id": np.array([0, 1])},
        meta={"future_target": np.zeros((2, 4, 6))},
    )
    assert stub.call_sizes == [8]
