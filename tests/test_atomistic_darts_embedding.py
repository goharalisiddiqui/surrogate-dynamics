"""Unit tests for batched multi-worker PyG embedding and memory cleanup in AtomisticDarts."""

import ase
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool

from surrogate_dynamics.datasets.atomistic_darts import AtomisticDarts


class _DummyPyGEncoder(nn.Module):
    """Minimal batched PyG encoder exposing get_latent(batch)."""

    def __init__(self, in_dim: int = 3, out_dim: int = 8):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def get_latent(self, data):
        h = self.lin(data.x)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(h.shape[0], dtype=torch.long, device=h.device)
        return global_mean_pool(h, batch)


@pytest.mark.unit
def test_atomistic_darts_batched_pyg_embedding_matches_sequential():
    """Verify batched PyG DataLoader embedding matches single-frame encoding and drops feature_dataset_instance."""
    rng = np.random.default_rng(11)
    numbers = [6, 6, 6, 8]
    bonds = [(0, 1), (1, 2), (2, 3)]
    n_seqs = 4
    seq_len = 8
    structures = []
    for _ in range(n_seqs * seq_len):
        s = ase.Atoms(numbers=numbers, positions=rng.normal(0.0, 1.0, size=(4, 3)))
        s.info["bonds"] = bonds
        s.info["species_id"] = 2
        structures.append(s)

    torch.manual_seed(0)
    encoder = _DummyPyGEncoder(in_dim=3, out_dim=8).double().eval()

    ds_batched = AtomisticDarts(
        structures=structures,
        args={
            "feature_dataset": "BONDGRAPH",
            "feature_dataset_args": {"bond_indices": bonds},
            "context_length": 6,
            "prediction_length": 2,
            "sequence_length": seq_len,
            "embedding_layer": encoder,
            "embed_batch_size": 7,
            "embed_num_workers": 0,
            "embed_device": "cpu",
            "species_covariate_encoding": "onehot",
            "num_species": 5,
            "verbose": False,
        },
    )

    # feature_dataset_instance is released by default (keep_feature_dataset=False)
    assert ds_batched.feature_dataset_instance is None
    # embedding_model remains on CPU
    assert next(ds_batched.embedding_model.parameters()).device.type == "cpu"

    # Compare against single-frame encoding (embed_batch_size=1, keep_feature_dataset=True)
    ds_single = AtomisticDarts(
        structures=structures,
        args={
            "feature_dataset": "BONDGRAPH",
            "feature_dataset_args": {"bond_indices": bonds},
            "context_length": 6,
            "prediction_length": 2,
            "sequence_length": seq_len,
            "embedding_layer": encoder,
            "embed_batch_size": 1,
            "embed_num_workers": 0,
            "embed_device": "cpu",
            "keep_feature_dataset": True,
            "species_covariate_encoding": "onehot",
            "num_species": 5,
            "verbose": False,
        },
    )
    assert ds_single.feature_dataset_instance is not None

    arr_batched = ds_batched.get_data()[0]
    arr_single = ds_single.get_data()[0]
    assert arr_batched.shape == (n_seqs, seq_len, 8)
    assert np.allclose(arr_batched, arr_single, atol=1e-5)
