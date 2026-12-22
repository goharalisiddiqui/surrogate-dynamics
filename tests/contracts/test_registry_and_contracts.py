"""Registry integrity, LSP conformance, and plugin contract tests for surrogate-dynamics."""

import numpy as np
import pytest
import torch
from collective_encoder.common import registry
from collective_encoder.testing import (
    assert_class_lsp_conformance,
    assert_plugin_metadata_contract,
)

import surrogate_dynamics  # noqa: F401
from surrogate_dynamics.datasets.darts_timeseries import DartsTimeseriesDataset
from surrogate_dynamics.datasets.timeseries import TimeseriesDataset

PLUGIN_KINDS = (
    "models",
    "datasets",
    "datamodules",
    "datareaders",
    "datalabelers",
    "dataanalysers",
    "testplotters",
    "likelihoods",
)

REMOVED_LEGACY_MODELS = (
    "TFT",
    "TFT_V2",
    "TFT_LATENT",
    "BGE_TFT",
    "BGE_TFT_V2",
)


def _all_registered_pairs():
    pairs = []
    for kind in PLUGIN_KINDS:
        for name in registry.available(kind):
            pairs.append((kind, name))
    return pairs


def _surrogate_dynamics_registered_pairs():
    pairs = []
    for kind in PLUGIN_KINDS:
        if kind == "likelihoods":
            continue
        for name in registry.available(kind):
            entry = registry._REGISTRY[kind][name]
            src = getattr(entry, "source", "")
            if isinstance(src, str) and src.startswith("surrogate_dynamics."):
                pairs.append((kind, name))
    return pairs


@pytest.mark.contract
@pytest.mark.parametrize("legacy_name", REMOVED_LEGACY_MODELS)
def test_legacy_broken_tft_models_removed(legacy_name: str) -> None:
    """Broken legacy TFT propagators must not be registered."""
    assert legacy_name not in registry.available("models")


@pytest.mark.contract
@pytest.mark.parametrize("kind,name", _all_registered_pairs())
def test_every_registered_plugin_imports_and_subclasses_base(
    kind: str, name: str
) -> None:
    """Every registered plugin across all kinds must import cleanly and subclass its base."""
    cls = registry.get_module(kind, name)
    base_cls = registry._BASES[kind]
    assert issubclass(cls, base_cls)


@pytest.mark.contract
@pytest.mark.parametrize("kind,name", _surrogate_dynamics_registered_pairs())
def test_surrogate_dynamics_plugin_metadata_and_lsp(kind: str, name: str) -> None:
    """All surrogate_dynamics plugins conform to metadata and LSP contracts."""
    cls = registry.get_module(kind, name)
    base_cls = registry._BASES[kind]
    assert_plugin_metadata_contract(
        kind=kind,
        name=name,
        cls=cls,
        base_cls=base_cls,
        require_registered_identifier=False,
        check_lazy_export=False,
    )
    assert_class_lsp_conformance(base_cls, cls)


@pytest.mark.contract
def test_timeseries_and_darts_dataset_contracts() -> None:
    """TimeseriesDataset and DartsTimeseriesDataset fulfill BaseDataset contracts."""
    arr = np.random.default_rng(0).normal(size=(6, 12, 4)).astype(np.float64)
    labels = np.zeros((6, 2), dtype=np.float64)

    ts_ds = TimeseriesDataset(datapoints=arr, labels=labels, args={})
    assert len(ts_ds) == 6
    x0, y0 = ts_ds[0]
    assert isinstance(x0, torch.Tensor) and x0.shape == (12, 4)
    assert isinstance(y0, torch.Tensor) and y0.shape == (2,)
    assert ts_ds.get_datapoint_shape() == (12, 4)
    assert ts_ds.get_norm_data().shape == (72, 4)

    darts_ds = DartsTimeseriesDataset(
        datapoints=arr,
        labels=labels,
        args={"context_length": 8, "prediction_length": 4},
    )
    assert len(darts_ds) == 6
    s0, ly0 = darts_ds[0]
    assert isinstance(s0, dict)
    assert s0["past_target"].shape == (8, 4)
    assert s0["future_target"].shape == (4, 4)
    assert ly0.shape == (2,)
    assert darts_ds.get_datapoint_shape() == (12, 4)
    assert darts_ds.get_norm_data().shape == (72, 4)
