"""Registry integrity, LSP conformance, and plugin contract tests for surrogate-dynamics."""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import pytest
import torch
from collective_encoder.common import registry
from collective_encoder.testing import (
    DataAnalyserContractMixin,
    TestPlotterContractMixin,
    assert_class_lsp_conformance,
    assert_plugin_metadata_contract,
)
from darts.utils.likelihood_models.torch import TorchLikelihood

matplotlib.use("Agg")

import surrogate_dynamics  # noqa: F401
from surrogate_dynamics.dataanalysers.timeseries import TimeseriesDataAnalyser
from surrogate_dynamics.datasets.darts_timeseries import DartsTimeseriesDataset
from surrogate_dynamics.datasets.timeseries import TimeseriesDataset
from surrogate_dynamics.likelihoods.modified_gaussian import (
    ModifiedGaussianLikelihood,
)
from surrogate_dynamics.likelihoods.modified_quantile import (
    ModifiedQuantileRegression,
)
from surrogate_dynamics.testplotters.msm import MSMPlotter
from surrogate_dynamics.testplotters.simple import TimeseriesSimplePlotter
from surrogate_dynamics.testplotters.transfer_operator import TransferOperatorPlotter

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


def _surrogate_dynamics_likelihood_pairs():
    pairs = []
    for name in registry.available("likelihoods"):
        entry = registry._REGISTRY["likelihoods"][name]
        src = getattr(entry, "source", "")
        if isinstance(src, str) and src.startswith("surrogate_dynamics."):
            pairs.append(("likelihoods", name))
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
@pytest.mark.parametrize("kind,name", _surrogate_dynamics_likelihood_pairs())
def test_surrogate_dynamics_likelihood_lsp_and_contract(kind: str, name: str) -> None:
    """All surrogate_dynamics likelihoods subclass TorchLikelihood and satisfy LSP."""
    cls = registry.get_module(kind, name)
    assert issubclass(cls, TorchLikelihood)
    assert_class_lsp_conformance(TorchLikelihood, cls)


@pytest.mark.contract
def test_surrogate_dynamics_likelihood_behavioral_contracts() -> None:
    """ModifiedGaussianLikelihood and ModifiedQuantileRegression fulfill compute_loss and sample contracts."""
    g_lik = ModifiedGaussianLikelihood()
    g_out = torch.zeros((2, 4, 3, g_lik.num_parameters), dtype=torch.float64)
    target = torch.ones((2, 4, 3), dtype=torch.float64)
    g_loss = g_lik.compute_loss(g_out, target, sample_weight=None)
    assert isinstance(g_loss, torch.Tensor) and g_loss.ndim == 0 and torch.isfinite(g_loss)
    g_sample = g_lik.sample(g_out)
    assert isinstance(g_sample, torch.Tensor) and g_sample.shape == (2, 4, 3)

    q_lik = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9])
    q_out = torch.zeros((2, 4, 3, q_lik.num_parameters), dtype=torch.float64)
    q_loss = q_lik.compute_loss(q_out, target, sample_weight=None)
    assert isinstance(q_loss, torch.Tensor) and q_loss.ndim == 0 and torch.isfinite(q_loss)
    q_sample = q_lik.sample(q_out)
    assert isinstance(q_sample, torch.Tensor) and q_sample.shape == (2, 4, 3)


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


@pytest.mark.contract
class TestTimeseriesDataAnalyserContract(DataAnalyserContractMixin):
    """Run collective_encoder's DataAnalyserContractMixin on TimeseriesDataAnalyser."""

    @pytest.fixture
    def module_factory_spec(self, tmp_path: Path):
        valid_args: Dict[str, Any] = {
            "datamodule_args": {
                "dataset_type": "TIMESERIES",
                "sequence_length": 6,
            },
            "datamodule_labels_list": ["l0"],
            "n_samples": 2,
            "max_features": 2,
        }
        return (
            TimeseriesDataAnalyser,
            valid_args,
            {"run_dir": str(tmp_path), "verbose": False},
        )

    @pytest.fixture
    def module_instance(self, module_factory_spec):
        cls, valid_args, init_kwargs = module_factory_spec
        return cls(args=dict(valid_args), **init_kwargs)

    @pytest.fixture
    def dataanalyser_context(self, module_instance):
        arr = np.random.default_rng(1).normal(size=(4, 6, 2)).astype(np.float64)
        labels = np.zeros((4, 1), dtype=np.float64)
        sample_ds = TimeseriesDataset(datapoints=arr, labels=labels, args={})
        return module_instance, {
            "sample_dataset": sample_ds,
            "incompatible_dataset_type": "NON_EXISTENT_DATASET",
        }


@pytest.mark.contract
class TestSurrogateTestPlottersContract(TestPlotterContractMixin):
    """Run collective_encoder's TestPlotterContractMixin across surrogate_dynamics testplotters."""

    __test__ = True

    @pytest.fixture(params=["SIMPLE", "TRANSFER_OPERATOR", "MSM"])
    def plotter_kind(self, request) -> str:
        return str(request.param)

    @pytest.fixture
    def module_factory_spec(self, plotter_kind: str, tmp_path: Path):
        run_dir = str(tmp_path / plotter_kind)
        if plotter_kind == "SIMPLE":
            return (
                TimeseriesSimplePlotter,
                {
                    "pred_selection": {"p0": 0, "p1": 1},
                    "plots_2dscatter_cb": [{"x": "p0", "y": "p1", "name": "p0_vs_p1"}],
                },
                {"run_dir": run_dir, "verbose": False},
            )
        if plotter_kind == "TRANSFER_OPERATOR":
            return (
                TransferOperatorPlotter,
                {"lag": 1, "center_data": True, "n_modes": 2},
                {"run_dir": run_dir, "verbose": False},
            )
        return (
            MSMPlotter,
            {
                "pred_selection": {"x": 0, "y": 1},
                "x": "x",
                "y": "y",
                "periodic": False,
                "kde_sigma": 0.4,
                "kde_bin_x": 15,
                "kde_bin_y": 15,
                "n_BFGS_runs": 10,
                "reference_minima": None,
                "random_seed": 0,
            },
            {"run_dir": run_dir, "verbose": False},
        )

    @pytest.fixture
    def module_instance(self, module_factory_spec):
        cls, valid_args, init_kwargs = module_factory_spec
        return cls(args=dict(valid_args), **init_kwargs)

    @pytest.fixture
    def testplotter_context(self, module_instance):
        rng = np.random.default_rng(3)
        t = np.arange(20, dtype=np.float64)
        b1_pred = np.column_stack([0.85**t + rng.normal(0, 0.02, 20), 0.5**t + rng.normal(0, 0.02, 20)])
        b2_pred = np.column_stack([0.85**t + rng.normal(0, 0.02, 20), 0.5**t + rng.normal(0, 0.02, 20)])
        batches: List[tuple] = [
            (None, b1_pred, b1_pred, {}, {}),
            (None, b2_pred, b2_pred, {}, {}),
        ]
        return module_instance, {"batches": batches}
