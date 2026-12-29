import numpy as np
import pytest
import torch

from surrogate_dynamics.predictor import validate_plotters_for_prediction
from surrogate_dynamics.propagators.base import AutoregressivePropagatorBase


class DummyAutoregressivePropagator(AutoregressivePropagatorBase):
    """Simple mock propagator for testing the rollout mechanics."""

    _IDENTIFIER = "DUMMY_PROP"
    _REQUIRED_ARGS = ["target_dim", "context_length", "prediction_length"]
    _OPTIONAL_ARGS = AutoregressivePropagatorBase._OPTIONAL_ARGS.copy()

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        # Dummy linear layer to provide parameters
        self.linear = torch.nn.Linear(self.target_dim, self.target_dim)

    def get_context_length(self) -> int:
        return self.context_length

    def get_prediction_length(self) -> int:
        return self.prediction_length

    def _rollout_step(self, context: torch.Tensor, **kwargs) -> torch.Tensor:
        # Return next prediction horizon: add 1.0 to the last context frame
        last_frame = context[:, -1:, :]
        out_chunk = last_frame.repeat(1, self.prediction_length, 1) + 1.0
        return out_chunk

    def _default_point_prediction(self, raw: torch.Tensor) -> torch.Tensor:
        return raw

    def get_norm_len(self) -> int:
        return self.target_dim

    def _normalize(self, x):
        return x

    def _denormalize(self, x):
        return x

    def forward(self, data):
        out = self._rollout_step(data)
        return out, data, {}


@pytest.mark.unit
def test_validate_plotters_raises_on_labels_selection():
    """Verify that validate_plotters_for_prediction raises ValueError when labels_selection is present."""
    # Dict format
    plotters_dict = {
        "SIMPLE": {
            "labels_selection": {"colvar": [0, 1]},
            "pred_selection": {"colvar": [0, 1]},
        }
    }
    with pytest.raises(ValueError, match="has 'labels_selection' configured"):
        validate_plotters_for_prediction(plotters_dict)

    # List format
    plotters_list = [
        {
            "tester_type": "SIMPLE",
            "tester_args": {
                "labels_selection": {"colvar": [0, 1]},
            },
        }
    ]
    with pytest.raises(ValueError, match="has 'labels_selection' configured"):
        validate_plotters_for_prediction(plotters_list)


@pytest.mark.unit
def test_validate_plotters_raises_on_labels_reference():
    """Verify that referencing labels in plot callbacks raises ValueError."""
    plotters = {
        "SIMPLE": {
            "plots_2dscatter_cb": {
                "ramachandran_true": {
                    "x": "labels:colvar:0",
                    "y": "labels:colvar:1",
                }
            }
        }
    }
    with pytest.raises(ValueError, match="references ground-truth 'labels:colvar:0'"):
        validate_plotters_for_prediction(plotters)


@pytest.mark.unit
def test_validate_plotters_allows_pred_only():
    """Verify that plotters with only pred_selection and pred callbacks pass validation."""
    plotters = {
        "SIMPLE": {
            "pred_selection": {"colvar": [0, 1]},
            "plots_2dscatter_cb": {
                "ramachandran_pred": {
                    "x": "pred:colvar:0",
                    "y": "pred:colvar:1",
                }
            },
        }
    }
    # Should not raise
    validate_plotters_for_prediction(plotters)


@pytest.mark.unit
def test_autoregressive_rollout_mock():
    """Test the single long trajectory rollout engine in AutoregressivePropagatorBase."""
    model = DummyAutoregressivePropagator(
        args={"context_length": 3, "prediction_length": 2, "target_dim": 2}
    )
    warmup = torch.zeros(1, 3, 2)  # 3 timesteps of zeros

    chunks_collected = []

    def on_chunk(chunk):
        chunks_collected.append(chunk.shape)

    trajectory = model.rollout(warmup, n_steps=7, on_chunk=on_chunk)
    # Output must have shape (7, 2)
    assert trajectory.shape == (7, 2)
    # Total chunks called (prediction_length=2, so 2+2+2+1 = 4 chunks)
    assert len(chunks_collected) == 4


@pytest.mark.unit
def test_load_model_for_prediction_missing_both():
    """Verify load_model_for_prediction raises ValueError when neither load_model nor model_type is given."""
    from surrogate_dynamics.predictor import load_model_for_prediction

    config = {}
    metargs = {"run_dir": "/tmp"}
    with pytest.raises(ValueError, match="Prediction configuration must specify either 'load_model'"):
        load_model_for_prediction(config, metargs, dm=None)


class DummyTimeseriesDataModule:
    """Mock DataModule inheriting from BaseTimeseriesDataModule without full init."""

    pass


@pytest.mark.unit
def test_base_timeseries_datamodule_hierarchy():
    """Verify TimeseriesDataModule and AtomisticTrajectoryDataModule inherit from BaseTimeseriesDataModule."""
    from collective_encoder.datamodules.coordinates import CoordinatesDataModule

    from surrogate_dynamics.datamodules import (
        AtomisticTrajectoryDataModule,
        BaseTimeseriesDataModule,
        MultivariateTimeseriesDataModule,
        TimeseriesDataModule,
        UnivariateTimeseriesDataModule,
    )

    assert issubclass(TimeseriesDataModule, BaseTimeseriesDataModule)
    assert issubclass(UnivariateTimeseriesDataModule, BaseTimeseriesDataModule)
    assert issubclass(MultivariateTimeseriesDataModule, BaseTimeseriesDataModule)
    assert issubclass(AtomisticTrajectoryDataModule, BaseTimeseriesDataModule)
    assert issubclass(AtomisticTrajectoryDataModule, CoordinatesDataModule)


@pytest.mark.unit
def test_validate_datamodule_lengths():
    """Verify validate_datamodule_lengths across train, test, teacher-forced, and autoregressive predict."""
    from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule

    class MockTSDataModule(BaseTimeseriesDataModule):
        def __init__(self, ctx_len: int, pred_len: int):
            self._ctx = ctx_len
            self._pred = pred_len

        def get_context_length(self):
            return self._ctx

        def get_prediction_length(self):
            return self._pred

        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

    model = DummyAutoregressivePropagator(
        args={
            "context_length": 16,
            "prediction_length": 8,
            "target_dim": 2,
            "prediction_type": "autoregressive",
        }
    )

    # 1. Non-BaseTimeseriesDataModule raises TypeError
    with pytest.raises(TypeError, match="Expected DataModule to be an instance of BaseTimeseriesDataModule"):
        model.validate_datamodule_lengths(datamodule=object(), stage="train")

    # 2. Matching lengths pass for train, test, predict
    dm_match = MockTSDataModule(16, 8)
    model.validate_datamodule_lengths(datamodule=dm_match, stage="train")
    model.validate_datamodule_lengths(datamodule=dm_match, stage="test")
    model.validate_datamodule_lengths(datamodule=dm_match, stage="predict")

    # 3. Mismatched prediction_length fails in train and test, passes in autoregressive predict
    dm_diff_pred = MockTSDataModule(16, 4)
    with pytest.raises(ValueError, match="DataModule prediction_length"):
        model.validate_datamodule_lengths(datamodule=dm_diff_pred, stage="train")
    with pytest.raises(ValueError, match="DataModule prediction_length"):
        model.validate_datamodule_lengths(datamodule=dm_diff_pred, stage="test")
    # Passes in autoregressive predict
    model.validate_datamodule_lengths(datamodule=dm_diff_pred, stage="predict")

    # 4. Longer context_length in DataModule fails in train/test, passes in autoregressive predict
    dm_longer_ctx = MockTSDataModule(32, 4)
    with pytest.raises(ValueError, match="DataModule context_length"):
        model.validate_datamodule_lengths(datamodule=dm_longer_ctx, stage="train")
    with pytest.raises(ValueError, match="DataModule context_length"):
        model.validate_datamodule_lengths(datamodule=dm_longer_ctx, stage="test")
    model.validate_datamodule_lengths(datamodule=dm_longer_ctx, stage="predict")

    # 5. Shorter context_length in DataModule fails even in autoregressive predict
    dm_shorter_ctx = MockTSDataModule(8, 8)
    with pytest.raises(ValueError, match="must be at least as long as model context_length"):
        model.validate_datamodule_lengths(datamodule=dm_shorter_ctx, stage="predict")

    # 6. Teacher-forced prediction requires exact match for both context_length and prediction_length
    model_tf = DummyAutoregressivePropagator(
        args={
            "context_length": 16,
            "prediction_length": 8,
            "target_dim": 2,
            "prediction_type": "teacher_forced",
        }
    )
    with pytest.raises(ValueError, match="DataModule prediction_length"):
        model_tf.validate_datamodule_lengths(datamodule=dm_diff_pred, stage="predict")
    with pytest.raises(ValueError, match="DataModule context_length"):
        model_tf.validate_datamodule_lengths(datamodule=dm_longer_ctx, stage="predict")


@pytest.mark.unit
def test_autoregressive_rollout_include_warmup():
    """Verify include_warmup=True prepends the context_length warmup frames to the trajectory."""
    model = DummyAutoregressivePropagator(
        args={"context_length": 3, "prediction_length": 2, "target_dim": 2}
    )
    warmup = torch.zeros(1, 3, 2)
    chunks_collected = []

    traj = model.rollout(
        warmup,
        n_steps=5,
        on_chunk=lambda c: chunks_collected.append(c.shape),
        include_warmup=True,
    )
    assert traj.shape == (3 + 5, 2)
    assert torch.allclose(traj[:3], torch.zeros(3, 2))
    assert chunks_collected[0] == (1, 3, 2)


@pytest.mark.unit
def test_darts_set_likelihood_updates_timesfm2p5_quantiles():
    """Verify DartsForecastingModel.set_likelihood syncs TimesFM 2.5 user_quantile_indices (+1 offset)."""
    from types import SimpleNamespace

    from surrogate_dynamics.propagators.darts import DartsForecastingModel

    quantiles_9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    mock_prop = SimpleNamespace(
        config=SimpleNamespace(quantiles=quantiles_9),
        num_quantiles_plus_one=10,
        user_quantile_indices=[5],
        likelihood=None,
    )
    class ReadOnlyLikelihoodForecastModel:
        def __init__(self):
            self._likelihood = None

        @property
        def likelihood(self):
            return self._likelihood

    model = DartsForecastingModel.__new__(DartsForecastingModel)
    model.propagator = mock_prop
    model.forecast_model = ReadOnlyLikelihoodForecastModel()
    model.likelihood = None
    model.likelihood_args = None

    # 1. Default ModifiedQuantile without explicit quantiles uses all 9 pretrained quantiles
    model.set_likelihood(
        "ModifiedQuantile",
        {"noise": {"type": "fixed_variance", "args": {"variance": 0.001, "use_median": True}}},
    )
    assert model.likelihood.quantiles == quantiles_9
    assert mock_prop.user_quantile_indices == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert mock_prop.likelihood is model.likelihood

    # Sampling from 9-quantile output succeeds without shape mismatch
    raw = torch.zeros(1, 8, 4, 9)
    sample = model._sample_next(raw)
    assert sample.shape == (1, 8, 4)

    # 2. Explicit quantile subset maps with +1 offset
    model.set_likelihood("ModifiedQuantile", {"quantiles": [0.1, 0.5, 0.9]})
    assert mock_prop.user_quantile_indices == [1, 5, 9]

    # 3. Unsupported quantile raises ValueError
    with pytest.raises(ValueError, match="not in the model's pretrained quantiles"):
        model.set_likelihood("ModifiedQuantile", {"quantiles": [0.05, 0.5, 0.95]})

    # 4. Resetting likelihood to None restores median index [5]
    model.set_likelihood(None)
    assert model.likelihood is None
    assert mock_prop.user_quantile_indices == [5]


@pytest.mark.unit
def test_darts_set_likelihood_updates_timesfm3_quantiles():
    """Verify DartsForecastingModel.set_likelihood syncs 0-indexed foundation models (e.g. TimesFM 3)."""
    from types import SimpleNamespace

    from surrogate_dynamics.propagators.darts import DartsForecastingModel

    quantiles_9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    mock_prop = SimpleNamespace(
        model_quantiles=quantiles_9,
        user_quantile_indices=[4],
        likelihood=None,
    )
    class ReadOnlyLikelihoodForecastModel:
        def __init__(self):
            self._likelihood = None

        @property
        def likelihood(self):
            return self._likelihood

    model = DartsForecastingModel.__new__(DartsForecastingModel)
    model.propagator = mock_prop
    model.forecast_model = ReadOnlyLikelihoodForecastModel()
    model.likelihood = None
    model.likelihood_args = None

    model.set_likelihood("ModifiedQuantile", {"quantiles": [0.1, 0.5, 0.9]})
    assert mock_prop.user_quantile_indices == [0, 4, 8]

    model.set_likelihood(None)
    assert mock_prop.user_quantile_indices == [4]


@pytest.mark.unit
def test_compute_per_dimension_variance_and_predictor_auto_resolve(tmp_path):
    """Verify compute_per_dimension_variance modes, norm scaling, and predictor 'auto' resolution."""
    from types import SimpleNamespace

    from surrogate_dynamics.likelihoods.modified_quantile import (
        ModifiedQuantileRegression,
    )
    from surrogate_dynamics.likelihoods.variance_stats import (
        compute_per_dimension_variance,
    )
    from surrogate_dynamics.predictor import _prepare_likelihood_args_for_prediction

    rng = np.random.default_rng(123)
    # 10 windows x 20 timesteps x 4 dims with distinct per-dim step scales
    scales = np.array([0.01, 0.05, 0.1, 0.2])
    steps = rng.normal(0.0, scales, size=(10, 20, 4))
    trajs = np.cumsum(steps, axis=1)

    class MockDataset:
        def __len__(self):
            return len(trajs)

        def get_data(self):
            return (trajs, None)

    mock_dm = SimpleNamespace(predict_data=MockDataset())

    # 1. mode='diff' recovers per-dim 1-step innovation variance
    mu_diff, var_diff = compute_per_dimension_variance(
        mock_dm,
        mode="diff",
        save_path=str(tmp_path / "mu.npy"),
        save_var_path=str(tmp_path / "var.npy"),
    )
    assert mu_diff.shape == (4,)
    assert var_diff.shape == (4,)
    assert np.all(np.diff(mu_diff) > 0)  # strictly increasing across dims
    assert (tmp_path / "mu.npy").is_file()
    assert (tmp_path / "var.npy").is_file()

    # 2. mode='marginal' and 'window_mean'
    mu_marg, _ = compute_per_dimension_variance(mock_dm, mode="marginal")
    mu_win, _ = compute_per_dimension_variance(mock_dm, mode="window_mean")
    assert mu_marg.shape == (4,)
    assert mu_win.shape == (4,)
    assert np.all(mu_marg > mu_diff)

    # 3. norm_range scaling divides variance by Range^2
    norm_r = np.array([2.0, 2.0, 2.0, 2.0])
    mu_normed, _ = compute_per_dimension_variance(
        mock_dm, mode="diff", norm_range=norm_r
    )
    assert np.allclose(mu_normed, mu_diff / 4.0, rtol=1e-5)

    # 4. Predictor auto-resolution populates mu_data_file and works with ModifiedQuantile
    mock_model = SimpleNamespace(normIn=False)
    resolved_args = _prepare_likelihood_args_for_prediction(
        {
            "noise": {
                "type": "variance_by_dimension_mean",
                "args": {
                    "mu_data_file": "auto",
                    "variance_mode": "diff",
                    "scale_factor": 0.25,
                    "use_median": True,
                },
            }
        },
        dm=mock_dm,
        model=mock_model,
        run_dir=str(tmp_path / "pred_run"),
    )
    saved_mu_file = resolved_args["noise"]["args"]["mu_data_file"]
    assert saved_mu_file.endswith("dim_variance_mu.npy")
    assert np.load(saved_mu_file).shape == (4,)

    qr = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9], args=resolved_args)
    out = qr.sample(torch.zeros(1, 8, 4, 3))
    assert out.shape == (1, 8, 4)


@pytest.mark.unit
def test_darts_train_input_noise_only_during_training():
    """Verify train_input_noise_std perturbs past_target during training only and keeps future_target clean."""
    from types import SimpleNamespace

    from surrogate_dynamics.propagators.darts import DartsForecastingModel

    captured = []

    class CapturePropagator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x_in):
            captured.append(
                (x_in.past_target.detach().clone(), x_in.future_target)
            )
            b, _, d = x_in.past_target.shape
            return SimpleNamespace(prediction=torch.zeros(b, 4, d, 1))

    model = DartsForecastingModel.__new__(DartsForecastingModel)
    torch.nn.Module.__init__(model)
    model.propagator = CapturePropagator()
    model.input_chunk_length = 8
    model.output_chunk_length = 4
    model.sequence_length = 12
    model.long_sequence_length = 12
    model.latent_dim = 3
    model.normIn = False
    model.likelihood = None
    model.prediction_type = "teacher_forced"
    model._in_validation = False
    model.train_input_noise_std = 0.05

    past = torch.zeros(2, 8, 3)
    fut = torch.ones(2, 4, 3)
    batch = {"past_target": past, "future_target": fut}

    # Training mode: past_target is perturbed, future_target remains clean
    torch.manual_seed(0)
    model.train()
    _, _, meta_train = model.forward(batch)
    seen_past_train, seen_fut_train = captured[-1]
    assert not torch.allclose(seen_past_train, past)
    assert torch.allclose(seen_fut_train, fut)
    assert torch.allclose(meta_train["future_target"], fut)

    # Eval mode: past_target is untouched
    model.eval()
    model.forward(batch)
    seen_past_eval, _ = captured[-1]
    assert torch.allclose(seen_past_eval, past)




