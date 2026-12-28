"""Regression tests for Workstream B1 (v2 remediation of propagators, likelihoods, LoRA, predictor)."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from collective_encoder.testplotters.base import BaseTestPlotter
from darts.utils.likelihood_models import QuantileRegression

import surrogate_dynamics
from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule
from surrogate_dynamics.finetuning.lora import LoRALinear, apply_lora_to_module
from surrogate_dynamics.likelihoods.modified_gaussian import ModifiedGaussianLikelihood
from surrogate_dynamics.likelihoods.modified_quantile import ModifiedQuantileRegression
from surrogate_dynamics.likelihoods.resolver import likelihood_resolver
from surrogate_dynamics.likelihoods.variance_stats import compute_per_dimension_variance
from surrogate_dynamics.predictor import (
    _resolve_ckpt_run_config_dir,
    _resolve_predictor_precision,
    load_model_for_prediction,
    validate_plotters_for_prediction,
)
from surrogate_dynamics.propagators.base import AutoregressivePropagatorBase
from surrogate_dynamics.propagators.darts import DartsForecastingModel
from surrogate_dynamics.propagators.moirai2.moirai2 import Moirai2
from surrogate_dynamics.propagators.ttm.configuration_tinytimemixer import (
    TinyTimeMixerConfig,
)
from surrogate_dynamics.propagators.ttm.modeling_tinytimemixer import (
    MultiQuantileHead,
    TinyTimeMixerForPrediction,
    TinyTimeMixerStdScaler,
)
from surrogate_dynamics.propagators.ttm.ttm import TinyTimeMixer
from surrogate_dynamics.utils import load_embedding_layer, load_model_from_dir


class _SimpleTestPropagator(AutoregressivePropagatorBase):
    """Minimal concrete propagator for base-class unit tests."""

    _IDENTIFIER = "SIMPLE_TEST_PROP"
    _REQUIRED_ARGS = ["target_dim", "context_length", "prediction_length"]
    _OPTIONAL_ARGS = AutoregressivePropagatorBase._OPTIONAL_ARGS.copy()

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.emb = nn.Embedding(4, self.target_dim)
        self.proj = nn.Linear(self.target_dim, self.target_dim)

    def get_context_length(self) -> int:
        return int(self.context_length)

    def get_prediction_length(self) -> int:
        return int(self.prediction_length)

    def _rollout_step(self, context: torch.Tensor, **kwargs) -> torch.Tensor:
        return context[:, -1:, :].repeat(1, self.prediction_length, 1)

    def _default_point_prediction(self, raw: torch.Tensor) -> torch.Tensor:
        return raw

    def get_norm_len(self) -> int:
        return int(self.target_dim)

    def _normalize(self, x):
        return x

    def _denormalize(self, x):
        return x

    def forward(self, data):
        out = self._rollout_step(data)
        return out, data, {}


class _CapturePlotter(BaseTestPlotter):
    """Test plotter that captures batched inputs/labels for assertions."""

    _IDENTIFIER = "CAPTURE_PLOTTER"

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.captured_batches = []
        self.start_count = 0

    def start(self):
        self.start_count += 1
        self.captured_batches = []
        super().start()

    def collection_list(self):
        return ["latent", "pred", "labels"]

    def add_batch(self, data, latent, pred, labels, meta):
        self.captured_batches.append((latent, pred, labels, meta))
        super().add_batch(data, latent, pred, labels, meta)

    def plot(self, data, latent, pred, labels, meta):
        pass


# ------------------------------------------------------------------
# P0-2: AtomisticDarts + TOPOLOGY multi-column dict_label_slices
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p0_2_dict_label_slices_unflattened_for_test_plotters():
    """Flattened multi-column dict labels (TOPOLOGY) unflatten into a dict without ValueError."""
    model = _SimpleTestPropagator(
        args={"target_dim": 3, "context_length": 6, "prediction_length": 4},
        verbose=False,
    )
    plotter = _CapturePlotter(args={}, verbose=False)
    model.test_plotters = [plotter]

    slices = {
        "bonds": (0, 5),
        "angles": (5, 11),
        "dihedrals": (11, 15),
        "energy": (15, 16),
        "species_id": (16, 17),
    }
    total_w = 17
    seq_len = 6 + 4
    batch_size = 2

    mock_ds = SimpleNamespace(dict_label_slices=slices, dict_label_total_width=total_w)
    mock_dm = SimpleNamespace(
        test_data=mock_ds,
        get_any_dataset=lambda: mock_ds,
        get_label_names=lambda: list(slices.keys()),
    )

    # Flattened (B, seq_len * total_w) as produced by AtomisticDarts + DartsTimeseriesDataset
    raw_3d = torch.arange(batch_size * seq_len * total_w, dtype=torch.float32).reshape(
        batch_size, seq_len, total_w
    )
    flat_labels = raw_3d.reshape(batch_size, seq_len * total_w)

    latent = torch.randn(batch_size, 6, 3)
    output = torch.randn(batch_size, 4, 3)

    model._plot_test_batch(
        inp=latent,
        latent=latent,
        output=output,
        labels=flat_labels,
        meta={},
        datamodule=mock_dm,
    )

    assert len(plotter.captured_batches) == 1
    cap_lat, cap_pred, cap_labels, _ = plotter.captured_batches[0]
    assert isinstance(cap_labels, dict)
    assert set(cap_labels.keys()) == set(slices.keys())
    # Future slice has batch_size * prediction_length = 8 rows
    assert cap_pred.shape == (8, 3)
    assert cap_lat.shape == (8, 3)  # P1-3 row alignment when context_len != pred_len
    assert cap_labels["bonds"].shape == (8, 5)
    assert cap_labels["angles"].shape == (8, 6)
    assert cap_labels["dihedrals"].shape == (8, 4)
    assert cap_labels["energy"].shape == (8,)
    assert cap_labels["species_id"].shape == (8,)
    expected_bonds = raw_3d[:, 6:10, 0:5].reshape(8, 5)
    assert torch.allclose(cap_labels["bonds"], expected_bonds)


# ------------------------------------------------------------------
# P0-3: DartsForecastingModel foundation quantile alignment & device sync
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p0_3_darts_finetuning_likelihood_priority_and_dtype_sync():
    """_finetuning_likelihood is prioritized in loss_prop/prop_sample and syncs quantiles_tensor dtype."""
    quantiles_9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ft_lik = QuantileRegression(quantiles=quantiles_9)

    model = DartsForecastingModel.__new__(DartsForecastingModel)
    nn.Module.__init__(model)
    model.propagator = SimpleNamespace(_finetuning_likelihood=ft_lik)
    # User likelihood configured with only 3 quantiles while foundation model outputs 9 in TRAIN
    model.likelihood = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9])
    model.inference_settings = {}
    model.loss_fn = nn.MSELoss()
    model.normIn = False
    model._in_validation = False
    model.train()

    # First call in float32 -> quantiles_tensor synced to float32
    prop_out_f32 = torch.randn(2, 4, 3, 9, dtype=torch.float32)
    fut_f32 = torch.randn(2, 4, 3, dtype=torch.float32)

    sampled = model.prop_sample(prop_out_f32)
    assert sampled.shape == (2, 4, 3)
    assert sampled.dtype == torch.float32

    loss_f32, _ = model.loss_prop(
        None,
        torch.zeros(2, 6, 3),
        sampled,
        None,
        {"prop_out": prop_out_f32, "future_target": fut_f32},
    )
    assert loss_f32.dtype == torch.float32
    assert ft_lik.quantiles_tensor.dtype == torch.float32

    # Second call after dtype change to float64 -> dynamically re-syncs without crashing
    prop_out_f64 = prop_out_f32.double()
    fut_f64 = fut_f32.double()
    loss_f64, _ = model.loss_prop(
        None,
        torch.zeros(2, 6, 3, dtype=torch.float64),
        sampled.double(),
        None,
        {"prop_out": prop_out_f64, "future_target": fut_f64},
    )
    assert loss_f64.dtype == torch.float64
    assert ft_lik.quantiles_tensor.dtype == torch.float64


# ------------------------------------------------------------------
# P0-4: ModifiedQuantileRegression.sample(noise_type=None)
# ------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_p0_4_modified_quantile_sample_1_quantile_and_dtype_preservation(dtype):
    """noise_type=None routes through _sample_quantiles, supports n_quantiles=1, and preserves dtype."""
    prev_default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        # 1-quantile case (would raise IndexError in Darts super().sample())
        qr1 = ModifiedQuantileRegression(quantiles=[0.5])
        out1 = torch.full((2, 4, 3, 1), 2.5, dtype=dtype)
        s1 = qr1.sample(out1)
        assert s1.shape == (2, 4, 3)
        assert s1.dtype == dtype
        assert torch.allclose(s1, torch.full((2, 4, 3), 2.5, dtype=dtype))

        # Multi-quantile case preserves fp32 / bf16 instead of promoting to fp64
        qr3 = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9])
        out3 = torch.zeros((2, 4, 3, 3), dtype=dtype)
        out3[..., 0] = -1.0
        out3[..., 2] = 1.0
        s3 = qr3.sample(out3)
        assert s3.shape == (2, 4, 3)
        assert s3.dtype == dtype
    finally:
        torch.set_default_dtype(prev_default)


# ------------------------------------------------------------------
# P0-5: TinyTimeMixerStdScaler padding cliff
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p0_5_ttm_std_scaler_masks_unobserved_prefix_to_zero():
    """Unobserved left-padded prefix frames stay at 0.0 in normalized space instead of -loc/scale."""
    cfg = TinyTimeMixerConfig(
        context_length=16, prediction_length=4, patch_length=4, patch_stride=4
    )
    scaler = TinyTimeMixerStdScaler(cfg)
    # 8 padded zero frames followed by 8 observed frames centered near +100.0
    data = torch.zeros(2, 16, 3, dtype=torch.float32)
    data[:, 8:, :] = 100.0 + torch.randn(2, 8, 3) * 0.5
    obs = torch.zeros(2, 16, 3, dtype=torch.float32)
    obs[:, 8:, :] = 1.0

    normalized, loc, scale = scaler(data, obs)
    # Padded prefix must be identically 0.0 (not ~-200)
    assert torch.allclose(normalized[:, :8, :], torch.zeros(2, 8, 3, dtype=torch.float32))
    # Observed suffix is still properly standardized
    assert torch.isfinite(normalized[:, 8:, :]).all()
    assert normalized[:, 8:, :].abs().max() < 10.0


# ------------------------------------------------------------------
# P1-1 & P1-2: TinyTimeMixer multi_quantile_head, LoRA, small context, pred_len=1
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_1_ttm_multi_quantile_head_trains_all_quantiles_and_lora_trainable(tmp_path):
    """multi_quantile_head trains with quantile loss even under default loss='mse' and stays trainable under LoRA."""
    ckpt_dir = tmp_path / "ttm_base"
    base_cfg = TinyTimeMixerConfig(
        context_length=16,
        prediction_length=8,
        patch_length=4,
        patch_stride=4,
        num_input_channels=1,
        d_model=8,
        decoder_d_model=8,
        num_layers=1,
        decoder_num_layers=1,
        mode="common_channel",
        decoder_mode="common_channel",
    )
    TinyTimeMixerForPrediction(base_cfg).save_pretrained(ckpt_dir)

    model = TinyTimeMixer(
        args={
            "pretrain_weights": str(ckpt_dir),
            "context_length": 16,
            "prediction_length": 4,
            "target_dim": 3,
            "prediction_type": "teacher_forced",
            "multi_quantile_head": True,
            "decoder_mode": "mix_channel",
            "likelihood": "ModifiedQuantile",
            "lora": True,
            "lora_args": {"r": 2, "alpha": 4.0},
        },
        verbose=False,
    )

    # MultiQuantileHead and newly initialized channel_feature_mixer must be trainable
    mq_params = list(model.propagator.multi_quantile_head_block.parameters())
    assert len(mq_params) > 0 and all(p.requires_grad for p in mq_params)
    cfm_params = [
        p
        for name, mod in model.propagator.named_modules()
        if name.endswith("channel_feature_mixer")
        for p in mod.parameters()
    ]
    assert len(cfm_params) > 0 and all(p.requires_grad for p in cfm_params)

    # Default loss="mse" must still route through quantile loss so ALL MultiQuantileHead params get gradients
    batch = {
        "past_target": torch.randn(2, 16, 3),
        "future_target": torch.randn(2, 4, 3),
    }
    pred, lat, meta = model(batch)
    loss, _ = model.loss_prop(batch, lat, pred, None, meta)
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in mq_params)


@pytest.mark.unit
def test_p1_2_ttm_small_context_from_scratch_and_pred_len_1_and_set_likelihood():
    """TTM handles context_length<=8, forwards decoder flags, guards InstanceNorm1d at pred_len=1, and validates likelihood."""
    # context_length <= 8 without patch_length succeeds
    for ctx in (2, 4, 6, 8):
        m = TinyTimeMixer(
            args={
                "pretrain_weights": None,
                "context_length": ctx,
                "prediction_length": 1,
                "target_dim": 2,
                "d_model": 8,
                "decoder_d_model": 8,
                "num_layers": 1,
                "decoder_num_layers": 1,
                "decoder_adaptive_patching_levels": 1,
                "decoder_raw_residual": True,
                "multi_quantile_head": True,
                "prediction_type": "teacher_forced",
            },
            verbose=False,
        )
        assert m.propagator.config.patch_length < ctx
        assert m.propagator.config.decoder_adaptive_patching_levels == 1
        assert m.propagator.config.decoder_raw_residual is True

        # prediction_length=1 in train mode must NOT crash InstanceNorm1d
        m.train()
        batch = {
            "past_target": torch.randn(2, ctx, 2),
            "future_target": torch.randn(2, 1, 2),
        }
        pred, lat, meta = m(batch)
        assert pred.shape == (2, 1, 2)
        loss, _ = m.loss_prop(batch, lat, pred, None, meta)
        loss.backward()

    # MultiQuantileHead directly at T=1 in train mode
    mq_cfg = TinyTimeMixerConfig(
        context_length=8,
        prediction_length=1,
        patch_length=4,
        patch_stride=4,
        d_model=8,
        decoder_d_model=8,
    )
    mq_cfg.check_and_init_preprocessing()
    mq_head = MultiQuantileHead(mq_cfg)
    mq_head.train()
    q_out = mq_head(torch.randn(2, 1, 3, requires_grad=True))
    assert q_out.shape == (2, 9, 1, 3)

    # set_likelihood validation on deterministic TTM and multi-quantile TTM
    m_det = TinyTimeMixer(
        args={
            "pretrain_weights": None,
            "context_length": 8,
            "prediction_length": 2,
            "target_dim": 2,
            "multi_quantile_head": False,
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    with pytest.raises(ValueError, match="multi_quantile_head=True"):
        m_det.set_likelihood("ModifiedQuantile")

    with pytest.raises(ValueError, match="QuantileRegression"):
        m.set_likelihood("ModifiedGaussian")
    with pytest.raises(ValueError, match="quantile count"):
        m.set_likelihood("ModifiedQuantile", {"quantiles": [0.1, 0.5, 0.9]})


# ------------------------------------------------------------------
# P1-3 & P1-4: AutoregressivePropagatorBase lifecycle, Embedding decay, rollout guard, stride/DDP warnings
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_3_repeated_plot_test_start_embedding_no_decay_and_negative_rollout():
    """Repeated _plot_test_start succeeds, nn.Embedding is excluded from weight decay, rollout(n_steps<0) raises."""
    model = _SimpleTestPropagator(
        args={
            "target_dim": 4,
            "context_length": 6,
            "prediction_length": 2,
            "weight_decay": 0.05,
        },
        verbose=False,
    )

    # 1. Repeated _plot_test_start() does not crash with TypeError
    plotter = _CapturePlotter(args={}, verbose=False)
    model.test_plotters = [plotter]
    model._plot_test_start()
    model._plot_test_start()
    assert plotter.start_count == 2

    # 2. nn.Embedding weight is in no-decay param group
    groups = model._get_param_groups()
    no_decay_ids = {
        id(p) for g in groups if g["weight_decay"] == 0.0 for p in g["params"]
    }
    decay_ids = {
        id(p) for g in groups if g["weight_decay"] > 0.0 for p in g["params"]
    }
    assert id(model.emb.weight) in no_decay_ids
    assert id(model.proj.weight) in decay_ids

    # 3. rollout(n_steps < 0) raises ValueError
    with pytest.raises(ValueError, match="n_steps must be non-negative"):
        model.rollout(torch.zeros(1, 6, 4), n_steps=-5, show_progress=False)


@pytest.mark.unit
def test_p1_4_autoregressive_alignment_warnings(caplog):
    """_check_autoregressive_alignment warns when stride != prediction_length or world_size > 1."""
    model = _SimpleTestPropagator(
        args={"target_dim": 2, "context_length": 8, "prediction_length": 4},
        verbose=True,
    )
    model.datamodule = SimpleNamespace(stride=1)
    model._trainer = SimpleNamespace(world_size=2, datamodule=model.datamodule)

    with caplog.at_level("WARNING"):
        model._check_autoregressive_alignment()

    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "world_size=2" in messages
    assert "stride is 1" in messages


# ------------------------------------------------------------------
# P1-5 & P1-6: DartsForecastingModel inference_settings, predict_step, multi-chunk forward
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_5_and_p1_6_darts_inference_noise_predict_step_norm_and_multichunk():
    """Darts applies inference_settings noise, denormalizes predict_step consistently, and handles non-divisible multi-chunk forward."""
    model = DartsForecastingModel(
        args={
            "darts_model_name": "NLinearModel",
            "darts_model_args": {
                "input_chunk_length": 4,
                "output_chunk_length": 3,
                "normalize": False,
            },
            "target_dim": 2,
            "normIn": True,
            "likelihood": "ModifiedQuantile",
            "likelihood_args": {"quantiles": [0.1, 0.5, 0.9]},
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    # Set non-trivial normalization statistics
    with torch.no_grad():
        model.Mean.copy_(torch.tensor([10.0, -5.0], dtype=model.Mean.dtype))
        model.Range.copy_(torch.tensor([2.0, 4.0], dtype=model.Range.dtype))
        model.normSet.fill_(True)

    # 1. inference_settings noise_type='scaled_spread' with scale_factor=0.0 collapses to median
    model.set_inference_settings(
        noise_type="scaled_spread", noise_args={"scale_factor": 0.0}
    )
    raw = torch.zeros(1, 3, 2, 3, dtype=model.Mean.dtype)
    raw[..., 0] = -10.0
    raw[..., 1] = 3.0
    raw[..., 2] = 20.0
    assert torch.allclose(model.prop_sample(raw), torch.full((1, 3, 2), 3.0, dtype=model.Mean.dtype))

    # 2. predict_step without predict_steps returns consistently denormalized past_target & future_target
    model.eval()
    past = torch.full((2, 4, 2), 12.0, dtype=model.Mean.dtype)
    fut = torch.full((2, 3, 2), 14.0, dtype=model.Mean.dtype)
    res = model.predict_step(({"past_target": past, "future_target": fut}, torch.zeros(2, 1)), 0)
    assert torch.allclose(res["past_target"], past)
    assert torch.allclose(res["future_target"], fut)

    # 3. Multi-chunk forward handles non-divisible future length (ctx=4, pred=3, future=5 -> total=9)
    long_batch = {
        "past_target": torch.randn(2, 4, 2, dtype=model.Mean.dtype),
        "future_target": torch.randn(2, 5, 2, dtype=model.Mean.dtype),
    }
    pred_long, _, meta_long = model(long_batch)
    assert pred_long.shape == (2, 5, 2)
    assert meta_long["prop_out"].shape[:2] == (2, 5)
    loss_long, _ = model.loss_prop(long_batch, long_batch["past_target"], pred_long, None, meta_long)
    assert torch.isfinite(loss_long)

    # 4. Fixed-length past_feat_dynamic_real in multi-chunk forward & predict_step
    cov_model = DartsForecastingModel(
        args={
            "darts_model_name": "DLinearModel",
            "darts_model_args": {"input_chunk_length": 4, "output_chunk_length": 3},
            "target_dim": 2,
            "past_feat_dynamic_real_dim": 2,
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    cov_batch = {
        "past_target": torch.randn(2, 4, 2, dtype=model.Mean.dtype),
        "future_target": torch.randn(2, 5, 2, dtype=model.Mean.dtype),
        "past_feat_dynamic_real": torch.randn(2, 4, 2, dtype=model.Mean.dtype),
    }
    cov_pred, _, _ = cov_model(cov_batch)
    assert cov_pred.shape == (2, 5, 2)
    cov_model.set_inference_settings(predict_steps=9)
    cov_roll = cov_model.predict_step((cov_batch, torch.zeros(2, 1)), 0)
    assert cov_roll["Latent"].shape == (9, 2)


# ------------------------------------------------------------------
# P1-7: predictor.py & utils.py
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_7_predictor_and_utils_fixes(tmp_path):
    """Test decoded_values label validation, standalone ckpt guard, normIn auto variance, map_location stripping, and load_embedding_layer."""
    # 1. validate_plotters_for_prediction catches decoded_values source_dict='labels'
    with pytest.raises(ValueError, match="decoded_values"):
        validate_plotters_for_prediction(
            [
                {
                    "tester_type": "SIMPLE",
                    "tester_args": {
                        "decoded_values": [{"name": "x", "source_dict": "labels"}]
                    },
                }
            ]
        )

    # 2. Standalone .ckpt must NOT read unrelated grandparent run_config.yaml
    (tmp_path / "run_config.yaml").write_text("precision: bf16\n", encoding="utf-8")
    sub = tmp_path / "weights"
    sub.mkdir()
    standalone_ckpt = sub / "standalone.ckpt"
    standalone_ckpt.write_bytes(b"")
    assert _resolve_ckpt_run_config_dir(str(standalone_ckpt)) is None
    assert _resolve_predictor_precision({"load_model": str(standalone_ckpt)}) == (
        "fp64",
        "64-true",
        torch.float64,
    )

    # 3. load_model_for_prediction with load_model=None + normIn=True calls set_norm BEFORE auto variance
    class _PredictDS:
        def __init__(self, arr):
            self._arr = arr

        def __len__(self):
            return len(self._arr)

        def get_data(self):
            return (self._arr, None)

    class _NormDM(BaseTimeseriesDataModule):
        def __init__(self):
            arr = np.random.default_rng(7).normal(0.0, 2.0, size=(5, 10, 2))
            self.train_data = None
            self.val_data = None
            self.test_data = None
            self.predict_data = _PredictDS(arr)

        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

        def get_context_length(self):
            return 4

        def get_prediction_length(self):
            return 3

        def get_datapoint_shape(self):
            return (7, 2)

        def get_scaler_mean(self):
            return np.array([0.0, 0.0])

        def get_scaler_scale(self):
            return np.array([10.0, 10.0])

    dm = _NormDM()
    cfg = {
        "model_type": "DARTS",
        "normIn": True,
        "nogpu": True,
        "model_args": {
            "darts_model_name": "NLinearModel",
            "darts_model_args": {"input_chunk_length": 4, "output_chunk_length": 3},
            "target_dim": 2,
        },
        "likelihood": "ModifiedQuantile",
        "likelihood_args": {
            "noise": {
                "type": "variance_by_dimension_mean",
                "args": {"mu_data_file": "auto", "variance_mode": "diff"},
            }
        },
    }
    pred_dir = tmp_path / "pred_norm_run"
    model = load_model_for_prediction(
        cfg,
        {"verbose": False, "run_dir": str(pred_dir), "map_location": "cpu"},
        dm=dm,
    )
    assert bool(model.normSet.item()) is True
    assert "map_location" not in model.run_args
    # Auto variance should have been scaled down by Range^2 = 100
    saved_var = np.load(pred_dir / "dim_variance_mu.npy")
    assert saved_var.max() < 0.5  # unscaled diff var is ~8.0; scaled is ~0.08

    # 4. Single torch.load when loading .ckpt in load_model_for_prediction
    ckpt_dir = tmp_path / "trained_run" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "best.ckpt"
    model.save_checkpoint(str(ckpt_path))
    (tmp_path / "trained_run" / "run_config.yaml").write_text(
        "model_type: DARTS\n", encoding="utf-8"
    )
    orig_torch_load = torch.load
    load_calls = []

    def _counting_load(*a, **kw):
        load_calls.append(a[0])
        return orig_torch_load(*a, **kw)

    with patch("surrogate_dynamics.predictor.torch.load", side_effect=_counting_load):
        loaded = load_model_for_prediction(
            {"load_model": str(tmp_path / "trained_run"), "nogpu": True},
            {"verbose": False, "run_dir": str(tmp_path), "map_location": "cpu"},
            dm=dm,
        )
    assert len(load_calls) == 1
    assert isinstance(loaded, DartsForecastingModel)

    # 5. load_model_from_dir strips leaked map_location from module.get_run_args()
    caller = SimpleNamespace(
        get_run_args=lambda: {"verbose": False, "map_location": "cuda"},
        log_info=lambda m: None,
        log_warn=lambda m: None,
        raise_error=lambda m, e=ValueError: (_ for _ in ()).throw(e(m)),
    )
    loaded_dir_model = load_model_from_dir(caller, str(tmp_path / "trained_run"))
    assert isinstance(loaded_dir_model, DartsForecastingModel)

    # 6. load_embedding_layer accepts lowercase string and class for graph datasets
    class _FakeBondGraph:
        _IDENTIFIER = "BONDGRAPH"

    for feat in ("bondgraph", "bondgraph_latent", _FakeBondGraph):
        with pytest.raises(ValueError, match="Embedding layer must be provided"):
            load_embedding_layer(caller, None, feature_dataset=feat)


# ------------------------------------------------------------------
# P1-8 & P1-9: Likelihood resolver prior, scale_factor=0, variance_stats nan/pad
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_8_and_p1_9_likelihood_prior_zero_scale_and_nanvar(tmp_path):
    """Resolver does not force N(0,1) prior; scale_factor=0 adds zero noise; variance_stats ignores NaNs & pads."""
    # 1. No forced KL prior on Gaussian / ModifiedGaussian / Laplace / LogNormal
    for name in ("Gaussian", "ModifiedGaussian", "Laplace", "LogNormal"):
        lik = likelihood_resolver(name)
        assert getattr(lik, "prior_mu", None) is None

    # Explicit prior works, and explicit None disables it
    lik_prior = likelihood_resolver("ModifiedGaussian", {"prior_mu": 0.0, "prior_sigma": 1.0})
    assert lik_prior.prior_mu == 0.0

    # 2. scale_factor=0.0 adds exact zero noise (no 1e-6 clamp) & stiff modes (1e-10) stay tiny
    mu_file = tmp_path / "mu_stiff.npy"
    var_file = tmp_path / "var_stiff.npy"
    np.save(mu_file, np.array([1e-10, 1e-10]))
    np.save(var_file, np.array([0.0, 0.0]))

    mg = ModifiedGaussianLikelihood(
        args={
            "noise": {
                "type": "variance_by_dimension_mean",
                "args": {"mu_data_file": str(mu_file), "scale_factor": 0.0},
            }
        }
    )
    raw_g = torch.zeros(2, 4, 2, 2, dtype=torch.float64)
    raw_g[..., 0] = 3.25
    assert torch.allclose(mg.sample(raw_g), torch.full((2, 4, 2), 3.25, dtype=torch.float64))

    mq = ModifiedQuantileRegression(
        quantiles=[0.1, 0.5, 0.9],
        args={
            "noise": {
                "type": "variance_by_dimension_sample",
                "args": {
                    "mu_data_file": str(mu_file),
                    "var_data_file": str(var_file),
                    "scale_factor": 0.0,
                    "use_median": True,
                },
            }
        },
    )
    raw_q = torch.zeros(2, 4, 2, 3, dtype=torch.float64)
    raw_q[..., 1] = 7.5
    assert torch.allclose(mq.sample(raw_q), torch.full((2, 4, 2), 7.5, dtype=torch.float64))

    # Unknown kwargs emit a UserWarning instead of silently swallowing typos
    with pytest.warns(UserWarning, match="Unrecognized keyword argument"):
        ModifiedGaussianLikelihood(noies={"type": "fixed_variance"})
    with pytest.warns(UserWarning, match="Unrecognized keyword argument"):
        ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9], noies={})

    # 3. variance_stats ignores NaNs and padded frames
    clean_seq = torch.tensor([[1.0, 10.0], [2.0, 12.0], [3.0, 14.0], [4.0, 16.0]])
    padded_past = torch.cat([torch.zeros(2, 2), clean_seq[:2]], dim=0)
    pad_mask = torch.tensor([True, True, False, False])
    obs_mask = torch.ones_like(padded_past, dtype=torch.bool)
    obs_mask[:2] = False
    sample = {
        "past_target": padded_past,
        "past_is_pad": pad_mask,
        "past_observed_target": obs_mask,
        "future_target": torch.tensor([[3.0, float("nan")], [4.0, 16.0]]),
        "future_is_pad": torch.tensor([False, False]),
        "future_observed_target": torch.tensor([[True, False], [True, True]]),
    }
    mock_dm = SimpleNamespace(predict_data=SimpleNamespace(samples=[sample], __len__=lambda: 1))
    mu_var, var_of_var = compute_per_dimension_variance(mock_dm, mode="marginal")
    assert np.all(np.isfinite(mu_var))
    assert np.all(np.isfinite(var_of_var))
    # Dim 0 observed values are [1, 2, 3, 4] -> var = 1.25 (zeros in pad must be excluded!)
    assert np.isclose(mu_var[0], 1.25, atol=1e-6)


# ------------------------------------------------------------------
# P1-10: Moirai2 dtype, non-mutating predict(), False pad mask, bf16 numpy, set_likelihood
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_10_moirai2_predict_immutability_pad_mask_bf16_and_likelihood():
    """Moirai2.predict preserves caller arrays, pads observed mask with False, handles bf16, and validates likelihood."""
    model = Moirai2(
        args={
            "context_length": 8,
            "prediction_length": 4,
            "target_dim": 2,
            "hidden_dim": 64,
            "ff_dim": 64,
            "num_layers": 1,
            "patch_size": 4,
            "max_seq_length": 32,
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )

    # 0. Pretrained weights loaded via from_pretrained are cast to active default dtype
    prev_default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        from surrogate_dynamics.propagators.moirai2.modules.moirai2 import Moirai2Module

        f32_mod = Moirai2Module(
            d_model=64,
            d_ff=64,
            num_layers=1,
            patch_size=4,
            max_seq_len=32,
            attn_dropout_p=0.0,
            dropout_p=0.0,
            scaling=True,
            num_predict_token=1,
            quantile_levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        ).float()
        with patch.object(Moirai2Module, "from_pretrained", return_value=f32_mod):
            m_pre = Moirai2(
                args={
                    "pretrain_weights": "dummy/repo",
                    "context_length": 8,
                    "prediction_length": 4,
                    "target_dim": 2,
                    "prediction_type": "teacher_forced",
                },
                verbose=False,
            )
        assert next(m_pre.propagator.parameters()).dtype == torch.float64
    finally:
        torch.set_default_dtype(prev_default)

    # 1. set_likelihood validates compatibility
    with pytest.raises(ValueError, match="QuantileRegression"):
        model.set_likelihood("ModifiedGaussian")
    with pytest.raises(ValueError, match="quantile count"):
        model.set_likelihood("ModifiedQuantile", {"quantiles": [0.1, 0.5, 0.9]})

    # 2. predict() must NOT mutate caller array with NaNs and must pad observed mask with False
    caller_arr = np.array(
        [[1.0, 2.0], [np.nan, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=np.float32
    )
    caller_copy = caller_arr.copy()

    captured_obs = {}
    orig_fwd = model._forward_quantiles

    def _spy_fwd(**kwargs):
        captured_obs["past_observed_target"] = kwargs["past_observed_target"].clone()
        return orig_fwd(**kwargs)

    model.eval()
    with patch.object(model, "_forward_quantiles", side_effect=_spy_fwd):
        preds = model.predict([caller_arr])

    # Caller array still has NaN at [1, 0] (was not mutated in-place)
    assert np.isnan(caller_arr[1, 0])
    np.testing.assert_array_equal(np.isnan(caller_arr), np.isnan(caller_copy))
    # First 4 left-padded timesteps must have past_observed_target == False
    assert not captured_obs["past_observed_target"][0, :4, :].any()
    assert preds.shape == (1, 9, 4, 2)

    # 3. bf16 weights do not crash .numpy() inside predict()
    model_bf16 = model.to(dtype=torch.bfloat16)
    preds_bf16 = model_bf16.predict([caller_arr])
    assert preds_bf16.shape == (1, 9, 4, 2)
    assert np.all(np.isfinite(preds_bf16))


# ------------------------------------------------------------------
# P1-11 & P3: LoRALinear bf16+fp64, trainable_modules warnings, finetuning export
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_11_and_p3_lora_bf16_fp64_warnings_and_package_export():
    """LoRALinear handles float64 under bf16 autocast; apply_lora_to_module warns on bad trainable_modules; finetuning exported."""
    assert hasattr(surrogate_dynamics, "finetuning")

    base = nn.Linear(8, 6, dtype=torch.float32)
    lora = LoRALinear(base, r=2, alpha=4.0)
    x_fp64 = torch.randn(3, 8, dtype=torch.float64)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = lora(x_fp64)
    assert out.shape == (3, 6)
    assert torch.isfinite(out).all()

    class _ToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)
            self.head = nn.Linear(8, 4)

    net1 = _ToyNet()
    with pytest.warns(UserWarning, match="matched no submodules"):
        apply_lora_to_module(
            net1, r=2, target_modules=["q_proj"], trainable_modules=["nonexistent_layer"]
        )

    net2 = _ToyNet()
    with pytest.warns(UserWarning, match="collided with LoRA-wrapped"):
        apply_lora_to_module(
            net2, r=2, target_modules=["q_proj"], trainable_modules=["q_proj"]
        )
