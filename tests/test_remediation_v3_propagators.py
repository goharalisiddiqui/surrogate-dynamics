"""Regression tests for Workstream SD-v3-A (v3 remediation of propagators, likelihoods, predictor, utils)."""

import logging
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from collective_encoder.testplotters.base import BaseTestPlotter
from darts.utils.data.torch_datasets.utils import ModuleStage
from darts.utils.likelihood_models import GaussianLikelihood, QuantileRegression

from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule
from surrogate_dynamics.likelihoods.modified_gaussian import (
    ModifiedGaussianLikelihood,
)
from surrogate_dynamics.likelihoods.modified_quantile import (
    ModifiedQuantileRegression,
)
from surrogate_dynamics.likelihoods.variance_stats import (
    compute_per_dimension_variance,
)
from surrogate_dynamics.predictor import (
    _prepare_likelihood_args_for_prediction,
    load_model_for_prediction,
    validate_plotters_for_prediction,
)
from surrogate_dynamics.propagators.base import AutoregressivePropagatorBase
from surrogate_dynamics.propagators.darts import DartsForecastingModel
from surrogate_dynamics.propagators.moirai2.modules.attn_projection import (
    RotaryProjection,
)
from surrogate_dynamics.propagators.moirai2.moirai2 import Moirai2
from surrogate_dynamics.propagators.ttm.configuration_tinytimemixer import (
    TinyTimeMixerConfig,
)
from surrogate_dynamics.propagators.ttm.modeling_tinytimemixer import (
    TinyTimeMixerForPrediction,
)
from surrogate_dynamics.propagators.ttm.ttm import TinyTimeMixer
from surrogate_dynamics.utils import calculate_transfer_matrix


class _DummyPropagator(AutoregressivePropagatorBase):
    """Minimal concrete propagator for unit testing base-class behavior."""

    _IDENTIFIER = "DUMMY_PROP_V3"
    _REQUIRED_ARGS = ["target_dim", "context_length", "prediction_length"]
    _OPTIONAL_ARGS = AutoregressivePropagatorBase._OPTIONAL_ARGS.copy()

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.proj = nn.Linear(int(self.target_dim), int(self.target_dim))
        self.seen_training_modes = []
        self.fail_step = False

    def get_context_length(self) -> int:
        return int(self.context_length)

    def get_prediction_length(self) -> int:
        return int(self.prediction_length)

    def _rollout_step(self, context: torch.Tensor, **kwargs) -> torch.Tensor:
        self.seen_training_modes.append(self.training)
        if self.fail_step:
            raise RuntimeError("boom")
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


class _DummyTimeseriesDM(BaseTimeseriesDataModule):
    """Minimal BaseTimeseriesDataModule stub for length-validation tests."""

    _IDENTIFIER = "DUMMY_TS_DM_V3"
    _REQUIRED_ARGS = []
    _OPTIONAL_ARGS = BaseTimeseriesDataModule._OPTIONAL_ARGS.copy()

    def __init__(self, ctx: int, pred: int, n_seq: int = 1):
        self.context_length = ctx
        self.prediction_length = pred
        self.n_seq_per_sample = n_seq
        self.sequence_length = ctx + pred * n_seq

    def get_context_length(self):
        return self.context_length

    def get_prediction_length(self):
        return self.prediction_length

    def _prepare_data(self):
        pass

    def _calculate_indices(self):
        pass

    def _create_datasets(self):
        pass

    def _setup(self, stage=None):
        pass

    def _get_train_data(self):
        return None

    def _get_val_data(self):
        return None

    def _get_test_data(self):
        return None

    def _get_predict_data(self):
        return None


class _FlatCapturePlotter(BaseTestPlotter):
    """Standard 2-D plotter capturing batches."""

    _IDENTIFIER = "FLAT_CAPTURE_V3"

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.batches = []

    def collection_list(self):
        return ["latent", "pred", "labels"]

    def add_batch(self, data, latent, pred, labels, meta):
        self.batches.append((latent, pred, labels, dict(meta)))

    def plot(self, data, latent, pred, labels, meta):
        pass


class _SeqCapturePlotter(_FlatCapturePlotter):
    """Sequence-preserving 3-D plotter capturing unflattened batches."""

    _IDENTIFIER = "SEQ_CAPTURE_V3"
    _PRESERVE_SEQUENCE_DIM = True


# ------------------------------------------------------------------
# P0-1: Darts FoundationModel ModuleStage.TRAIN guard (enable_finetuning=False)
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p0_1_darts_foundation_disable_finetuning_stage_and_fit_guard():
    """FoundationModel with _finetuning_quantile_indices=None never receives ModuleStage.TRAIN and blocks fit."""
    seen_stages = []

    class _FakeFoundationProp(nn.Module):
        def __init__(self, ft_indices):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))
            self._finetuning_quantile_indices = ft_indices
            self._finetuning_likelihood = None

        def forward(self, x_in):
            seen_stages.append(x_in.stage)
            b, _, c = x_in.past_target.shape
            out = torch.zeros(b, 4, c, 9, dtype=x_in.past_target.dtype)
            # Mimic Darts 0.48.1 FoundationModel bug: slicing by None inserts a 5th dim
            if x_in.stage is ModuleStage.TRAIN:
                out = out[:, :, :, self._finetuning_quantile_indices]
            return out

    model = DartsForecastingModel.__new__(DartsForecastingModel)
    nn.Module.__init__(model)
    model._ce_log = logging.getLogger("test_p0_1")
    model.verbose = False
    model.darts_model_name = "TimesFM2p5Model"
    model.propagator = _FakeFoundationProp(ft_indices=None)
    model.lora = False
    model.lora_args = None
    model.freeze_backbone = False
    model.prediction_type = "teacher_forced"
    model._in_validation = False
    model.train()

    # Calling _call_propagator while model.training=True must NOT pass ModuleStage.TRAIN
    raw = model._call_propagator(past_target=torch.zeros(2, 6, 3))
    assert raw.ndim == 4
    assert seen_stages[-1] is ModuleStage.PREDICT

    # Under validation it falls back to ModuleStage.VALIDATE
    model._in_validation = True
    raw_val = model._call_propagator(past_target=torch.zeros(2, 6, 3))
    assert raw_val.ndim == 4
    assert seen_stages[-1] is ModuleStage.VALIDATE
    model._in_validation = False

    # Training guard in on_fit_start and training_step raises clear ValueError
    with pytest.raises(ValueError, match="enable_finetuning"):
        model.on_fit_start()
    with pytest.raises(ValueError, match="enable_finetuning"):
        model.training_step((torch.zeros(2, 10, 3), torch.zeros(2, 0)), 0)

    # When enable_finetuning=True (_finetuning_quantile_indices is set), TRAIN stage is used
    model.propagator._finetuning_quantile_indices = [0, 4, 8]
    raw_ft = model._call_propagator(past_target=torch.zeros(2, 6, 3))
    assert raw_ft.ndim == 4
    assert raw_ft.shape[-1] == 3
    assert seen_stages[-1] is ModuleStage.TRAIN


# ------------------------------------------------------------------
# P1-1: Moirai2 dict-branch NaN masking & sanitization
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_1_moirai2_dict_branch_nan_sanitization_and_finite_loss():
    """Moirai2 dict-branch inputs derive masks before nan_to_num so NaNs never poison scaler/loss/MAE."""
    model = Moirai2(
        args={
            "context_length": 8,
            "prediction_length": 4,
            "target_dim": 2,
            "feat_dynamic_real_dim": 1,
            "past_feat_dynamic_real_dim": 1,
            "hidden_dim": 64,
            "ff_dim": 128,
            "num_layers": 1,
            "patch_size": 4,
            "max_seq_length": 64,
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    model.train()

    past_t = torch.randn(2, 8, 2)
    past_t[0, 2, 0] = float("nan")
    fut_t = torch.randn(2, 4, 2)
    fut_t[1, 1, 1] = float("nan")
    feat_dyn = torch.randn(2, 12, 1)
    feat_dyn[0, 0, 0] = float("nan")
    past_feat = torch.randn(2, 8, 1)
    past_feat[1, 3, 0] = float("nan")

    # Provide partial observed mask that is True at NaN positions (must be ANDed with ~isnan)
    batch = {
        "past_target": past_t,
        "past_observed_target": torch.ones_like(past_t, dtype=torch.bool),
        "future_target": fut_t,
        "future_observed_target": torch.ones_like(fut_t, dtype=torch.bool),
        "feat_dynamic_real": feat_dyn,
        "observed_feat_dynamic_real": torch.ones_like(feat_dyn, dtype=torch.bool),
        "past_feat_dynamic_real": past_feat,
        "past_observed_feat_dynamic_real": torch.ones_like(past_feat, dtype=torch.bool),
    }

    parsed = model._parse_forward_inputs(batch)
    assert not torch.isnan(parsed["past_target"]).any()
    assert not torch.isnan(parsed["future_target"]).any()
    assert not torch.isnan(parsed["feat_dynamic_real"]).any()
    assert not torch.isnan(parsed["past_feat_dynamic_real"]).any()
    assert not bool(parsed["past_observed_target"][0, 2, 0])
    assert not bool(parsed["future_observed_target"][1, 1, 1])
    assert not bool(parsed["observed_feat_dynamic_real"][0, 0, 0])
    assert not bool(parsed["past_observed_feat_dynamic_real"][1, 3, 0])

    out, latent, meta = model(batch)
    assert torch.isfinite(out).all()
    assert torch.isfinite(latent).all()

    loss, _ = model.loss_prop(batch, latent, out, None, meta)
    mae, _ = model.metric_mae_prop(batch, latent, out, None, meta)
    assert torch.isfinite(loss)
    assert torch.isfinite(mae)


# ------------------------------------------------------------------
# P1-2: DartsForecastingModel.set_likelihood inheritance & validation
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_2_set_likelihood_inherits_tft_quantiles_and_validates_compatibility():
    """Overriding 9-quantile TFTModel with ModifiedQuantile inherits 9 quantiles; mismatches raise ValueError."""
    q9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    model = DartsForecastingModel(
        args={
            "darts_model_name": "TFTModel",
            "darts_model_args": {
                "input_chunk_length": 6,
                "output_chunk_length": 3,
                "hidden_size": 8,
                "lstm_layers": 1,
                "num_attention_heads": 1,
                "add_relative_index": True,
            },
            "target_dim": 2,
            "likelihood": "Quantile",
            "likelihood_args": {"quantiles": q9},
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    assert isinstance(model.likelihood, QuantileRegression)
    assert len(model.likelihood.quantiles) == 9

    # Overriding with ModifiedQuantile omitting quantiles inherits all 9 quantiles
    model.set_likelihood(
        "ModifiedQuantile",
        {"noise": {"type": "fixed_variance", "args": {"variance": 0.01}}},
    )
    assert isinstance(model.likelihood, ModifiedQuantileRegression)
    assert list(model.likelihood.quantiles) == q9

    # Forward pass works without shape mismatch
    out, _, _ = model(torch.randn(2, 9, 2))
    assert out.shape == (2, 3, 2)

    # Incompatible quantile count (3 vs 9) raises clear ValueError
    with pytest.raises(ValueError, match="num_parameters=3"):
        model.set_likelihood("ModifiedQuantile", {"quantiles": [0.1, 0.5, 0.9]})

    # Incompatible Gaussian likelihood (2 vs 9) raises clear ValueError
    with pytest.raises(ValueError, match="num_parameters=2"):
        model.set_likelihood("Gaussian")


@pytest.mark.unit
def test_p1_2_set_likelihood_rejects_non_quantile_on_foundation_model():
    """FoundationModel rejects non-QuantileRegression likelihoods with a clear ValueError."""
    model = DartsForecastingModel.__new__(DartsForecastingModel)
    nn.Module.__init__(model)
    model._ce_log = logging.getLogger("test_p1_2")
    model.verbose = False
    model.darts_model_name = "Chronos2Model"
    model.propagator = SimpleNamespace(
        chronos_config=SimpleNamespace(quantiles=[0.1, 0.5, 0.9]),
        user_quantile_indices=[0, 1, 2],
        likelihood=None,
    )
    model.forecast_model = None
    model.likelihood = None

    with pytest.raises(ValueError, match="QuantileRegression"):
        model.set_likelihood("Gaussian")

    with pytest.raises(ValueError, match="QuantileRegression"):
        model.set_likelihood(GaussianLikelihood())

    # Quantile likelihood succeeds and adopts pretrained quantiles
    model.set_likelihood("ModifiedQuantile")
    assert isinstance(model.likelihood, ModifiedQuantileRegression)
    assert model.likelihood.quantiles == [0.1, 0.5, 0.9]


# ------------------------------------------------------------------
# P1-3: DartsForecastingModel._apply_lora_or_freeze(freeze_backbone=True)
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_3_freeze_backbone_matches_nested_heads_and_guards_zero_trainable():
    """freeze_backbone=True matches nested PatchTSTFM/Chronos2 head modules recursively and rejects 0 trainable params."""

    class _FakeChronos2Prop(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.input_patch_embedding = nn.Linear(4, 4)
            self.output_patch_embedding = nn.Linear(4, 4)

    class _FakePatchTSTFMProp(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.transformer = nn.Linear(4, 4)
            self.backbone.in_layer = nn.Linear(4, 4)
            self.backbone.out_layer = nn.Linear(4, 4)

    class _UnknownProp(nn.Module):
        def __init__(self):
            super().__init__()
            self.mystery_block = nn.Linear(4, 4)

    for name, prop, unfrozen_attrs in [
        (
            "Chronos2Model",
            _FakeChronos2Prop(),
            ["input_patch_embedding", "output_patch_embedding"],
        ),
        (
            "PatchTSTFMModel",
            _FakePatchTSTFMProp(),
            ["backbone.in_layer", "backbone.out_layer"],
        ),
    ]:
        model = DartsForecastingModel.__new__(DartsForecastingModel)
        nn.Module.__init__(model)
        model.darts_model_name = name
        model.propagator = prop
        model.lora = False
        model.lora_args = None
        model.freeze_backbone = True
        model._ce_log = logging.getLogger("test_p1_3")
        model.verbose = False

        model._apply_lora_or_freeze()
        trainable_names = {
            n for n, p in prop.named_parameters() if p.requires_grad
        }
        for attr in unfrozen_attrs:
            assert any(n.startswith(attr) for n in trainable_names), (
                f"Expected {attr} to be trainable on {name}, got {trainable_names}"
            )
        assert not any("encoder" in n or "transformer" in n for n in trainable_names)

    # Zero matching head modules raises ValueError
    bad_model = DartsForecastingModel.__new__(DartsForecastingModel)
    nn.Module.__init__(bad_model)
    bad_model.darts_model_name = "UnknownFM"
    bad_model.propagator = _UnknownProp()
    bad_model.lora = False
    bad_model.lora_args = None
    bad_model.freeze_backbone = True
    bad_model._ce_log = logging.getLogger("test_p1_3_err")
    bad_model.verbose = False

    with pytest.raises(ValueError, match="0 trainable parameters"):
        bad_model._apply_lora_or_freeze()


# ------------------------------------------------------------------
# P1-4: TinyTimeMixer LoRA keeps freshly initialized head trainable
# ------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("replace_head,pred_len", [(True, 4), (False, 8)])
def test_p1_4_ttm_lora_keeps_replaced_head_trainable(replace_head, pred_len):
    """Freshly replaced TTM forecast head stays trainable under lora=True (both replace_head and longer horizon)."""
    base_cfg = TinyTimeMixerConfig(
        context_length=16,
        prediction_length=4,
        patch_length=4,
        patch_stride=4,
        num_input_channels=2,
        d_model=8,
        decoder_d_model=8,
        num_layers=1,
        decoder_num_layers=1,
        adaptive_patching_levels=0,
        decoder_adaptive_patching_levels=0,
        expansion_factor=2,
        dropout=0.0,
        head_dropout=0.0,
    )

    def _fake_from_pretrained(*args, config=None, **kwargs):
        return TinyTimeMixerForPrediction(config or base_cfg)

    with (
        patch(
            "surrogate_dynamics.propagators.ttm.ttm.resolve_ttm_revision",
            return_value="main",
        ),
        patch.object(
            TinyTimeMixerConfig, "from_pretrained", return_value=base_cfg
        ),
        patch.object(
            TinyTimeMixerForPrediction,
            "from_pretrained",
            side_effect=_fake_from_pretrained,
        ),
    ):
        model = TinyTimeMixer(
            args={
                "pretrain_weights": "mock/ttm",
                "context_length": 16,
                "prediction_length": pred_len,
                "target_dim": 2,
                "replace_head": replace_head,
                "prediction_type": "teacher_forced",
                "lora": True,
                "lora_args": {"r": 4, "alpha": 8.0, "target_modules": ["fc1", "fc2"]},
            },
            verbose=False,
        )

    assert model._has_new_head is True
    head_params = list(model.propagator.head.parameters())
    assert len(head_params) > 0
    assert all(p.requires_grad for p in head_params)


# ------------------------------------------------------------------
# P1-5: n_seq_per_sample > 1 + _reshape_future_labels + 3-D future-only labels
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_5_darts_autoregressive_multichunk_and_length_validation():
    """DartsForecastingModel steps across multi-chunk future_target; Moirai2/TTM reject n_seq_per_sample > 1."""
    darts_model = DartsForecastingModel(
        args={
            "darts_model_name": "NLinearModel",
            "darts_model_args": {
                "input_chunk_length": 6,
                "output_chunk_length": 3,
            },
            "target_dim": 2,
            "prediction_type": "autoregressive",
        },
        verbose=False,
    )
    darts_model.eval()

    # Validate DataModule with n_seq_per_sample=3 (future window = 9)
    dm_multi = _DummyTimeseriesDM(ctx=6, pred=3, n_seq=3)
    darts_model.validate_datamodule_lengths(datamodule=dm_multi, stage="test")

    # Autoregressive forward with future_target spanning 3 chunks (9 steps)
    batch = {
        "past_target": torch.randn(2, 6, 2),
        "future_target": torch.randn(2, 9, 2),
    }
    pred, latent, meta = darts_model(batch)
    assert pred.shape == (2, 9, 2)
    assert latent.shape == (2, 6, 2)
    assert meta["prop_out"].shape[:3] == (2, 9, 2)

    # Moirai2 and TinyTimeMixer reject multi-chunk DataModules cleanly
    moirai_model = Moirai2(
        args={
            "context_length": 6,
            "prediction_length": 3,
            "target_dim": 2,
            "hidden_dim": 64,
            "ff_dim": 128,
            "num_layers": 1,
            "patch_size": 3,
            "max_seq_length": 64,
        },
        verbose=False,
    )
    with pytest.raises(ValueError, match="multi-chunk"):
        moirai_model.validate_datamodule_lengths(datamodule=dm_multi, stage="train")

    ttm_model = TinyTimeMixer(
        args={
            "pretrain_weights": None,
            "context_length": 6,
            "prediction_length": 3,
            "target_dim": 2,
            "patch_length": 3,
            "d_model": 8,
            "num_layers": 1,
            "decoder_num_layers": 1,
        },
        verbose=False,
    )
    with pytest.raises(ValueError, match="multi-chunk"):
        ttm_model.validate_datamodule_lengths(datamodule=dm_multi, stage="test")


@pytest.mark.unit
def test_p1_5_reshape_future_labels_total_seq_len_and_3d_future_only():
    """_reshape_future_labels handles total_seq_len (n_seq_per_sample > 1) and 3-D future-only labels."""
    model = _DummyPropagator(
        args={"target_dim": 2, "context_length": 6, "prediction_length": 4},
        verbose=False,
    )
    B, ctx, pred_steps, total_seq = 2, 6, 4, 14  # e.g. n_seq_per_sample=2

    # 1) Flat tensor with total_seq_len * n_labels
    raw_flat_3d = torch.arange(B * total_seq * 3, dtype=torch.float32).reshape(
        B, total_seq, 3
    )
    res_flat = model._reshape_future_labels(
        labels=raw_flat_3d.reshape(B, total_seq * 3),
        context_len=ctx,
        pred_steps=pred_steps,
        n_labels=3,
        total_seq_len=total_seq,
    )
    assert res_flat.shape == (B * pred_steps, 3)
    assert torch.allclose(
        res_flat, raw_flat_3d[:, ctx : ctx + pred_steps, :].reshape(-1, 3)
    )

    # 2) dict_label_slices with total_seq_len * total_width
    slices = {"a": (0, 2), "b": (2, 3)}
    res_slices = model._reshape_future_labels(
        labels=raw_flat_3d.reshape(B, total_seq * 3),
        context_len=ctx,
        pred_steps=pred_steps,
        n_labels=2,
        dict_label_slices=slices,
        total_seq_len=total_seq,
    )
    assert isinstance(res_slices, dict)
    assert res_slices["a"].shape == (B * pred_steps, 2)
    assert res_slices["b"].shape == (B * pred_steps,)
    assert torch.allclose(
        res_slices["a"], raw_flat_3d[:, ctx : ctx + pred_steps, 0:2].reshape(-1, 2)
    )

    # 3) 3-D future-only labels (shape[1] == pred_steps < ctx + pred_steps) across all 3 branches
    fut_only = torch.randn(B, pred_steps, 3)

    # Branch A: dict
    out_dict = model._reshape_future_labels(
        labels={"feat": fut_only},
        context_len=ctx,
        pred_steps=pred_steps,
        n_labels=1,
    )
    assert out_dict["feat"].shape == (B * pred_steps, 3)
    assert torch.allclose(out_dict["feat"], fut_only.reshape(-1, 3))

    # Branch B: dict_label_slices
    out_ds = model._reshape_future_labels(
        labels=fut_only,
        context_len=ctx,
        pred_steps=pred_steps,
        n_labels=2,
        dict_label_slices=slices,
    )
    assert out_ds["a"].shape == (B * pred_steps, 2)
    assert out_ds["b"].shape == (B * pred_steps,)
    assert torch.allclose(out_ds["a"], fut_only[..., 0:2].reshape(-1, 2))

    # Branch C: flat tensor
    out_flat3d = model._reshape_future_labels(
        labels=fut_only,
        context_len=ctx,
        pred_steps=pred_steps,
        n_labels=3,
    )
    assert out_flat3d.shape == (B * pred_steps, 3)
    assert torch.allclose(out_flat3d, fut_only.reshape(-1, 3))


# ------------------------------------------------------------------
# P1-6: bfloat16 .numpy() safety in predictor.py & variance_stats.py
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_6_bf16_tensor_to_numpy_in_predictor_and_variance_stats(tmp_path):
    """bf16-true Range and bf16 datasets convert to NumPy cleanly without RuntimeError."""
    bf16_data = torch.randn(4, 10, 3, dtype=torch.bfloat16)

    class _BF16DictDataset:
        def __init__(self):
            self.samples = [
                {
                    "past_target": bf16_data[i, :6, :],
                    "past_observed_target": torch.ones(6, 3, dtype=torch.bool),
                    "future_target": bf16_data[i, 6:, :],
                    "future_observed_target": torch.ones(4, 3, dtype=torch.bool),
                }
                for i in range(4)
            ]

        def __len__(self):
            return len(self.samples)

    class _BF16TensorDataset:
        def get_data(self):
            return bf16_data

        def __len__(self):
            return 4

    dm_dict = SimpleNamespace(predict_data=_BF16DictDataset())
    dm_tensor = SimpleNamespace(predict_data=_BF16TensorDataset())

    mu_var, var_of_var = compute_per_dimension_variance(dm_dict, mode="diff")
    assert mu_var.shape == (3,)
    assert np.all(np.isfinite(mu_var))
    assert np.all(np.isfinite(var_of_var))

    mu_var2, _ = compute_per_dimension_variance(dm_tensor, mode="diff")
    assert mu_var2.shape == (3,)
    assert np.all(np.isfinite(mu_var2))

    fake_model = SimpleNamespace(
        normIn=True,
        Range=torch.tensor([2.0, 3.0, 4.0], dtype=torch.bfloat16),
    )
    resolved = _prepare_likelihood_args_for_prediction(
        {
            "noise": {
                "type": "variance_by_dimension_mean",
                "args": {"mu_data_file": "auto", "variance_mode": "diff"},
            }
        },
        dm=dm_dict,
        model=fake_model,
        run_dir=str(tmp_path),
    )
    saved = np.load(resolved["noise"]["args"]["mu_data_file"])
    assert saved.shape == (3,)
    assert np.all(np.isfinite(saved))


# ------------------------------------------------------------------
# P1-9: _plot_test_batch preserves 3-D sequence shape when _PRESERVE_SEQUENCE_DIM=True
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_9_plot_test_batch_sequence_dim_preservation():
    """_plot_test_batch forwards 3-D tensors to _PRESERVE_SEQUENCE_DIM=True plotters and 2-D to standard plotters."""
    model = _DummyPropagator(
        args={"target_dim": 3, "context_length": 6, "prediction_length": 4},
        verbose=False,
    )
    flat_plotter = _FlatCapturePlotter(args={}, verbose=False)
    seq_plotter = _SeqCapturePlotter(args={}, verbose=False)
    model.test_plotters = [flat_plotter, seq_plotter]

    B, ctx, pred_steps, D = 3, 6, 4, 3
    mock_dm = SimpleNamespace(
        get_label_names=lambda: ["phi", "psi"],
        get_sequence_length=lambda: ctx + pred_steps,
    )
    latent = torch.randn(B, ctx, D)
    output = torch.randn(B, pred_steps, D)
    labels = torch.randn(B, ctx + pred_steps, 2)

    model._plot_test_batch(
        inp=latent,
        latent=latent,
        output=output,
        labels=labels,
        meta={"future_target": torch.randn(B, pred_steps, D)},
        datamodule=mock_dm,
    )

    # Flat plotter receives 2-D flattened tensors
    f_lat, f_out, f_lbl, f_meta = flat_plotter.batches[0]
    assert f_out.shape == (B * pred_steps, D)
    assert f_lat.shape == (B * pred_steps, D)
    assert f_lbl["phi"].shape == (B * pred_steps,)
    assert f_meta["pred_steps"] == pred_steps
    assert f_meta["batch_size"] == B

    # Sequence-preserving plotter receives unflattened 3-D tensors
    s_lat, s_out, s_lbl, s_meta = seq_plotter.batches[0]
    assert s_out.shape == (B, pred_steps, D)
    assert s_lat.shape == (B, pred_steps, D)
    assert s_lbl["phi"].shape == (B, pred_steps)
    assert torch.allclose(s_out, output)
    assert s_meta["pred_steps"] == pred_steps
    assert s_meta["batch_size"] == B


# ------------------------------------------------------------------
# P1-12: utils.calculate_transfer_matrix avoids kappa^2 normal equations
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p1_12_calculate_transfer_matrix_ill_conditioned_accuracy():
    """Direct lstsq(X_t, X_t1) stays accurate at condition number ~1e7 where normal equations degrade."""
    rng = np.random.default_rng(123)
    T = 200
    x1 = rng.standard_normal(T)
    # Create an ill-conditioned 2nd column (condition number ~1e7)
    x2 = x1 + 1e-7 * rng.standard_normal(T)
    X_t = np.column_stack([x1, x2])
    K_true = np.array([[0.8, 0.1], [-0.2, 0.9]], dtype=np.float64)
    X_t1 = X_t @ K_true

    # Build 3-D batch of 1-step trajectories so X_t and X_t1 are exact pairs
    traj_3d = np.stack([X_t, X_t1], axis=1)  # (T, 2, 2)
    K_est = calculate_transfer_matrix(traj_3d, lag=1)
    assert np.allclose(K_est, K_true, atol=1e-7)


# ------------------------------------------------------------------
# P2/P3: predictor.py checkpoint loading, recursive merge, IncompatibleKeys, msm_plots
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p2_predictor_cpu_load_recursive_merge_and_incompatible_keys(tmp_path):
    """load_model_for_prediction loads on CPU, recursively merges nested dicts, and warns on IncompatibleKeys."""
    base_model = DartsForecastingModel(
        args={
            "darts_model_name": "NLinearModel",
            "darts_model_args": {
                "input_chunk_length": 6,
                "output_chunk_length": 3,
                "const_init": True,
            },
            "target_dim": 2,
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    ckpt_dir = tmp_path / "run_1" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "best.ckpt"
    state_dict = dict(base_model.state_dict())
    state_dict["unexpected_extra_weight"] = torch.zeros(1)
    torch.save(
        {
            "state_dict": state_dict,
            "hyper_parameters": {
                "args": {
                    "darts_model_name": "NLinearModel",
                    "darts_model_args": {
                        "input_chunk_length": 6,
                        "output_chunk_length": 3,
                        "const_init": True,
                    },
                    "target_dim": 2,
                    "prediction_type": "teacher_forced",
                }
            },
        },
        ckpt_path,
    )
    (tmp_path / "run_1" / "run_config.yaml").write_text(
        "model_type: DARTS\n", encoding="utf-8"
    )

    real_torch_load = torch.load
    load_map_locations = []

    def _spy_torch_load(*args, **kwargs):
        load_map_locations.append(kwargs.get("map_location"))
        return real_torch_load(*args, **kwargs)

    cfg = {
        "load_model": str(tmp_path / "run_1"),
        "nogpu": True,
        "precision": "fp64",
        # Nested override on darts_model_args should NOT clobber input_chunk_length/output_chunk_length
        "model_args": {"darts_model_args": {"const_init": False}},
    }

    with (
        patch("surrogate_dynamics.predictor.torch.load", side_effect=_spy_torch_load),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        loaded = load_model_for_prediction(cfg, metargs={"verbose": False}, dm=None)

    assert load_map_locations == ["cpu"]
    assert loaded.darts_model_args["input_chunk_length"] == 6
    assert loaded.darts_model_args["output_chunk_length"] == 3
    assert loaded.darts_model_args["const_init"] is False
    assert any("unexpected_extra_weight" in str(w.message) for w in caught)


@pytest.mark.unit
def test_p2_validate_plotters_for_prediction_checks_list_of_dicts():
    """validate_plotters_for_prediction rejects ground-truth label refs inside msm_plots lists."""
    with pytest.raises(ValueError, match="ground-truth"):
        validate_plotters_for_prediction(
            [
                {
                    "tester_type": "MSM",
                    "tester_args": {
                        "msm_plots": [
                            {"name": "gt_msm", "x": "labels:phi", "y": "labels:psi"}
                        ]
                    },
                }
            ]
        )

    # Valid prediction-only msm_plots passes cleanly
    validate_plotters_for_prediction(
        [
            {
                "tester_type": "MSM",
                "tester_args": {
                    "msm_plots": [
                        {"name": "pred_msm", "x": "pred:phi", "y": "pred:psi"}
                    ]
                },
            }
        ]
    )


# ------------------------------------------------------------------
# P2: ModifiedGaussian & ModifiedQuantile validation + persistent seeded RNG
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p2_modified_likelihoods_missing_required_fields_raise_value_error():
    """Non-empty noise_args missing required keys raise ValueError (not KeyError)."""
    mg = ModifiedGaussianLikelihood()
    mq = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9])
    g_out = torch.zeros(1, 2, 3, 2)
    q_out = torch.zeros(1, 2, 3, 3)

    with pytest.raises(ValueError, match="scale_factor"):
        mg.sample(g_out, noise_type="scaled_variance", noise_args={"other": 1})
    with pytest.raises(ValueError, match="mu_data_file"):
        mg.sample(
            g_out, noise_type="variance_by_dimension_mean", noise_args={"scale_factor": 1.0}
        )
    with pytest.raises(ValueError, match="var_data_file"):
        mg.sample(
            g_out,
            noise_type="variance_by_dimension_sample",
            noise_args={"mu_data_file": "x.npy"},
        )

    with pytest.raises(ValueError, match="variance"):
        mq.sample(q_out, noise_type="fixed_variance", noise_args={"use_median": True})
    with pytest.raises(ValueError, match="scale_factor"):
        mq.sample(q_out, noise_type="scaled_variance", noise_args={"other": 1})
    with pytest.raises(ValueError, match="mu_data_file"):
        mq.sample(
            q_out, noise_type="variance_by_dimension_mean", noise_args={"scale_factor": 1.0}
        )
    with pytest.raises(ValueError, match="var_data_file"):
        mq.sample(
            q_out,
            noise_type="variance_by_dimension_sample",
            noise_args={"mu_data_file": "x.npy"},
        )


@pytest.mark.unit
def test_p2_modified_likelihoods_persistent_rng_varies_across_steps_and_is_reproducible(
    tmp_path,
):
    """variance_by_dimension_sample(seed=...) varies across consecutive calls while remaining reproducible."""
    mu_file = tmp_path / "mu.npy"
    var_file = tmp_path / "var.npy"
    np.save(mu_file, np.array([1.0, 2.0, 3.0]))
    np.save(var_file, np.array([0.25, 0.25, 0.25]))

    noise_cfg = {
        "noise": {
            "type": "variance_by_dimension_sample",
            "args": {
                "mu_data_file": str(mu_file),
                "var_data_file": str(var_file),
                "scale_factor": 1.0,
                "seed": 42,
            },
        }
    }

    # ModifiedGaussian
    g_out = torch.zeros(1, 2, 3, 2)
    mg1 = ModifiedGaussianLikelihood(args=noise_cfg)
    mg2 = ModifiedGaussianLikelihood(args=noise_cfg)
    g1_a = mg1.sample(g_out)
    g1_b = mg1.sample(g_out)
    g2_a = mg2.sample(g_out)
    g2_b = mg2.sample(g_out)
    assert not torch.allclose(g1_a, g1_b)
    assert torch.allclose(g1_a, g2_a)
    assert torch.allclose(g1_b, g2_b)

    # ModifiedQuantile
    q_out = torch.zeros(1, 2, 3, 3)
    q_out[..., 0] = -1.0
    q_out[..., 2] = 1.0
    mq1 = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9], args=noise_cfg)
    mq2 = ModifiedQuantileRegression(quantiles=[0.1, 0.5, 0.9], args=noise_cfg)
    q1_a = mq1.sample(q_out)
    q1_b = mq1.sample(q_out)
    q2_a = mq2.sample(q_out)
    q2_b = mq2.sample(q_out)
    assert not torch.allclose(q1_a, q1_b)
    assert torch.allclose(q1_a, q2_a)
    assert torch.allclose(q1_b, q2_b)


# ------------------------------------------------------------------
# P2: rollout() eval() guard & _sample_next() inspect.signature
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p2_rollout_enforces_eval_and_restores_training_mode():
    """rollout() runs in eval() mode and restores train() mode even when an exception occurs."""
    model = _DummyPropagator(
        args={"target_dim": 2, "context_length": 4, "prediction_length": 2},
        verbose=False,
    )
    model.train()
    assert model.training is True

    warmup = torch.randn(4, 2)
    traj = model.rollout(warmup, n_steps=4, show_progress=False)
    assert traj.shape == (4, 2)
    assert model.seen_training_modes == [False, False]
    assert model.training is True

    # Restore training mode even if _rollout_step raises
    model.fail_step = True
    with pytest.raises(RuntimeError, match="boom"):
        model.rollout(warmup, n_steps=2, show_progress=False)
    assert model.training is True


@pytest.mark.unit
def test_p2_sample_next_uses_signature_and_propagates_internal_type_error():
    """_sample_next inspects signature instead of swallowing internal TypeErrors."""
    model = _DummyPropagator(
        args={"target_dim": 2, "context_length": 4, "prediction_length": 2},
        verbose=False,
    )
    model.set_inference_settings(noise_type="fixed_variance", noise_args={"variance": 0.1})

    class _PlainLikelihood:
        def sample(self, raw):
            return raw + 1.0

    model.likelihood = _PlainLikelihood()
    raw = torch.zeros(1, 2, 2)
    assert torch.allclose(model._sample_next(raw), torch.ones(1, 2, 2))

    class _BuggyNoiseLikelihood:
        def sample(self, raw, noise_type=None, noise_args=None):
            raise TypeError("internal bug inside sample")

    model.likelihood = _BuggyNoiseLikelihood()
    with pytest.raises(TypeError, match="internal bug inside sample"):
        model._sample_next(raw)


# ------------------------------------------------------------------
# P2: Darts forward() denormalizes latent & guards predict_steps=None
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p2_darts_forward_denormalizes_latent_and_guards_none_predict_steps():
    """DartsForecastingModel.forward() denormalizes past_target when normIn=True and handles predict_steps=None."""
    model = DartsForecastingModel(
        args={
            "darts_model_name": "NLinearModel",
            "darts_model_args": {
                "input_chunk_length": 4,
                "output_chunk_length": 2,
            },
            "target_dim": 2,
            "normIn": True,
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    model.Mean.copy_(torch.tensor([10.0, -5.0]))
    model.Range.copy_(torch.tensor([2.0, 4.0]))
    model.normSet.fill_(True)
    model.eval()

    past_raw = torch.tensor([[[12.0, 3.0], [14.0, -1.0], [8.0, -9.0], [10.0, -5.0]]])
    fut_raw = torch.tensor([[[11.0, -3.0], [9.0, -7.0]]])
    batch = {"past_target": past_raw, "future_target": fut_raw}

    pred, latent, _ = model(batch)
    assert pred.shape == (1, 2, 2)
    assert torch.allclose(latent, past_raw, atol=1e-6)

    # predict_steps=None in set_inference_settings and predict_step does not crash or double-denormalize
    model.set_inference_settings(predict_steps=None)
    pred_out = model.predict_step((batch, torch.zeros(1, 0)), batch_idx=0)
    assert torch.allclose(pred_out["past_target"], past_raw, atol=1e-6)
    assert torch.allclose(pred_out["future_target"], fut_raw, atol=1e-6)


# ------------------------------------------------------------------
# P3: RotaryProjection bf16 precision, Moirai2 cache_dir/local_files_only, TTM context_length >= 2
# ------------------------------------------------------------------


@pytest.mark.unit
def test_p3_rotary_projection_bf16_positions_above_256():
    """RotaryProjection._init_freq computes positions in fp32 so positions > 256 are not rounded in bf16."""
    rot = RotaryProjection(proj_width=8, num_heads=2, num_groups=1, max_len=16)
    rot.to(dtype=torch.bfloat16)
    rot._init_freq(max_len=300)
    assert rot.cos.dtype == torch.float32
    assert not torch.allclose(rot.cos[256], rot.cos[257])
    assert not torch.allclose(rot.sin[256], rot.sin[257])


@pytest.mark.unit
def test_p3_moirai2_forwards_cache_dir_and_local_files_only():
    """Moirai2 exposes cache_dir/local_files_only and forwards them to Moirai2Module.from_pretrained."""
    fake_prop = MagicMock()
    fake_prop.to.return_value = fake_prop
    fake_prop.quantile_levels = (0.1, 0.5, 0.9)

    with patch(
        "surrogate_dynamics.propagators.moirai2.moirai2.Moirai2Module.from_pretrained",
        return_value=fake_prop,
    ) as mock_fp:
        Moirai2(
            args={
                "pretrain_weights": "Salesforce/moirai-2.0-R-small",
                "context_length": 8,
                "prediction_length": 4,
                "target_dim": 2,
                "cache_dir": "/tmp/hf_cache",
                "local_files_only": True,
            },
            verbose=False,
        )

    mock_fp.assert_called_once_with(
        "Salesforce/moirai-2.0-R-small",
        cache_dir="/tmp/hf_cache",
        local_files_only=True,
    )


@pytest.mark.unit
def test_p3_ttm_rejects_context_length_1():
    """TinyTimeMixer rejects context_length < 2 with a clear ValueError."""
    with pytest.raises(ValueError, match="context_length >= 2"):
        TinyTimeMixer(
            args={
                "pretrain_weights": None,
                "context_length": 1,
                "prediction_length": 2,
                "target_dim": 2,
            },
            verbose=False,
        )
