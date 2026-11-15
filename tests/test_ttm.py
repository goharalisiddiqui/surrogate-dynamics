"""Unit and integration tests for the TinyTimeMixer (TTM) propagator."""

from pathlib import Path

import numpy as np
import pytest
import torch

import surrogate_dynamics
from collective_encoder.common.registry import get_module
from surrogate_dynamics.datamodules.timeseries import TimeseriesDataModule
from surrogate_dynamics.finetuning.lora import LoRALinear
from surrogate_dynamics.predictor import main as predictor_main
from surrogate_dynamics.propagators.ttm import (
    TinyTimeMixer,
    TinyTimeMixerConfig,
    TinyTimeMixerForPrediction,
    resolve_ttm_revision,
)


def _create_plumed_colvar(
    filepath: Path, n_frames: int = 80, n_features: int = 2
) -> Path:
    """Create a synthetic PLUMED COLVAR file for testing."""
    cols = [f"cv{i}" for i in range(1, n_features + 1)]
    header = "#! FIELDS time " + " ".join(cols) + "\n"
    rng = np.random.default_rng(123)
    times = np.arange(n_frames, dtype=np.float64).reshape(-1, 1)
    values = np.sin(times * 0.1) + 0.05 * rng.standard_normal((n_frames, n_features))
    data = np.hstack([times, values])
    lines = [header] + [" ".join(f"{v:.6f}" for v in row) + "\n" for row in data]
    filepath.write_text("".join(lines))
    return filepath


@pytest.mark.unit
def test_ttm_registry_and_revision_resolver():
    """Verify TTM is registered in the models registry and resolves HF revisions."""
    cls_ttm = get_module("models", "TTM")
    cls_full = get_module("models", "TINYTIMEMIXER")
    assert cls_ttm is TinyTimeMixer
    assert cls_full is TinyTimeMixer

    # Short context (16, 8) -> picks 52-16-ft-r2.1 for r2
    rev_short = resolve_ttm_revision(
        "ibm-granite/granite-timeseries-ttm-r2",
        context_length=16,
        prediction_length=8,
        revision="auto",
    )
    assert rev_short == "52-16-ft-r2.1"

    # Standard (512, 96) with prefer_ft=False -> main
    rev_std = resolve_ttm_revision(
        "ibm-granite/granite-timeseries-ttm-r2",
        context_length=512,
        prediction_length=96,
        revision="auto",
        prefer_ft=False,
    )
    assert rev_std == "main"

    # Explicit revision is preserved as-is
    assert (
        resolve_ttm_revision(
            "ibm-granite/granite-timeseries-ttm-r2",
            context_length=16,
            prediction_length=8,
            revision="1024-192-r2",
        )
        == "1024-192-r2"
    )


@pytest.mark.unit
def test_ttm_from_scratch_forward_and_rollout():
    """Verify TTM initialized from scratch runs forward, loss, metrics, and rollout."""
    model = TinyTimeMixer(
        args={
            "pretrain_weights": None,
            "context_length": 8,
            "prediction_length": 4,
            "target_dim": 3,
            "patch_length": 2,
            "patch_stride": 2,
            "d_model": 8,
            "decoder_d_model": 8,
            "num_layers": 2,
            "decoder_num_layers": 1,
            "prediction_type": "teacher_forced",
        }
    )
    assert model.get_context_length() == 8
    assert model.get_prediction_length() == 4

    batch_data = {
        "past_target": torch.randn(4, 8, 3),
        "future_target": torch.randn(4, 4, 3),
    }
    point_pred, past_target, meta = model(batch_data)
    assert point_pred.shape == (4, 4, 3)
    assert past_target.shape == (4, 8, 3)

    loss_val, _ = model.loss_prop(batch_data, past_target, point_pred, None, meta)
    mae_val, _ = model.metric_mae_prop(batch_data, past_target, point_pred, None, meta)
    assert loss_val.ndim == 0 and torch.isfinite(loss_val)
    assert mae_val.ndim == 0 and torch.isfinite(mae_val)

    # Multi-step rollout with and without warmup
    ctx = torch.randn(1, 8, 3)
    roll_no_warmup = model.rollout(ctx, n_steps=10, include_warmup=False)
    assert roll_no_warmup.shape == (10, 3)

    roll_with_warmup = model.rollout(ctx, n_steps=10, include_warmup=True)
    assert roll_with_warmup.shape == (18, 3)
    assert torch.allclose(roll_with_warmup[:8, :], ctx[0])


@pytest.mark.unit
def test_ttm_pretrained_loading_padding_and_finetuning(tmp_path):
    """Verify loading a pretrained TTM checkpoint with context padding, LoRA, and freeze_backbone."""
    # Create and save a synthetic "pretrained" TTM checkpoint with (context_length=52, prediction_length=16)
    ckpt_dir = tmp_path / "ttm_52_16"
    base_cfg = TinyTimeMixerConfig(
        context_length=52,
        prediction_length=16,
        patch_length=4,
        patch_stride=4,
        num_input_channels=1,
        d_model=8,
        decoder_d_model=8,
        num_layers=2,
        decoder_num_layers=2,
    )
    base_model = TinyTimeMixerForPrediction(base_cfg)
    base_model.save_pretrained(ckpt_dir)

    # 1. Load with shorter context_length=16 and prediction_length=8 + freeze_backbone=True
    model_frozen = TinyTimeMixer(
        args={
            "pretrain_weights": str(ckpt_dir),
            "context_length": 16,
            "prediction_length": 8,
            "target_dim": 4,
            "prediction_type": "teacher_forced",
            "freeze_backbone": True,
        }
    )
    assert model_frozen.get_context_length() == 16
    assert model_frozen.get_prediction_length() == 8
    assert model_frozen.pretrained_context_length == 52
    assert model_frozen.pretrained_prediction_length == 16

    # Check backbone is frozen while decoder and head remain trainable
    assert all(not p.requires_grad for p in model_frozen.propagator.backbone.parameters())
    assert any(p.requires_grad for p in model_frozen.propagator.decoder.parameters())
    assert any(p.requires_grad for p in model_frozen.propagator.head.parameters())

    # Check forward with shorter context (16 < 52) and horizon slicing (8 < 16)
    batch_data = {
        "past_target": torch.randn(2, 16, 4),
        "future_target": torch.randn(2, 8, 4),
    }
    point_pred, _, meta = model_frozen(batch_data)
    assert point_pred.shape == (2, 8, 4)

    # 2. Load with LoRA enabled
    model_lora = TinyTimeMixer(
        args={
            "pretrain_weights": str(ckpt_dir),
            "context_length": 16,
            "prediction_length": 8,
            "target_dim": 4,
            "prediction_type": "teacher_forced",
            "lora": True,
            "lora_args": {
                "r": 4,
                "alpha": 8.0,
                "dropout": 0.05,
                "target_modules": ["fc1", "fc2", "attn_layer"],
                "trainable_modules": ["head"],
            },
        }
    )
    lora_layers = [
        m for m in model_lora.propagator.modules() if isinstance(m, LoRALinear)
    ]
    assert len(lora_layers) > 0
    trainable = model_lora._get_train_params()
    assert len(trainable) > 0
    out_lora, lat_lora, meta_lora = model_lora(batch_data)
    loss, _ = model_lora.loss_prop(
        batch_data, lat_lora, out_lora, None, meta_lora
    )
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in trainable
    )


@pytest.mark.integration
def test_ttm_predictor_integration(tmp_path):
    """Verify TTM works with load_model_for_prediction, BaseTimeseriesDataModule, and rollout."""
    from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule
    from surrogate_dynamics.predictor import load_model_for_prediction

    class MockTSDataModule(BaseTimeseriesDataModule):
        def __init__(self, ctx_len: int, pred_len: int):
            self._ctx = ctx_len
            self._pred = pred_len

        def get_context_length(self) -> int:
            return self._ctx

        def get_prediction_length(self) -> int:
            return self._pred

    dm = MockTSDataModule(ctx_len=6, pred_len=3)

    # Save a local pretrained TTM checkpoint with context_length=16, prediction_length=8
    ckpt_dir = tmp_path / "ttm_ckpt"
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
    )
    TinyTimeMixerForPrediction(base_cfg).save_pretrained(ckpt_dir)

    config = {
        "model_type": "TTM",
        "model_args": {
            "pretrain_weights": str(ckpt_dir),
            "context_length": 6,
            "prediction_length": 3,
            "target_dim": 2,
        },
        "likelihood": None,
        "likelihood_args": None,
        "test_plotters": None,
    }
    metargs = {
        "verbose": False,
        "root_logger_name": "collective_encoder",
        "run_dir": str(tmp_path),
    }

    model = load_model_for_prediction(config, metargs, dm=dm)
    assert isinstance(model, TinyTimeMixer)
    model.validate_datamodule_lengths(datamodule=dm, stage="predict")

    warmup = torch.randn(1, 6, 2)
    traj = model.rollout(warmup, n_steps=9, include_warmup=True)
    # 6 warmup steps + 9 predicted steps = 15 steps
    assert traj.shape == (15, 2)
    assert torch.allclose(traj[:6], warmup[0])
