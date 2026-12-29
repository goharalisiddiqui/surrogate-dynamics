"""Unit tests for propagator, LoRA, and dataset fixes from remediation Phases 1 & 2."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from surrogate_dynamics.datasets.darts_timeseries import DartsTimeseriesDataset
from surrogate_dynamics.finetuning.lora import LoRALinear, apply_lora_to_module
from surrogate_dynamics.propagators.darts import DartsForecastingModel
from surrogate_dynamics.propagators.moirai2.moirai2 import Moirai2
from surrogate_dynamics.propagators.ttm.ttm import TinyTimeMixer


def _make_tiny_moirai2(**extra_args) -> Moirai2:
    args = {
        "context_length": 8,
        "prediction_length": 4,
        "target_dim": 2,
        "hidden_dim": 64,
        "ff_dim": 64,
        "num_layers": 1,
        "patch_size": 4,
        "max_seq_length": 32,
        "dropout_p": 0.0,
        "dropout_attn_p": 0.5,
        "scaling": True,
        "prediction_type": "teacher_forced",
        "weight_decay": 0.01,
        "lrate": 1e-3,
    }
    args.update(extra_args)
    return Moirai2(args=args, verbose=False)


def _make_tiny_ttm(**extra_args) -> TinyTimeMixer:
    args = {
        "context_length": 8,
        "prediction_length": 4,
        "target_dim": 2,
        "pretrain_weights": None,
        "patch_length": 4,
        "patch_stride": 4,
        "d_model": 16,
        "num_layers": 1,
        "decoder_num_layers": 1,
        "decoder_d_model": 16,
        "prediction_type": "teacher_forced",
        "weight_decay": 0.01,
        "lrate": 1e-3,
    }
    args.update(extra_args)
    return TinyTimeMixer(args=args, verbose=False)


@pytest.mark.unit
def test_adamw_weight_decay_on_moirai2_and_ttm() -> None:
    """configure_optimizers with AdamW and weight_decay > 0 works without crashing on bound-method losses."""
    for model in (
        _make_tiny_moirai2(optimizer="AdamW"),
        _make_tiny_ttm(optimizer="AdamW"),
    ):
        opt_cfg = model.configure_optimizers()
        opt = opt_cfg["optimizer"] if isinstance(opt_cfg, dict) else opt_cfg
        assert isinstance(opt, torch.optim.AdamW)
        assert len(opt.param_groups) >= 1


@pytest.mark.unit
def test_moirai2_eval_dropout_disabled_and_zero_step_rollout() -> None:
    """Moirai2 attention dropout is inactive in eval mode and rollout(n_steps=0) terminates."""
    model = _make_tiny_moirai2(dropout_attn_p=0.8)
    model.eval()
    x = torch.randn(2, 8, 2, dtype=torch.float32)
    model.float()

    with torch.no_grad():
        out1, _, _ = model(x)
        out2, _, _ = model(x)
    assert torch.allclose(out1, out2)

    empty_traj = model.rollout(warmup=x[0], n_steps=0, include_warmup=False, show_progress=False)
    assert empty_traj.shape == (0, 2)

    warmup_only = model.rollout(warmup=x[0], n_steps=0, include_warmup=True, show_progress=False)
    assert warmup_only.shape == (8, 2)


@pytest.mark.unit
def test_moirai2_bf16_autocast_forward_and_multi_step_quantile() -> None:
    """Moirai2 forward pass (including multi-step torch.quantile) runs cleanly under bf16 autocast."""
    model = _make_tiny_moirai2(
        context_length=8,
        prediction_length=8,
        patch_size=4,
        num_predict_token=1,
    ).float()
    model.eval()
    batch = {
        "past_target": torch.randn(2, 8, 2, dtype=torch.float32),
        "future_target": torch.randn(2, 8, 2, dtype=torch.float32),
    }
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        pred, past, meta = model(batch)
    assert pred.shape == (2, 8, 2)
    assert torch.isfinite(pred).all()
    assert meta["quantile_preds"].shape[0] == 2


@pytest.mark.unit
def test_moirai2_extract_args_preserves_explicit_overrides() -> None:
    """extract_args_from_datamodule does not overwrite explicit user context/prediction lengths."""

    class _DummyDS:
        context_length = 64
        prediction_length = 32

    class _DummyDM:
        input_chunk_length = 64
        output_chunk_length = 32

        def get_any_dataset(self):
            return _DummyDS()

    extracted = Moirai2.extract_args_from_datamodule(
        _DummyDM(), {"context_length": 16, "prediction_length": 8, "target_dim": 3}
    )
    assert extracted["context_length"] == 16
    assert extracted["prediction_length"] == 8


@pytest.mark.unit
def test_lora_merged_buffer_roundtrip_and_double_wrap_guard() -> None:
    """LoRALinear preserves merged state in state_dict and apply_lora_to_module avoids double wrapping."""
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, r=2, alpha=4.0, dropout=0.0)
    with torch.no_grad():
        lora.lora_A.fill_(0.25)
        lora.lora_B.fill_(0.5)

    x = torch.randn(4, 8)
    y_unmerged = lora(x)
    lora.merge()
    assert lora.merged is True
    y_merged = lora(x)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-5)

    # Save and reload into a fresh LoRALinear — must NOT double-apply B @ A
    sd = lora.state_dict()
    assert "_merged" in sd and bool(sd["_merged"].item()) is True

    reloaded = LoRALinear(nn.Linear(8, 6), r=2, alpha=4.0, dropout=0.0)
    reloaded.load_state_dict(sd)
    assert reloaded.merged is True
    y_reloaded = reloaded(x)
    assert torch.allclose(y_merged, y_reloaded, atol=1e-5)

    # Double-wrap guard in apply_lora_to_module
    container = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    summary = apply_lora_to_module(container, r=2, target_modules="all_linear")
    assert len(summary["replaced_layers"]) == 2
    assert isinstance(container[0], LoRALinear)
    with pytest.raises(ValueError, match="No nn.Linear layers"):
        apply_lora_to_module(container, r=2, target_modules="all_linear")


@pytest.mark.unit
def test_darts_get_norm_len_and_non_mutable_defaults() -> None:
    """DartsForecastingModel resolves nested target_dim and avoids shared mutable class defaults."""
    assert DartsForecastingModel._OPTIONAL_ARGS["darts_model_args"] is None
    assert DartsForecastingModel._OPTIONAL_ARGS["loss_fn"] is None

    m = DartsForecastingModel(
        args={
            "darts_model_name": "NLinearModel",
            "darts_model_args": {
                "input_chunk_length": 8,
                "output_chunk_length": 4,
            },
            "target_dim": 5,
            "prediction_type": "teacher_forced",
        },
        verbose=False,
    )
    assert m.get_norm_len() == 5
    # Verify set_inference_settings accepts short positive rollout steps
    m.set_inference_settings(predict_steps=4)
    assert m.inference_settings["predict_steps"] == 4


@pytest.mark.unit
def test_darts_timeseries_dataset_memory_and_dtype_and_short_series() -> None:
    """DartsTimeseriesDataset drops raw TimeSeries by default, preserves fp64, and handles short series."""
    rng = np.random.default_rng(123)
    arr = rng.normal(size=(4, 12, 3)).astype(np.float64)
    labels = np.zeros((4, 1), dtype=np.float64)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ds = DartsTimeseriesDataset(
            datapoints=arr,
            labels=labels,
            args={"context_length": 8, "prediction_length": 4},
            verbose=False,
        )
        # Raw TimeSeries lists released when keep_raw_timeseries=False (default)
        assert ds.timeseries_list == []
        # Reconstructed on demand via get_timeseries
        ts0 = ds.get_timeseries(0)
        assert len(ts0) == 12
        assert ds[0][0]["past_target"].dtype == torch.float64

        # Short series with n_steps <= prediction_length preserves real future targets
        short_arr = np.arange(1, 5, dtype=np.float64).reshape(1, 4, 1)
        ds_short = DartsTimeseriesDataset(
            datapoints=short_arr,
            labels=np.zeros((1, 1)),
            args={"context_length": 4, "prediction_length": 4},
            verbose=False,
        )
        fut = ds_short[0][0]["future_target"].squeeze(-1).numpy()
        np.testing.assert_allclose(fut, np.array([1.0, 2.0, 3.0, 4.0]))
    finally:
        torch.set_default_dtype(prev_dtype)
