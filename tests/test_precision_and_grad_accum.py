"""Unit tests for precision (fp64/fp32/bf16) and grad accumulation."""

import collective_encoder.ce_run_base as crb
import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from collective_encoder.trainer import run_training_experiment
from torch import nn
from torch.utils.data import DataLoader

import surrogate_dynamics  # noqa: F401  (registers DARTS propagator)
from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule
from surrogate_dynamics.datasets.darts_timeseries import DartsTimeseriesDataset
from surrogate_dynamics.finetuning.lora import LoRALinear
from surrogate_dynamics.propagators.darts import DartsForecastingModel


class _Float64DartsToyDataModule(BaseTimeseriesDataModule):
    """Minimal float64 DartsTimeseriesDataset DataModule for precision tests."""

    def __init__(
        self,
        n_train: int = 8,
        n_val: int = 4,
        ctx: int = 8,
        pred: int = 4,
        dim: int = 3,
    ):
        pl.LightningDataModule.__init__(self)
        self.batch_size = 2
        self.val_batch_size = 2
        self.test_batch_size = 2
        self.input_chunk_length = ctx
        self.output_chunk_length = pred
        self.context_length = ctx
        self.prediction_length = pred
        self.sequence_length = ctx + pred

        rng = np.random.default_rng(0)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            train_arr = rng.standard_normal((n_train, ctx + pred, dim))
            val_arr = rng.standard_normal((n_val, ctx + pred, dim))
            ds_args = {"context_length": ctx, "prediction_length": pred}
            self.train_data = DartsTimeseriesDataset(
                datapoints=train_arr,
                labels=np.zeros((n_train, 1)),
                args=ds_args,
            )
            self.val_data = DartsTimeseriesDataset(
                datapoints=val_arr,
                labels=np.zeros((n_val, 1)),
                args=ds_args,
            )
            self.test_data = self.val_data
        finally:
            torch.set_default_dtype(prev_dtype)

    def _calculate_indices(self):
        pass

    def _create_datasets(self):
        pass

    def get_context_length(self):
        return self.context_length

    def get_prediction_length(self):
        return self.prediction_length

    def get_any_dataset(self):
        return self.train_data

    def get_datapoint_shape(self):
        return self.train_data.get_datapoint_shape()

    def get_label_names(self):
        return ["dummy"]

    def train_dataloader(self):
        return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=False)

    def val_dataloader(self):
        return DataLoader(self.val_data, batch_size=self.val_batch_size, shuffle=False)

    def test_dataloader(self):
        return DataLoader(
            self.test_data, batch_size=self.test_batch_size, shuffle=False
        )


def test_lora_linear_respects_bf16_autocast_and_casts_outside_autocast():
    base = nn.Linear(8, 6, dtype=torch.float32)
    lora = LoRALinear(base, r=4, alpha=8.0, dropout=0.0)

    # Under CPU bf16 autocast, output should stay bfloat16 (no forced fp32 upcast)
    x_bf16 = torch.randn(3, 8, dtype=torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_autocast = lora(x_bf16)
    assert out_autocast.dtype == torch.bfloat16

    # Outside autocast, float64 input is cast to base weight dtype (float32)
    x_fp64 = torch.randn(3, 8, dtype=torch.float64)
    out_fp32 = lora(x_fp64)
    assert out_fp32.dtype == torch.float32


def test_darts_propagator_uses_active_default_dtype():
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = DartsForecastingModel(
            args={
                "darts_model_name": "NLinearModel",
                "darts_model_args": {
                    "input_chunk_length": 8,
                    "output_chunk_length": 4,
                },
                "target_dim": 3,
                "prediction_type": "teacher_forced",
            }
        )
        assert next(model.propagator.parameters()).dtype == torch.float32
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_darts_training_with_precision_and_grad_accum_on_fp64_datamodule(
    tmp_path, monkeypatch, precision
):
    dm = _Float64DartsToyDataModule(n_train=8, n_val=4, ctx=8, pred=4, dim=3)
    assert dm.train_data[0][0]["past_target"].dtype == torch.float64

    captured = {}
    orig_load_model = crb.load_model

    def _spy_load_model(cfg, metargs, loaded_dm):
        m = orig_load_model(cfg, metargs, loaded_dm)
        captured["model"] = m
        return m

    monkeypatch.setattr(crb, "load_datamodule", lambda cfg, metargs: dm)
    monkeypatch.setattr(crb, "load_model", _spy_load_model)

    run_dir = tmp_path / f"darts_{precision}"
    run_dir.mkdir()
    config = {
        "nepochs": 1,
        "nogpu": True,
        "precision": precision,
        "accumulate_grad_batches": 2,
        "ema": True,
        "early_stopping": False,
        "model_type": "DARTS",
        "model_args": {
            "darts_model_name": "NLinearModel",
            "darts_model_args": {
                "input_chunk_length": 8,
                "output_chunk_length": 4,
            },
            "prediction_type": "teacher_forced",
        },
        "lrate": 1e-3,
        "weight_decay": 0.0,
        "normIn": False,
    }
    metargs = {"run_dir": str(run_dir), "verbose": False, "root_logger_name": "test"}

    res = run_training_experiment(config, metargs)
    assert "val_loss" in res
    assert next(captured["model"].propagator.parameters()).dtype == torch.float32


def test_darts_dataset_uses_active_default_dtype_during_prepare():
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        arr = np.zeros((4, 12, 3), dtype=np.float64)
        ds = DartsTimeseriesDataset(
            datapoints=arr,
            labels=np.zeros((4, 1)),
            args={"context_length": 8, "prediction_length": 4},
        )
        sample, label = ds[0]
        assert ds.dtype == torch.float32
        assert sample["past_target"].dtype == torch.float32
        assert sample["future_target"].dtype == torch.float32
        assert label.dtype == torch.float32
    finally:
        torch.set_default_dtype(prev_dtype)


def test_predictor_precision_device_and_bf16_rollout(tmp_path):
    from surrogate_dynamics.predictor import (
        _resolve_predictor_device,
        _resolve_predictor_precision,
        _tensor_to_numpy,
    )

    run_dir = tmp_path / "trained_run"
    (run_dir / "checkpoints").mkdir(parents=True)
    ckpt_file = run_dir / "checkpoints" / "best.ckpt"
    ckpt_file.write_bytes(b"")
    (run_dir / "run_config.yaml").write_text("precision: bf16\n", encoding="utf-8")

    # Inherits precision from run directory or explicit .ckpt path
    assert _resolve_predictor_precision({"load_model": str(run_dir)}) == (
        "bf16",
        "bf16-mixed",
        torch.float32,
    )
    assert _resolve_predictor_precision({"load_model": str(ckpt_file)}) == (
        "bf16",
        "bf16-mixed",
        torch.float32,
    )
    # Explicit precision overrides run_config.yaml
    assert _resolve_predictor_precision(
        {"load_model": str(run_dir), "precision": "fp32"}
    ) == ("fp32", "32-true", torch.float32)
    # Default fallback
    assert _resolve_predictor_precision({}) == ("fp64", "64-true", torch.float64)

    # Device resolution respects nogpu=True
    assert _resolve_predictor_device({"nogpu": True}) == torch.device("cpu")

    # Rollout with float64 warmup on float32 model under bf16 autocast works cleanly
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = DartsForecastingModel(
            args={
                "darts_model_name": "NLinearModel",
                "darts_model_args": {
                    "input_chunk_length": 8,
                    "output_chunk_length": 4,
                },
                "target_dim": 3,
                "prediction_type": "autoregressive",
            }
        ).to(dtype=torch.float32)
        warmup_fp64 = torch.randn(1, 8, 3, dtype=torch.float64)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            traj = model.rollout(warmup=warmup_fp64, n_steps=10, show_progress=False)
        assert traj.shape == (10, 3)
        assert traj.dtype == torch.float32
        arr = _tensor_to_numpy(traj)
        assert arr.shape == (10, 3)
        assert np.all(np.isfinite(arr))
    finally:
        torch.set_default_dtype(prev_dtype)
