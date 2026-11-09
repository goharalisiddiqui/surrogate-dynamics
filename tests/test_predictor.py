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

