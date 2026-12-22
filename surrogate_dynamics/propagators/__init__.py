"""Time-series forecasting propagator models registered under ``"models"``."""

import collective_encoder  # noqa: F401
from collective_encoder.common.registry import lazy_exports, register

_BUILTINS = {
    "DARTS": ("surrogate_dynamics.propagators.darts", "DartsForecastingModel"),
    "MOIRAI2": ("surrogate_dynamics.propagators.moirai2.moirai2", "Moirai2"),
    "TTM": ("surrogate_dynamics.propagators.ttm.ttm", "TinyTimeMixer"),
    "TINYTIMEMIXER": ("surrogate_dynamics.propagators.ttm.ttm", "TinyTimeMixer"),
}
for _name, (_source, _attr) in _BUILTINS.items():
    register("models", _name, _source, _attr)

_EXPORTS = {t: f"{m}:{t}" for m, t in _BUILTINS.values()}
_EXPORTS["AutoregressivePropagatorBase"] = (
    "surrogate_dynamics.propagators.base:AutoregressivePropagatorBase"
)

__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)

__all__ = list(_EXPORTS.keys())
