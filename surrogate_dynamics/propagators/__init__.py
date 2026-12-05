

import collective_encoder
from collective_encoder.common.registry import register, lazy_exports

_BUILTINS = {
    "DARTS":    ("surrogate_dynamics.propagators.darts",   "DartsForecastingModel"),
    "MOIRAI2":  ("surrogate_dynamics.propagators.moirai2.moirai2", "Moirai2"),
    "TTM":      ("surrogate_dynamics.propagators.ttm.ttm", "TinyTimeMixer"),
    "TINYTIMEMIXER": ("surrogate_dynamics.propagators.ttm.ttm", "TinyTimeMixer"),
    "TFT":    ("surrogate_dynamics.propagators.tft",   "PropagatorTFT"),
    "TFT_V2": ("surrogate_dynamics.propagators.tft_v2", "PropagatorTFT"),
    "TFT_LATENT": ("surrogate_dynamics.propagators.tft_latent", "PropagatorTFTLatent"),
    "BGE_TFT": ("surrogate_dynamics.propagators.bge_tft", "BondGraphEncoderTFT"),
    "BGE_TFT_V2": ("surrogate_dynamics.propagators.bge_tft_v2", "BondGraphEncoderTFT"),
}   
for _name, (_source, _attr) in _BUILTINS.items():
    register("models", _name, _source, _attr)          # uses the "source:attr" form

_EXPORTS = {t: f"{m}:{t}" for m, t in _BUILTINS.values()}
_EXPORTS["AutoregressivePropagatorBase"] = (
    "surrogate_dynamics.propagators.base:AutoregressivePropagatorBase"
)

__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)

__all__ = [t for m, t in _BUILTINS.values()] + ["AutoregressivePropagatorBase"]
