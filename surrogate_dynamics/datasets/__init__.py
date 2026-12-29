import collective_encoder  # noqa: F401
from collective_encoder.common.registry import lazy_exports, register

_BUILTINS = {
    "TIMESERIES": ("surrogate_dynamics.datasets.timeseries", "TimeseriesDataset"),
    "DARTS_TIMESERIES": ("surrogate_dynamics.datasets.darts_timeseries", "DartsTimeseriesDataset"),
    "ATOMISTIC_DARTS": ("surrogate_dynamics.datasets.atomistic_darts", "AtomisticDarts"),
}

for _name, (_source, _attr) in _BUILTINS.items():
    register("datasets", _name, _source, _attr)          # uses the "source:attr" form

__getattr__, __dir__ = lazy_exports(
    __name__, {t: f"{m}:{t}" for m, t in _BUILTINS.values()}
)

__all__ = [t for m, t in _BUILTINS.values()]
