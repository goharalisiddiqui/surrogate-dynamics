

import collective_encoder  # noqa: F401
from collective_encoder.common.registry import lazy_exports, register

from .timeseries.base import BaseTimeseriesDataModule, TimeseriesDataModule

_BUILTINS = {
    "TIMESERIES":              ("surrogate_dynamics.datamodules.timeseries.base",          "TimeseriesDataModule"),
    "UNIVARIATE_TIMESERIES":   ("surrogate_dynamics.datamodules.timeseries.univariate",    "UnivariateTimeseriesDataModule"),
    "MULTIVARIATE_TIMESERIES": ("surrogate_dynamics.datamodules.timeseries.multivariate",  "MultivariateTimeseriesDataModule"),
    "ATOMISTIC_TRAJECTORY":    ("surrogate_dynamics.datamodules.atomistic_trajectory",     "AtomisticTrajectoryDataModule"),
    "HETEROGENEOUS_ATOMISTIC_TRAJECTORY": ("surrogate_dynamics.datamodules.heterogeneous_atomistic_trajectory", "HeterogeneousAtomisticTrajectoryDataModule"),
    "HETROGENOUS_ATOMISTIC_TRAJECTORY": ("surrogate_dynamics.datamodules.heterogeneous_atomistic_trajectory", "HeterogeneousAtomisticTrajectoryDataModule"),
    "HETRO_ATOMISTIC_TRAJECTORY": ("surrogate_dynamics.datamodules.heterogeneous_atomistic_trajectory", "HeterogeneousAtomisticTrajectoryDataModule"),
}

for _name, (_source, _attr) in _BUILTINS.items():
    register("datamodules", _name, _source, _attr)          # uses the "source:attr" form

_EXPORTS = {t: f"{m}:{t}" for m, t in _BUILTINS.values()}
_EXPORTS["BaseTimeseriesDataModule"] = (
    "surrogate_dynamics.datamodules.timeseries.base:BaseTimeseriesDataModule"
)

__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)

__all__ = ["BaseTimeseriesDataModule", "TimeseriesDataModule"] + [t for m, t in _BUILTINS.values()]
