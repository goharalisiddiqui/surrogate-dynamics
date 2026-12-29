"""
Surrogate Dynamics: Time-series forecasting and surrogate modeling for molecular dynamics.

Extends ``collective-encoder`` with autoregressive propagators (Darts forecasting models,
Moirai2, TinyTimeMixer), probabilistic likelihoods, time-series datasets/datamodules,
long-rollout prediction pipelines, and scientific evaluation plotters.
"""

import os

__version__ = "0.1.0"
LIBRARY_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(LIBRARY_ROOT, "configs")
EXECUTION_DIR = os.getcwd()

from . import (  # noqa: E402
    dataanalysers,
    datamodules,
    datareaders,
    datasets,
    finetuning,
    likelihoods,
    propagators,
    testplotters,
)

__all__ = [
    "__version__",
    "LIBRARY_ROOT",
    "CONFIG_PATH",
    "EXECUTION_DIR",
    "dataanalysers",
    "datamodules",
    "datareaders",
    "datasets",
    "finetuning",
    "likelihoods",
    "propagators",
    "testplotters",
]
