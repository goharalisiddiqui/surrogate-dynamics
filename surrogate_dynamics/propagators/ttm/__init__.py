"""TinyTimeMixer (TTM) propagator package.

Upstream Provenance
-------------------
``configuration_tinytimemixer.py`` and ``modeling_tinytimemixer.py`` are vendored
and minimally adapted (e.g. bfloat16/float16 FFT upcasting) from IBM Granite
``granite-tsfm`` (https://github.com/ibm-granite/granite-tsfm), licensed under
the Apache License 2.0.
"""

from surrogate_dynamics.propagators.ttm.configuration_tinytimemixer import (
    TinyTimeMixerConfig,
)
from surrogate_dynamics.propagators.ttm.modeling_tinytimemixer import (
    TinyTimeMixerForPrediction,
    TinyTimeMixerModel,
)
from surrogate_dynamics.propagators.ttm.revisions import (
    TTM_REVISION_CATALOG,
    resolve_ttm_revision,
)
from surrogate_dynamics.propagators.ttm.ttm import TinyTimeMixer

__all__ = [
    "TinyTimeMixer",
    "TinyTimeMixerConfig",
    "TinyTimeMixerForPrediction",
    "TinyTimeMixerModel",
    "TTM_REVISION_CATALOG",
    "resolve_ttm_revision",
]
