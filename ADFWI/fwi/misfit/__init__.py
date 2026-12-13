from importlib import import_module

from .base import Misfit
from .L1 import Misfit_waveform_L1
from .L2 import Misfit_waveform_L2
from .SmoothL1 import Misfit_waveform_smoothL1
from .Weighted_L1_L2 import Misfit_weighted_L1_and_L2
from .StudentT import Misfit_waveform_studentT

from .Envelope import Misfit_envelope
from .GlobalCorrelation import Misfit_global_correlation
from .Weci import Misfit_weighted_ECI

from .TravelTime import Misfit_traveltime
from .Normalized_Integration_method import Misfit_NIM
from .ws_duot import Misfit_WS_dUOT

_OPTIONAL_MISFITS = {
    "Misfit_sdtw": (".SoftDTW", "Misfit_sdtw", "pysdtw"),
    "Misfit_weighted_DTW_GC": (".WDGC", "Misfit_weighted_DTW_GC", "pysdtw"),
    "Misfit_wasserstein_sinkhorn": (".Wasserstein_sinkhorn", "Misfit_wasserstein_sinkhorn", "geomloss"),
    "Misfit_wasserstein_1d": (".Wasserstein_1d", "Misfit_wasserstein_1d", "geomloss/POT/scipy"),
    "Misfit_Wasserstein1": (".Wasserstein_1", "Misfit_Wasserstein1", "scipy"),
}


def __getattr__(name):
    if name in _OPTIONAL_MISFITS:
        module_name, attr_name, dep = _OPTIONAL_MISFITS[name]
        try:
            module = import_module(module_name, __name__)
        except ImportError as exc:
            raise ImportError(
                f"{name} requires optional dependency ({dep}): {exc}"
            ) from exc
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
