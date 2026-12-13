from importlib import import_module

from .utils import (numpy2tensor, tensor2numpy, gpu2cpu, list2numpy, numpy2list)
from .wavelets import wavelet

_LAZY_EXPORTS = {
    "build_layer_model": ".velocityDemo",
    "get_smooth_layer_model": ".velocityDemo",
    "load_marmousi_model": ".velocityDemo",
    "get_linear_vel_model": ".velocityDemo",
    "get_linear_marmousi2_model": ".velocityDemo",
    "resample_marmousi_model": ".velocityDemo",
    "get_smooth_marmousi_model": ".velocityDemo",
    "load_overthrust_model": ".velocityDemo",
    "load_overthrust_initial_model": ".velocityDemo",
    "resample_overthrust_model": ".velocityDemo",
    "build_anomaly_background_model": ".velocityDemo",
    "get_anomaly_model": ".velocityDemo",
    "load_valhall_model": ".velocityDemo",
    "get_smooth_valhall_model": ".velocityDemo",
    "load_hess_model": ".velocityDemo",
    "get_smooth_hess_model": ".velocityDemo",
    "get_linear_hess_model": ".velocityDemo",
    "calculate_spectrum": ".frequency_domin_process",
    "filter_low_frequencies_zero_phase": ".frequency_domin_process",
    "plot_spectrum": ".frequency_domin_process",
    "plot_frequency_distribution": ".frequency_domin_process",
    "plot_filtered_data": ".frequency_domin_process",
}

__all__ = [
    "numpy2tensor",
    "tensor2numpy",
    "gpu2cpu",
    "list2numpy",
    "numpy2list",
    "wavelet",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
