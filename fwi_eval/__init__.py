"""独立二维 FWI 评价接口。仅在创建画布时导入 Matplotlib。"""

from .config import EvaluationConfig, PlotStyle
from .data import (
    GradientSnapshot, HistoryPoint, InversionResult, ModelReference, WaveformData, validate_results,
)
from .diagnostics import (
    depth_error, gradient_update, wavenumber_error,
    plot_depth_error, plot_gradient_update, plot_wavenumber_error,
)
from .figures import (
    plot_convergence, plot_regional_zoom, plot_waveform_comparison,
    plot_velocity_comparison, plot_velocity_error, plot_velocity_profiles,
)
from .metrics import evaluate_models, mean_cc, model_metrics, waveform_metrics
from .plotting import (
    draw_error, draw_gather, draw_history, draw_profile, draw_trace, draw_velocity, pixel_extent_km,
)
from .report import evaluate

__all__ = [
    "EvaluationConfig", "PlotStyle", "ModelReference", "InversionResult", "HistoryPoint",
    "WaveformData", "validate_results", "model_metrics", "evaluate_models", "mean_cc",
    "draw_error", "draw_profile", "draw_velocity", "pixel_extent_km",
    "plot_velocity_comparison", "plot_velocity_error", "plot_velocity_profiles",
    "evaluate", "waveform_metrics", "plot_convergence", "plot_regional_zoom",
    "plot_waveform_comparison", "draw_gather", "draw_history", "draw_trace",
    "GradientSnapshot", "depth_error", "gradient_update", "wavenumber_error",
    "plot_depth_error", "plot_gradient_update", "plot_wavenumber_error",
]
