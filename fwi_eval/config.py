"""科学评价参数和显示参数分离。此模块不加载 Matplotlib。"""

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np


def _limits(name, values):
    """检查有物理单位的有序范围，返回浮点上下界。"""
    if len(values) != 2 or not np.isfinite(values).all() or values[0] >= values[1]:
        raise ValueError(f"invalid {name}")
    return tuple(map(float, values))


@dataclass(frozen=True)
class EvaluationConfig:
    """剖面位置用 m，单道显示窗用 s，CC 阈值相对于各自道标准差最大值。"""

    profiles_x_m: Sequence[float] = ()
    trace_window_s: Optional[Tuple[float, float]] = None
    cc_relative_threshold: float = 1e-12
    roi_x_m: Optional[Tuple[float, float]] = None
    roi_z_m: Optional[Tuple[float, float]] = None
    broadband_hz: Optional[Tuple[float, float]] = None
    history_band: str = "broadband"
    shot_id: Optional[int] = None

    def __post_init__(self):
        if len(self.profiles_x_m) and (not 2 <= len(self.profiles_x_m) <= 4
                                      or not np.isfinite(self.profiles_x_m).all()):
            raise ValueError("profiles_x_m requires 2 to 4 finite positions")
        if self.trace_window_s is not None:
            _limits("trace_window_s", self.trace_window_s)
        if not 0 <= self.cc_relative_threshold < 1:
            raise ValueError("invalid CC relative threshold")
        if (self.roi_x_m is None) != (self.roi_z_m is None):
            raise ValueError("ROI requires both axes")
        for name in ("roi_x_m", "roi_z_m", "broadband_hz"):
            if getattr(self, name) is not None:
                _limits(name, getattr(self, name))
        if self.history_band not in ("broadband", "stage"):
            raise ValueError("history_band must be broadband or stage")


def _methods():
    """返回固定线型表。V4-DW 沿用原比较入口默认顺序对应的 tab10 颜色。"""
    return {
        "true": dict(color="black", linestyle="-", linewidth=1.5),
        "initial": dict(color="#666666", linestyle="--", linewidth=1.2),
        "l2": dict(color="#1f77b4", linestyle="-.", linewidth=1.1),
        "ws_duot": dict(color="#ff7f0e", linestyle="-", linewidth=1.1),
        "hybrid": dict(color="#2ca02c", linestyle=":", linewidth=1.2),
        "hybrid_to_multiscale_l2": dict(color="#1f77b4", linestyle=":", linewidth=1.2),
        "l2_to_multiscale_l2": dict(color="#ff7f0e", linestyle="-.", linewidth=1.1),
        "ws_to_multiscale_l2": dict(color="#2ca02c", linestyle="-", linewidth=1.1),
    }


@dataclass(frozen=True)
class PlotStyle:
    """系列实验共用的显示参数。速度及对称误差范围由调用者显式给定，单位 m/s。"""

    vp_limits_m_s: Tuple[float, float]
    error_limits_m_s: Tuple[float, float]
    methods: Mapping[str, Mapping] = field(default_factory=_methods)
    show_method_starts: bool = False
    vp_cmap: str = "viridis"
    error_cmap: str = "RdBu_r"
    gather_cmap: str = "gray"
    residual_gain: float = 1.0
    residual_limit: Optional[float] = None
    normalize_gradient_panels: bool = False
    single_width_in: float = 3.5
    double_width_in: float = 7.0
    fonts: Sequence[str] = ("Arial", "Helvetica", "DejaVu Sans")
    font_size_pt: float = 8.0
    formats: Sequence[str] = ("png",)
    dpi: int = 300

    def __post_init__(self):
        _limits("vp_limits_m_s", self.vp_limits_m_s)
        lo, hi = _limits("error_limits_m_s", self.error_limits_m_s)
        if lo != -hi:
            raise ValueError("error_limits_m_s must be symmetric about zero")
        for value in (self.single_width_in, self.double_width_in, self.font_size_pt,
                      self.dpi, self.residual_gain, self.residual_limit):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("dimensions, dpi, gain and fixed amplitude must be positive")
        if not self.formats or not set(self.formats) <= {"png", "pdf"}:
            raise ValueError("formats must contain png and/or pdf")
        if not self.fonts or isinstance(self.fonts, str):
            raise ValueError("provide a font fallback sequence")
        if not {"true", "initial"} <= self.methods.keys():
            raise ValueError("methods must include true and initial")
        for name, line in self.methods.items():
            if not {"color", "linestyle", "linewidth"} <= line.keys() or line["linewidth"] <= 0:
                raise ValueError(f"incomplete line style for {name}")
