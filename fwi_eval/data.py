"""二维声学 FWI 数据契约。坐标用 m，速度用 m/s，时间用 s，不隐式转置或重采样。"""

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np


def _array(name, value, ndim, shape=None):
    """校验实数数组的维数、形状及有限性，返回原单位的 NumPy 视图。"""
    a = np.asarray(value)
    if a.ndim != ndim or not a.size or (shape is not None and a.shape != shape):
        raise ValueError(f"{name}: expected {shape or str(ndim) + 'D'}, got {a.shape}")
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a


def _axis(name, values):
    """返回递增均匀的 float64 节点坐标，单位由字段名指定。"""
    raw = _array(name, values, 1)
    axis = raw.astype(np.float64, copy=False)
    # float32 时间轴相邻差分会放大末位舍入误差。对照首末节点定义的直线，
    # 容许原始坐标量级的两个舍入单位，保留输入坐标，不改变采样。
    eps = np.finfo(raw.dtype).eps if raw.dtype.kind == "f" else np.finfo(float).eps
    tolerance = 2 * eps * np.max(np.abs(axis))
    regular = np.linspace(axis[0], axis[-1], axis.size)
    if axis.size < 2 or np.any(np.diff(axis) <= 0) or np.any(np.abs(axis - regular) > tolerance):
        raise ValueError(f"{name} must have at least two uniformly spaced increasing nodes")
    return axis


def _mask(name, values, shape):
    """检查 [z,x] 布尔掩膜，拒绝空区域及隐式数值转换。"""
    mask = np.asarray(values)
    if mask.dtype != np.bool_ or mask.shape != shape or not mask.any():
        raise ValueError(f"{name} must be a nonempty boolean mask of shape {shape}")
    return mask


def _velocity(name, values, shape=None):
    """检查 [z,x] 物理速度场，要求 m/s 单位的正值。"""
    vp = _array(name, values, 2, shape)
    if np.any(vp <= 0):
        raise ValueError(f"{name} must be positive")
    return vp


@dataclass
class ModelReference:
    """共同参考模型和评价域。regions 中的掩膜可重叠，须为 eval_mask 的子集。"""

    vp_true: np.ndarray
    vp_initial: np.ndarray
    x_m: np.ndarray
    z_m: np.ndarray
    eval_mask: np.ndarray
    regions: Mapping[str, np.ndarray] = field(default_factory=dict)
    velocity_unit: str = "m/s"
    coordinate_unit: str = "m"

    def __post_init__(self):
        if (self.velocity_unit, self.coordinate_unit) != ("m/s", "m"):
            raise ValueError("convert velocity to m/s and coordinates to m before evaluation")
        self.x_m = _axis("x_m", self.x_m)
        self.z_m = _axis("z_m", self.z_m)
        shape = (self.z_m.size, self.x_m.size)
        self.vp_true = _velocity("vp_true", self.vp_true, shape)
        self.vp_initial = _velocity("vp_initial", self.vp_initial, shape)
        self.eval_mask = _mask("eval_mask", self.eval_mask, shape)
        self.regions = dict(self.regions)
        for name, mask in self.regions.items():
            if not name or name == "effective":
                raise ValueError("region 'effective' is reserved for eval_mask")
            region = _mask(name, mask, shape)
            if np.any(region & ~self.eval_mask):
                raise ValueError(f"{name} includes nodes outside eval_mask")
            self.regions[name] = region

    def closed_region(self, *, x_m=None, z_m=None):
        """用闭区间 [min,max]（m）与共同评价域求交，返回非空 [z,x] 掩膜。"""
        mask = self.eval_mask.copy()
        for bounds, axis in ((x_m, self.x_m[None, :]), (z_m, self.z_m[:, None])):
            if bounds is not None:
                lo, hi = _array("bounds", bounds, 1, (2,))
                mask &= (axis >= lo) & (axis <= hi)
        return _mask("closed_region", mask, self.eval_mask.shape)


@dataclass(frozen=True)
class HistoryPoint:
    """实际接受的更新步。两种相对 L2 均为无量纲比值，缺失值不补零。"""

    step: int
    stage: str
    broadband_holdout_rel_l2: Optional[float] = None
    stage_band_rel_l2: Optional[float] = None
    elapsed_s: Optional[float] = None
    effective_rmse_m_s: Optional[float] = None
    deep_rmse_m_s: Optional[float] = None

    def __post_init__(self):
        if not isinstance(self.step, (int, np.integer)) or self.step < 0 or not self.stage:
            raise ValueError("history requires a nonnegative step and a stage")
        for value in (self.broadband_holdout_rel_l2, self.stage_band_rel_l2, self.elapsed_s,
                      self.effective_rmse_m_s, self.deep_rmse_m_s):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("history values must be finite and nonnegative")


@dataclass
class WaveformData:
    """同频带成对波形 [炮,时间,道]。两端独立声明炮号、时间轴及有序处理记录。"""

    observed: np.ndarray
    predicted: np.ndarray
    time_s: np.ndarray
    predicted_time_s: np.ndarray
    source_x_m: np.ndarray
    receiver_x_m: np.ndarray
    shot_ids: Sequence
    predicted_shot_ids: Sequence
    preprocessing_state: Sequence[str]
    predicted_preprocessing_state: Sequence[str]
    source_z_m: Optional[np.ndarray] = None
    receiver_z_m: Optional[np.ndarray] = None
    shot_set: str = "unspecified"
    band_hz: Optional[Sequence[float]] = None

    def __post_init__(self):
        self.observed = _array("observed", self.observed, 3)
        ns, nt, nr = self.observed.shape
        if self.band_hz is not None:
            lo, hi = _array("band_hz", self.band_hz, 1, (2,))
            if not 0 <= lo < hi:
                raise ValueError("invalid waveform frequency band")
        self.predicted = _array("predicted", self.predicted, 3, self.observed.shape)
        self.time_s = _axis("time_s", self.time_s)
        self.predicted_time_s = _axis("predicted_time_s", self.predicted_time_s)
        if len(self.time_s) != nt or not np.array_equal(self.time_s, self.predicted_time_s):
            raise ValueError("observed and predicted time axes must match")
        ids = tuple(self.shot_ids)
        if len(ids) != ns or len(set(ids)) != ns or ids != tuple(self.predicted_shot_ids):
            raise ValueError("shot_ids must be unique and match in order")
        for state in (self.preprocessing_state, self.predicted_preprocessing_state):
            if isinstance(state, str) or not all(isinstance(s, str) and s.strip() for s in state):
                raise ValueError("preprocessing_state requires an ordered sequence of operations")
            if len(set(state)) != len(state):
                raise ValueError("duplicate preprocessing operation")
        if tuple(self.preprocessing_state) != tuple(self.predicted_preprocessing_state):
            raise ValueError("preprocessing_state mismatch")
        self.source_x_m = _array("source_x_m", self.source_x_m, 1, (ns,))
        if self.source_z_m is not None:
            self.source_z_m = _array("source_z_m", self.source_z_m, 1, (ns,))
        for name in ("receiver_x_m", "receiver_z_m"):
            values = getattr(self, name)
            if values is None and name == "receiver_z_m":
                continue
            shape = (nr,) if np.ndim(values) == 1 else (ns, nr)
            setattr(self, name, _array(name, values, len(shape), shape))


@dataclass
class GradientSnapshot:
    """同一接受步的更新前物理梯度 dJ/dVp、相邻速度模型（m/s），数组均为 [z,x]。"""

    step: int
    gradient_vp: np.ndarray
    vp_before: np.ndarray
    vp_after: np.ndarray
    gradient_unit: str

    def __post_init__(self):
        if not isinstance(self.step, (int, np.integer)) or self.step < 1 or not self.gradient_unit:
            raise ValueError("gradient requires an accepted update number and physical unit")
        self.gradient_vp = _array("gradient_vp", self.gradient_vp, 2)
        self.vp_before = _velocity("vp_before", self.vp_before, self.gradient_vp.shape)
        self.vp_after = _velocity("vp_after", self.vp_after, self.gradient_vp.shape)


@dataclass
class InversionResult:
    """单个方法的速度场，未单独传入坐标时声明数组已在共同参考网格上。"""

    method_id: str
    label: str
    vp_final: np.ndarray
    vp_start: Optional[np.ndarray] = None
    x_m: Optional[np.ndarray] = None
    z_m: Optional[np.ndarray] = None
    history: Sequence[HistoryPoint] = ()
    waveforms: Optional[WaveformData] = None
    metadata: Mapping = field(default_factory=dict)
    velocity_unit: str = "m/s"
    coordinate_unit: str = "m"
    gradient_snapshot: Optional[GradientSnapshot] = None

    def __post_init__(self):
        if not self.method_id or self.method_id in ("true", "initial") or not self.label:
            raise ValueError("invalid or reserved method_id or empty label")
        if any(a.step > b.step for a, b in zip(self.history, self.history[1:])):
            raise ValueError("accepted updates must be in chronological order")
        if (self.velocity_unit, self.coordinate_unit) != ("m/s", "m"):
            raise ValueError("expected m/s and m")
        self.vp_final = _velocity("vp_final", self.vp_final)
        if self.gradient_snapshot is not None and self.gradient_snapshot.gradient_vp.shape != self.vp_final.shape:
            raise ValueError("gradient snapshot grid mismatch")
        if self.vp_start is not None:
            self.vp_start = _velocity("vp_start", self.vp_start, self.vp_final.shape)
        if (self.x_m is None) != (self.z_m is None):
            raise ValueError("provide both x_m and z_m")
        if self.x_m is not None:
            self.x_m = _axis("x_m", self.x_m)
            self.z_m = _axis("z_m", self.z_m)
            if self.vp_final.shape != (len(self.z_m), len(self.x_m)):
                raise ValueError("vp_final and grid shape differ")


def validate_results(reference, results):
    """校验多方法网格和标识，按输入顺序返回实验元组，不执行插值。"""
    results = tuple(results)
    if not results or len({r.method_id for r in results}) != len(results):
        raise ValueError("provide at least one result and unique method IDs")
    for r in results:
        if r.vp_final.shape != reference.vp_true.shape or (r.x_m is not None and not (
                np.array_equal(r.x_m, reference.x_m) and np.array_equal(r.z_m, reference.z_m))):
            raise ValueError(f"{r.method_id}: grid differs from reference")
    return results


def validate_waveforms(results):
    """比较各方法的观测、采集几何及处理口径，返回共享观测所在的数据对象。"""
    data = results[0].waveforms
    if data is None:
        raise ValueError("missing waveform data")
    for r in results[1:]:
        other = r.waveforms
        if other is None:
            raise ValueError(f"{r.method_id}: missing waveform data")
        for name in ("observed", "time_s", "shot_ids", "shot_set", "band_hz",
                     "source_x_m", "source_z_m", "receiver_x_m", "receiver_z_m",
                     "preprocessing_state"):
            if not np.array_equal(getattr(data, name), getattr(other, name)):
                raise ValueError(f"{r.method_id}: different {name}")
    return data
