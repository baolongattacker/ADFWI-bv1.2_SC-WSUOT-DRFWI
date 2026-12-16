"""一阶 Morlet 散射与逐道 KL 去偏非平衡 Sinkhorn 失配。"""

import math
import numbers
import warnings

import torch
import torch.nn.functional as F

from .base import Misfit


def _is_bool_like(value):
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _validate_positive_float(name, value):
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} 必须为有限正数，当前为 {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} 必须为有限正数，当前为 {value!r}")
    return out


def _validate_nonneg_float(name, value):
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} 必须为有限非负数，当前为 {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} 必须为有限非负数，当前为 {value!r}")
    return out


def _validate_int(name, value, *, minimum=1):
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数，当前为 {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数，当前为 {value!r}")
    return out


def _validate_frequencies(frequencies, dt):
    if frequencies is None or isinstance(frequencies, (str, bytes)):
        raise ValueError("frequencies 必须为非空频率序列")
    try:
        items = tuple(frequencies)
    except TypeError as exc:
        raise ValueError("frequencies 必须为非空频率序列") from exc
    if not items:
        raise ValueError("frequencies 不能为空")
    parsed = []
    for freq in items:
        f_val = _validate_positive_float("frequencies 元素", freq)
        if 2.0 * dt * f_val >= 1.0:
            raise ValueError(
                f"Morlet 中心频率 {f_val} Hz 必须严格小于 Nyquist 频率 {0.5 / dt:g} Hz"
            )
        parsed.append(f_val)
    return tuple(parsed)


def _detect_autocast_device_arg():
    try:
        torch.is_autocast_enabled("cpu")
        return True
    except TypeError:
        return False


_AUTOCAST_TAKES_DEVICE_TYPE = _detect_autocast_device_arg()
_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


class Misfit_WS_dUOT(torch.nn.Module, Misfit):
    """比较形状为 [炮, 时间, 道] 的压力记录，返回可反传的标量。

    dt 以秒计，中心频率以 Hz 计，epsilon 和 rho 以 s² 计。
    rho 约束每道散射质量的生成与消失，epsilon 平滑传输计划。
    """

    _supports_shot_index = True

    @staticmethod
    def calibrate_time_params(dt, nt, frequencies, *,
                              f_ref=12.0, dt_ref=0.0015, J_ref=6,
                              epsilon_ref=0.0036, rho_ref=0.09, target_bins=80,
                              bin_dt_s=None, bin_dt_ref=None, max_bins=None):
        """按新采样 (dt, nt) 与频带中心频率做物理量纲重标定，返回 (frequencies, J, epsilon, rho, time_bin)。

        epsilon 与 rho 量纲为 s²，按 (f_ref / f_mid)² 缩放；
        高斯散射包络宽度 fwhm = 2^J * dt 按 (f_ref / f_mid) 缩放以保持相对周期宽度不变；
        时间分箱支持三种模式：
          1) bin_dt_s（固定物理箱宽，秒）：time_bin = max(1, round(bin_dt_s / dt))，与记录时长 nt 解耦；
          2) bin_dt_ref（参考物理箱宽，秒）：按 (f_ref / f_mid) 缩放至目标频带后再除以 dt，与 nt 解耦；
          3) 默认兼容模式（target_bins）：time_bin = max(1, round(nt / target_bins))。
        若同时指定 max_bins，则当 ceil(nt / time_bin) > max_bins 时增大 time_bin 并告警以限制显存。
        """
        dt = _validate_positive_float("dt", dt)
        nt = _validate_int("nt", nt, minimum=1)
        freqs = _validate_frequencies(frequencies, dt)
        f_ref = _validate_positive_float("f_ref", f_ref)
        dt_ref = _validate_positive_float("dt_ref", dt_ref)
        J_ref = _validate_int("J_ref", J_ref, minimum=0)
        epsilon_ref = _validate_positive_float("epsilon_ref", epsilon_ref)
        rho_ref = _validate_positive_float("rho_ref", rho_ref)
        if bin_dt_s is not None and bin_dt_ref is not None:
            raise ValueError("bin_dt_s 与 bin_dt_ref 不能同时指定")
        if bin_dt_s is not None:
            bin_dt_s = _validate_positive_float("bin_dt_s", bin_dt_s)
        if bin_dt_ref is not None:
            bin_dt_ref = _validate_positive_float("bin_dt_ref", bin_dt_ref)
        if target_bins is not None:
            target_bins = _validate_positive_float("target_bins", target_bins)
        elif bin_dt_s is None and bin_dt_ref is None:
            raise ValueError("必须指定 target_bins、bin_dt_s 或 bin_dt_ref 之一")
        if max_bins is not None:
            max_bins = _validate_int("max_bins", max_bins, minimum=1)

        f_mid = float(sum(freqs)) / len(freqs)
        period_ratio = f_ref / f_mid
        epsilon = epsilon_ref * (period_ratio ** 2)
        rho = rho_ref * (period_ratio ** 2)
        if not math.isfinite(epsilon) or epsilon <= 0.0 or not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"标定后的 epsilon ({epsilon!r}) 或 rho ({rho!r}) 发生下溢或非有限")

        fwhm_ref = (2 ** J_ref) * dt_ref
        fwhm_target = fwhm_ref * period_ratio
        J = max(1, int(round(math.log2(max(fwhm_target / dt, 2.0)))))

        if bin_dt_s is not None:
            time_bin = max(1, int(round(bin_dt_s / dt)))
        elif bin_dt_ref is not None:
            time_bin = max(1, int(round((bin_dt_ref * period_ratio) / dt)))
        else:
            time_bin = max(1, int(round(float(nt) / target_bins)))

        if max_bins is not None and math.ceil(nt / time_bin) > max_bins:
            adjusted_bin = max(1, math.ceil(nt / max_bins))
            warnings.warn(
                f"时间分箱数 {math.ceil(nt / time_bin)} 超过 max_bins={max_bins}，"
                f"已将 time_bin 从 {time_bin} 调整为 {adjusted_bin}（新箱宽 {adjusted_bin * dt:.6g} s）",
                RuntimeWarning,
                stacklevel=2,
            )
            time_bin = adjusted_bin

        return dict(
            frequencies=freqs,
            J=J,
            epsilon=epsilon,
            rho=rho,
            time_bin=time_bin,
        )

    @staticmethod
    def _is_autocast_active(device_type):
        if _AUTOCAST_TAKES_DEVICE_TYPE:
            return bool(torch.is_autocast_enabled(device_type))
        if device_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled())
        return bool(torch.is_autocast_enabled())

    def __init__(self, dt, frequencies=(6., 9., 12.), J=6, epsilon=0.0036,
                 rho=0.09, time_bin=10, chunk_size=128, max_iter=256,
                 tolerance=1e-5, amplitude_floor=1e-6, cache_observed=False,
                 trace_normalize=False, time_gain_power=0.0, time_gain_cap_s=None,
                 trace_mask=None, normalize_mass=False,
                 pre_trace_normalize=False, relative_floor=False,
                 cache_max_entries=32, mass_floor=None,
                 trace_weights=None, total_shots=None,
                 min_obs_peak=0.0, min_obs_peak_ratio=0.0,
                 relative_tolerance=False, symmetric_self=False):
        torch.nn.Module.__init__(self)
        Misfit.__init__(self)

        dt = _validate_positive_float("dt", dt)
        freqs = _validate_frequencies(frequencies, dt)
        epsilon = _validate_positive_float("epsilon", epsilon)
        rho = _validate_positive_float("rho", rho)
        tolerance = _validate_positive_float("tolerance", tolerance)
        amplitude_floor = _validate_positive_float("amplitude_floor", amplitude_floor)
        if mass_floor is not None:
            mass_floor = _validate_positive_float("mass_floor", mass_floor)
        J = _validate_int("J", J, minimum=0)
        time_bin = _validate_int("time_bin", time_bin, minimum=1)
        chunk_size = _validate_int("chunk_size", chunk_size, minimum=1)
        max_iter = _validate_int("max_iter", max_iter, minimum=1)
        cache_max_entries = _validate_int("cache_max_entries", cache_max_entries, minimum=1)
        time_gain_power = _validate_nonneg_float("time_gain_power", time_gain_power)
        if time_gain_cap_s is not None:
            time_gain_cap_s = _validate_positive_float("time_gain_cap_s", time_gain_cap_s)
        min_obs_peak = _validate_nonneg_float("min_obs_peak", min_obs_peak)
        min_obs_peak_ratio = _validate_nonneg_float("min_obs_peak_ratio", min_obs_peak_ratio)
        if min_obs_peak_ratio >= 1.0:
            raise ValueError(f"min_obs_peak_ratio 必须位于 [0, 1) 之间，当前为 {min_obs_peak_ratio!r}")

        if trace_mask is not None:
            raw_mask = torch.as_tensor(trace_mask)
            if raw_mask.dtype != torch.bool:
                if raw_mask.dtype not in _INTEGER_DTYPES:
                    raise TypeError("trace_mask 必须为布尔张量或 0/1 整数张量")
                if ((raw_mask != 0) & (raw_mask != 1)).any():
                    raise ValueError("整数 trace_mask 仅允许包含 0 和 1")
            trace_mask = raw_mask.to(dtype=torch.bool).detach().clone()
            if trace_mask.ndim != 2 or min(trace_mask.shape) < 1 or not trace_mask.any():
                raise ValueError("显式采集掩码须为非空二维 [炮, 道] 且至少有一条有效道")

        if trace_weights is not None:
            raw_weights = torch.as_tensor(trace_weights)
            if raw_weights.dtype == torch.bool or raw_weights.is_complex():
                raise TypeError("trace_weights 必须为实数张量")
            if not raw_weights.is_floating_point():
                raw_weights = raw_weights.to(dtype=torch.float32)
            trace_weights = raw_weights.detach().clone()
            if trace_weights.ndim != 2 or min(trace_weights.shape) < 1:
                raise ValueError("显式道权重 trace_weights 须为非空二维 [炮, 道] 张量")
            if not torch.isfinite(trace_weights).all() or (trace_weights < 0.0).any():
                raise ValueError("显式道权重 trace_weights 必须全部有限且非负")
            if trace_mask is not None and trace_weights.shape != trace_mask.shape:
                raise ValueError("trace_weights 与 trace_mask 形状必须一致")

        if total_shots is not None:
            total_shots = _validate_int("total_shots", total_shots, minimum=1)
            if trace_mask is not None and trace_mask.shape[0] != total_shots:
                raise ValueError("total_shots 与 trace_mask 炮数不一致")
            if trace_weights is not None and trace_weights.shape[0] != total_shots:
                raise ValueError("total_shots 与 trace_weights 炮数不一致")

        self.dt = dt
        self.frequencies = freqs
        self.J = J
        self.epsilon = epsilon
        self.rho = rho
        self.time_bin = time_bin
        self.chunk_size = chunk_size
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.relative_tolerance = bool(relative_tolerance)
        self.symmetric_self = bool(symmetric_self)
        self.amplitude_floor = amplitude_floor
        self.mass_floor = mass_floor
        self.cache_observed = bool(cache_observed)
        self.cache_max_entries = cache_max_entries
        self.trace_normalize = bool(trace_normalize)
        self.normalize_mass = bool(normalize_mass)
        self.pre_trace_normalize = bool(pre_trace_normalize)
        self.relative_floor = bool(relative_floor)
        self.time_gain_power = time_gain_power
        self.time_gain_cap_s = time_gain_cap_s
        self.min_obs_peak = min_obs_peak
        self.min_obs_peak_ratio = min_obs_peak_ratio
        self.total_shots = total_shots
        self.register_buffer("trace_mask", trace_mask, persistent=False)
        self.register_buffer("trace_weights", trace_weights, persistent=False)
        self._observation_cache = []
        self.observation_cache_hits = 0
        self.observation_cache_misses = 0
        self.last_residual = None
        self.last_relative_residual = None
        self.last_iterations = None

    def clear_observation_cache(self, *, reset_stats=False):
        """释放多槽观测缓存占用的显存/内存，可选重置命中统计。"""
        self._observation_cache.clear()
        if reset_stats:
            self.observation_cache_hits = 0
            self.observation_cache_misses = 0

    clear_cache = clear_observation_cache

    def _known_total_shots(self):
        if self.trace_mask is not None:
            return int(self.trace_mask.shape[0])
        if self.trace_weights is not None:
            return int(self.trace_weights.shape[0])
        return self.total_shots

    @staticmethod
    def _resolve_shot_index(shot_index, nshot, *, total_shots=None):
        """校验并将全局炮索引规整为一维 torch.long 张量。"""
        if _is_bool_like(shot_index):
            raise TypeError("shot_index 必须为整数索引或整数序列，不接受布尔值")
        if isinstance(shot_index, (list, tuple)) and any(_is_bool_like(item) for item in shot_index):
            raise TypeError("shot_index 必须为整数索引或整数序列，不接受布尔元素")
        idx = torch.as_tensor(shot_index)
        if idx.dtype not in _INTEGER_DTYPES:
            raise TypeError(f"shot_index 必须为整数索引或整数张量，当前 dtype={idx.dtype}")
        if idx.ndim > 1:
            raise ValueError(f"shot_index 必须为整数标量或一维整数序列，当前维度为 {idx.ndim}")
        idx = idx.to(dtype=torch.long).reshape(-1)
        if idx.numel() != nshot:
            raise ValueError(f"shot_index 长度 ({idx.numel()}) 必须等于输入炮数 ({nshot})")
        if (idx < 0).any():
            raise IndexError("shot_index 不能包含负索引")
        if total_shots is not None and (idx >= total_shots).any():
            raise IndexError(f"shot_index 超出全局炮数范围 [0, {total_shots})")
        return idx

    def _bin_times(self, nt, device, dtype):
        starts = torch.arange(0, nt, self.time_bin, device=device, dtype=dtype)
        lengths = (nt - starts).clamp_max(self.time_bin)
        return (starts + 0.5 * (lengths - 1)) * self.dt

    def _relative_floor_tensor(self, obs):
        """按观测道峰值计算逐道相对散射下限，形状为 [炮×道, 1, 1]。"""
        nshot, nt, nreceiver = obs.shape
        traces = obs.transpose(1, 2).reshape(nshot * nreceiver, nt)
        if self.time_gain_power != 0.:
            time_s = torch.arange(1, nt + 1, device=traces.device, dtype=traces.dtype) * self.dt
            if self.time_gain_cap_s is not None:
                time_s = time_s.clamp_max(self.time_gain_cap_s)
            traces = traces * (time_s / 1.).pow(self.time_gain_power)
        peaks = traces.abs().amax(dim=1)
        rel = (peaks * self.amplitude_floor).clamp_min(1e-15)
        floor = torch.where(peaks > 0, rel, peaks.new_full((), self.amplitude_floor))
        return floor[:, None, None]

    def scattering_weights(self, waveform, *, amplitude_floor=None):
        """把压力 [炮, 时间, 道] 变成 [炮×道, 通道, 箱] 的散射质量。

        时间分箱保留散射包络的积分。返回无量纲质量和以秒计的箱中心。
        """
        nshot, nt, nreceiver = waveform.shape
        traces = waveform.transpose(1, 2).reshape(nshot * nreceiver, nt)
        if self.time_gain_power != 0.:
            # t 从记录起点计，参考时间为 1 s。相同增益作用于观测与合成压力。
            time_s = torch.arange(1, nt + 1, device=traces.device, dtype=traces.dtype) * self.dt
            if self.time_gain_cap_s is not None:
                # 超出有效反射窗后保持增益，避免继续抬高晚时尾波。
                time_s = time_s.clamp_max(self.time_gain_cap_s)
            gain = (time_s / 1.).pow(self.time_gain_power)
            traces = traces * gain
        frequencies = traces.new_tensor(self.frequencies)[:, None]
        bandwidth = frequencies / 4
        sigma_max = 1 / (2 * math.pi * min(self.frequencies) / 4)
        pad = math.ceil(5 * sigma_max / self.dt)
        nfft = 1 << (nt + 2 * pad - 1).bit_length()
        freq_hz = torch.fft.rfftfreq(nfft, self.dt, device=traces.device, dtype=traces.dtype)
        spectrum = torch.fft.rfft(F.pad(traces, (pad, pad)), n=nfft)

        # 校正 Morlet 的零频响应，仅保留严格正频率，避免把解析系数折回实数。
        morlet = torch.exp(-0.5 * ((freq_hz - frequencies) / bandwidth).square())
        dc_correction = torch.exp(-0.5 * (frequencies / bandwidth).square())
        morlet = morlet - dc_correction * torch.exp(-0.5 * (freq_hz / bandwidth).square())
        morlet[:, 0] = 0
        morlet[:, -1] = 0
        analytic_spectrum = 2 * spectrum[:, None, :] * morlet
        analytic_spectrum = F.pad(analytic_spectrum, (0, nfft - analytic_spectrum.shape[-1]))
        coefficients = torch.fft.ifft(analytic_spectrum)[..., pad:pad + nt]

        # 平滑模长保留局部包络，并用 J 控制其时间平均尺度。
        floor = self.amplitude_floor if amplitude_floor is None else amplitude_floor
        modulus = (coefficients.real.square() + coefficients.imag.square() + floor ** 2).sqrt() - floor
        fwhm = (2 ** self.J) * self.dt
        gaussian_sigma = fwhm / math.sqrt(8 * math.log(2))
        radius = math.ceil(4 * gaussian_sigma / self.dt)
        offsets = torch.arange(-radius, radius + 1, device=traces.device, dtype=traces.dtype) * self.dt
        gaussian = torch.exp(-0.5 * (offsets / gaussian_sigma).square())
        gaussian = (gaussian / gaussian.sum()).reshape(1, 1, -1)
        nband = len(self.frequencies)
        scattering = F.conv1d(modulus.reshape(-1, 1, nt), gaussian, padding=radius).reshape(-1, nband, nt)
        pos_floor = floor if self.mass_floor is None else self.mass_floor
        if isinstance(pos_floor, torch.Tensor):
            scattering = torch.maximum(scattering, pos_floor)
        else:
            scattering = scattering.clamp_min(pos_floor)

        # 用秒作为积分的参考单位，质量值保持无量纲。尾箱按实际样点积分。
        right_pad = (-nt) % self.time_bin
        binned = F.pad(scattering, (0, right_pad))
        weights = binned.reshape(nshot * nreceiver, nband, -1, self.time_bin).sum(-1) * self.dt
        if self.normalize_mass:
            # 单道各频带散射分布自归一到总质量 1，剥离幅值亏空惩罚，聚焦走时与包络输运。
            mass = weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            weights = (weights / mass).clamp_min(1e-7)
        times = self._bin_times(nt, traces.device, traces.dtype)
        return weights, times

    def _trace_weights(self, observed_scattering, obs):
        """按无量纲散射质量倒数分配权重，原始观测 [炮, 时间, 道] 决定有效道。

        有效道权重和为 1。全静音时权重和为 0，失配及梯度也为 0。
        """
        # 观测活性取自加散射地板前的压力。地板只用于稳定 Sinkhorn 对数。
        active = obs.abs().amax(dim=1).reshape(-1) > 0
        observed_mass = observed_scattering.sum(dim=(1, 2))
        weight_floor = self.amplitude_floor if self.mass_floor is None else self.mass_floor
        inverse_mass = torch.where(active, (observed_mass + weight_floor).reciprocal(), 0.)
        total_mass = inverse_mass.sum()
        return inverse_mass / torch.where(total_mass > 0., total_mass, 1.)

    def _transport_cost_core(self, a, b, cost, label, *, include_mass_product=True):
        """求解每行一对正离散质量的 KL-UOT 对偶目标值（单位 s²）。

        当 include_mass_product=True 时返回完整对偶目标 T(a, b) = H(a, b) + epsilon * m_a * m_b；
        当 include_mass_product=False 时返回约化对偶目标 H(a, b)，用于在去偏散度中代数消除
        恒等抵消的质量二次项 epsilon * (m_a*m_b - 0.5*m_a² - 0.5*m_b² + 0.5*(m_a - m_b)²) == 0。
        """
        epsilon = self.epsilon
        rho = self.rho
        contraction = rho / (rho + epsilon)
        scaled_cost = cost / epsilon
        with torch.no_grad():
            log_a = a.log()
            log_b = b.log()
            f = torch.zeros_like(a)
            g = torch.zeros_like(b)
            for iteration in range(1, self.max_iter + 1):
                log_g = log_b + g / epsilon
                updated_f = -contraction * epsilon * torch.logsumexp(log_g[:, None, :] - scaled_cost, dim=2)
                log_f = log_a + updated_f / epsilon
                updated_g = -contraction * epsilon * torch.logsumexp(log_f[:, :, None] - scaled_cost, dim=1)
                if iteration % 8 == 0 or iteration == self.max_iter:
                    change_f = (updated_f - f).abs().amax(dim=1)
                    change_g = (updated_g - g).abs().amax(dim=1)
                    changes = torch.maximum(change_f, change_g)
                    residual = float(changes.max())
                    if not math.isfinite(residual):
                        raise RuntimeError(
                            f"Sinkhorn 出现非有限势变化，{label}，迭代 {iteration}，势变化 {residual}"
                        )
                    relative_residual = residual / epsilon
                    metric = relative_residual if self.relative_tolerance else residual
                    if metric <= self.tolerance:
                        f, g = updated_f, updated_g
                        break
                f, g = updated_f, updated_g
            else:
                row = int(changes.argmax())
                mode = "relative" if self.relative_tolerance else "absolute"
                raise RuntimeError(
                    f"Sinkhorn 未收敛，{label}，块内行索引 {row}，"
                    f"迭代 {self.max_iter}，绝对势变化 {residual:.3g} s²，"
                    f"相对势变化 {relative_residual:.3g}（tol={self.tolerance:.3g}，{mode}）"
                )
            self._record_sinkhorn_statistics(residual, relative_residual, iteration)

        # 包络定理允许固定已收敛的势，质量本身保留在自动微分图中。
        marginal_a = -rho * (a * torch.expm1(-f / rho)).sum(dim=1)
        marginal_b = -rho * (b * torch.expm1(-g / rho)).sum(dim=1)
        log_rows = a.log() + f / epsilon
        log_cols = b.log() + g / epsilon
        log_plan = log_rows[:, :, None] + log_cols[:, None, :] - scaled_cost
        plan_mass = torch.logsumexp(log_plan.flatten(1), dim=1).exp()
        core = marginal_a + marginal_b - epsilon * plan_mass
        if include_mass_product:
            return core + epsilon * (a.sum(dim=1) * b.sum(dim=1))
        return core

    def _record_sinkhorn_statistics(self, residual, relative_residual, iteration):
        """汇总各块的最大绝对残差 (s²)、无量纲相对残差与迭代步数。"""
        self.last_residual = max(self.last_residual or 0.0, residual)
        self.last_relative_residual = max(self.last_relative_residual or 0.0, relative_residual)
        self.last_iterations = max(self.last_iterations or 0, iteration)

    def _transport_cost_symmetric_core(self, a, cost, label, *, include_mass_product=True):
        """对正质量 [行, 箱] 求共享势自项 (s²)，非对称代价退回通用 KL-UOT。"""
        if not torch.allclose(cost, cost.T, rtol=0.0, atol=1e-7):
            return self._transport_cost_core(a, a, cost, label, include_mass_product=include_mass_product)

        epsilon, rho = self.epsilon, self.rho
        contraction = rho / (rho + epsilon)
        scaled_cost = cost / epsilon
        with torch.no_grad():
            log_a = a.log()
            p = torch.zeros_like(a)
            for iteration in range(1, self.max_iter + 1):
                log_p = log_a + p / epsilon
                mapped = -contraction * epsilon * torch.logsumexp(log_p[:, None, :] - scaled_cost, dim=2)
                p_next = 0.5 * (p + mapped)
                if iteration % 4 == 0 or iteration == self.max_iter:
                    # 判停使用完整不动点残差，避免半步更新将残差减半。
                    changes = (mapped - p).abs().amax(dim=1)
                    residual = float(changes.max())
                    if not math.isfinite(residual):
                        raise RuntimeError(
                            f"Sinkhorn 出现非有限势变化，{label}，迭代 {iteration}，势变化 {residual}"
                        )
                    relative_residual = residual / epsilon
                    metric = relative_residual if self.relative_tolerance else residual
                    if metric <= self.tolerance:
                        p = p_next
                        break
                p = p_next
            else:
                row = int(changes.argmax())
                mode = "relative" if self.relative_tolerance else "absolute"
                raise RuntimeError(
                    f"Sinkhorn 未收敛，{label}，块内行索引 {row}，"
                    f"迭代 {self.max_iter}，绝对势变化 {residual:.3g} s²，"
                    f"相对势变化 {relative_residual:.3g}（tol={self.tolerance:.3g}，{mode}）"
                )
            self._record_sinkhorn_statistics(residual, relative_residual, iteration)

        # 按包络定理固定同一个势 p，对两个边际的原始质量保留梯度。
        marginal_a = -rho * (a * torch.expm1(-p / rho)).sum(dim=1)
        log_rows = a.log() + p / epsilon
        log_plan = log_rows[:, :, None] + log_rows[:, None, :] - scaled_cost
        plan_mass = torch.logsumexp(log_plan.flatten(1), dim=1).exp()
        core = 2.0 * marginal_a - epsilon * plan_mass
        if include_mass_product:
            return core + epsilon * a.sum(dim=1).square()
        return core

    def _self_cost(self, mass, cost, label):
        """按配置计算质量 [行, 箱] 的约化自项 (s²)。"""
        if self.symmetric_self:
            return self._transport_cost_symmetric_core(mass, cost, label, include_mass_product=False)
        return self._transport_cost_core(mass, mass, cost, label, include_mass_product=False)

    def _transport_cost(self, a, b, cost, label):
        """求解每行一对正离散质量的完整 KL-UOT 对偶目标值 T(a, b)（单位 s²）。"""
        return self._transport_cost_core(a, b, cost, label, include_mass_product=True)

    def _prepare_observed(self, obs):
        """按配置计算观测端的缩放因子、相对地板、散射质量与有效道掩码。"""
        active = obs.abs().amax(dim=1) > 0
        if self.pre_trace_normalize:
            obs_peak = obs.abs().amax(dim=1, keepdim=True)
            safe_peak = torch.where(obs_peak > 0, obs_peak, torch.ones_like(obs_peak))
            obs_in = obs / safe_peak
            # 观测已按峰值归一至 O(1)，amplitude_floor 自动等价于相对道峰值比例下限。
            floor_tensor = None
        else:
            safe_peak = None
            obs_in = obs
            floor_tensor = self._relative_floor_tensor(obs) if self.relative_floor else None
        b, _ = self.scattering_weights(obs_in, amplitude_floor=floor_tensor)
        obs_mass = None
        if self.pre_trace_normalize and not self.normalize_mass:
            obs_mass = b.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            b = (b / obs_mass).clamp_min(1e-12)
        trace_weights = self._trace_weights(b, obs) if self.trace_normalize else None
        return dict(
            active=active,
            safe_peak=safe_peak,
            floor_tensor=floor_tensor,
            obs_mass=obs_mass,
            weights=b.flatten(0, 1),
            trace_weights=trace_weights,
        )

    def _observed_terms(self, obs, times):
        """多槽缓存固定压力记录的散射质量、秒平方代价及约化观测自项 H(b, b)。"""
        config = (
            self.dt, tuple(self.frequencies), self.J, self.epsilon, self.rho, self.time_bin,
            self.amplitude_floor, self.mass_floor, self.chunk_size, self.max_iter,
            self.tolerance, self.relative_tolerance, self.symmetric_self,
            self.trace_normalize, self.normalize_mass, self.pre_trace_normalize,
            self.relative_floor, self.time_gain_power, self.time_gain_cap_s,
            self.min_obs_peak, self.min_obs_peak_ratio,
        )
        key = (obs.shape, obs.stride(), obs.dtype, obs.device, config)
        # 框架每轮切片会创建新张量，核对数值并持有独立快照，避免地址复用或原地修改误命中。
        for idx, entry in enumerate(self._observation_cache):
            if entry["key"] == key and torch.equal(obs, entry["waveform"]):
                if idx != 0:
                    self._observation_cache.insert(0, self._observation_cache.pop(idx))
                self.observation_cache_hits += 1
                return entry

        with torch.no_grad():
            waveform = obs.detach().clone()
            # 沿原观测的内存布局执行与无缓存路径相同的变换。
            prep = self._prepare_observed(obs)
            b = prep["weights"]
            cost = 0.5 * (times[:, None] - times[None, :]).square()
            self.last_residual, self.last_iterations, self.last_relative_residual = 0., 0, 0.
            self_terms = []
            for start in range(0, b.shape[0], self.chunk_size):
                end = min(start + self.chunk_size, b.shape[0])
                self_terms.append(
                    self._self_cost(b[start:end], cost, f"观测自项，行 {start}–{end - 1}")
                )
            cached = dict(
                key=key,
                waveform=waveform,
                cost=cost,
                self_terms=torch.cat(self_terms),
                statistics=(self.last_residual, self.last_iterations, self.last_relative_residual),
                **prep,
            )
        self._observation_cache.insert(0, cached)
        if len(self._observation_cache) > self.cache_max_entries:
            self._observation_cache.pop()
        self.observation_cache_misses += 1
        return cached

    def divergence(self, a, b, cost, *, observed_self=None, observed_statistics=(0., 0, 0.),
                   reduced_observed_self=True):
        """计算 [道×通道, 箱] 上的去偏 KL-UOT 散度 S(a, b) = H(a, b) - 0.5*(H(a, a) + H(b, b))。

        若传入 observed_self：
          - reduced_observed_self=True（默认）：表示由 _observed_terms 生成的约化观测自项 H(b, b)；
          - reduced_observed_self=False：表示完整对偶目标 T(b, b)（由 _transport_cost 生成），
            将自动扣除 epsilon * m_b² 以还原 H(b, b)。
        """
        if len(observed_statistics) == 3:
            self.last_residual, self.last_iterations, self.last_relative_residual = observed_statistics
        elif len(observed_statistics) == 2:
            self.last_residual, self.last_iterations = observed_statistics
            self.last_relative_residual = self.last_residual / self.epsilon
        else:
            raise ValueError("observed_statistics 必须为长度为 2 或 3 的元组")

        if a.shape[0] == 0:
            return (a[:, :0] + b[:, :0]).sum(dim=1)

        divergences = []
        for start in range(0, a.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, a.shape[0])
            a_chunk = a[start:end]
            b_chunk = b[start:end]
            cross = self._transport_cost_core(
                a_chunk, b_chunk, cost, f"交叉项，行 {start}–{end - 1}",
                include_mass_product=False,
            )
            self_a = self._self_cost(a_chunk, cost, f"合成自项，行 {start}–{end - 1}")
            if observed_self is None:
                self_b = self._self_cost(b_chunk, cost, f"观测自项，行 {start}–{end - 1}")
            else:
                self_b = observed_self[start:end]
                if not reduced_observed_self:
                    self_b = self_b - self.epsilon * b_chunk.sum(dim=1).square()
            divergences.append(cross - 0.5 * (self_a + self_b))
        return torch.cat(divergences)

    def trace_losses(self, syn, obs, shot_index=None):
        """输入 [炮, 时间, 道] 压力，返回 [炮, 道] 的 s² 标度通道平均散度。

        道均衡开启时返回各道对加权平均失配的贡献；若配置了静态 trace_weights，
        在逐道散度计算完成后按全局炮索引切片相乘。
        """
        return self._trace_losses(syn, obs, shot_index, scattering_l2=False)

    def trace_l2_losses(self, syn, obs, shot_index=None):
        """输入 [炮, 时间, 道] 压力，输出 [炮, 道] 的无量纲分箱散射质量平方差。"""
        return self._trace_losses(syn, obs, shot_index, scattering_l2=True)

    def _trace_losses(self, syn, obs, shot_index, *, scattering_l2):
        """共享采集掩码与散射归一化，按失配类型返回 [炮, 道] 的通道均值。"""
        if syn.shape != obs.shape or syn.ndim != 3 or min(syn.shape) < 1:
            raise ValueError("syn 与 obs 必须为相同的非空 [炮, 时间, 道] 张量")
        if syn.dtype != obs.dtype or syn.device != obs.device or syn.dtype not in (torch.float32, torch.float64):
            raise ValueError("syn 与 obs 必须使用相同设备和 float32 或 float64 精度")
        if not (torch.isfinite(syn).all() and torch.isfinite(obs).all()):
            raise ValueError("syn 与 obs 必须全部为有限数值")

        nshot, nt, nreceiver = syn.shape
        total_shots = self._known_total_shots()
        idx = None
        if shot_index is not None:
            idx = self._resolve_shot_index(shot_index, nshot, total_shots=total_shots)
            if self.trace_normalize:
                is_full_shot = (
                    total_shots is not None
                    and idx.numel() == total_shots
                    and int(idx.unique().numel()) == total_shots
                )
                if not is_full_shot:
                    raise ValueError(
                        "trace_normalize=True 在炮微批或未知总炮数的 shot_index 模式下不等价于全炮归一化，"
                        "请改用 pre_trace_normalize=True 且 trace_normalize=False，"
                        "或传入预计算的固定全局 trace_weights / 覆盖全炮的 trace_mask（或 total_shots）"
                    )
        elif self.total_shots is not None and nshot != self.total_shots:
            raise ValueError(
                f"输入炮数 ({nshot}) 与 total_shots ({self.total_shots}) 不符；微批模式请传入 shot_index"
            )

        mask = self.trace_mask
        if mask is not None:
            if idx is not None:
                mask = mask.index_select(0, idx.to(mask.device))
            if mask.shape != (nshot, nreceiver):
                raise ValueError("显式采集掩码与本批次炮、道数不符")
            if mask.device != syn.device:
                mask = mask.to(syn.device)

        static_weights = self.trace_weights
        if static_weights is not None:
            if idx is not None:
                static_weights = static_weights.index_select(0, idx.to(static_weights.device))
            if static_weights.shape != (nshot, nreceiver):
                raise ValueError("显式道权重 trace_weights 与本批次炮、道数不符")
            if static_weights.device != syn.device or static_weights.dtype != syn.dtype:
                static_weights = static_weights.to(device=syn.device, dtype=syn.dtype)

        # 在归一化模式下（或显式启用弱道门槛时），于散射与 Sinkhorn 之前统一剔除静音/弱观测道；
        # 未归一化且未设弱道门槛时，保留真实零振幅观测道的物理约束语义。
        needs_nonzero_obs = self.pre_trace_normalize or self.normalize_mass or self.trace_normalize
        has_weak_guard = (self.min_obs_peak > 0.0) or (self.min_obs_peak_ratio > 0.0)
        effective_mask = mask
        if needs_nonzero_obs or has_weak_guard:
            with torch.no_grad():
                obs_peak = obs.abs().amax(dim=1)
                if has_weak_guard:
                    ref_peak = obs_peak.masked_fill(~mask, 0.0) if mask is not None else obs_peak
                    shot_peak = ref_peak.amax(dim=1, keepdim=True)
                    peak_floor = torch.maximum(
                        obs_peak.new_full((), self.min_obs_peak),
                        shot_peak * self.min_obs_peak_ratio,
                    )
                    valid_obs = obs_peak > peak_floor
                else:
                    valid_obs = obs_peak > 0.0
            effective_mask = valid_obs if effective_mask is None else (effective_mask & valid_obs)

        needs_pack = False
        if effective_mask is not None:
            if not effective_mask.any():
                self.last_residual = 0.0
                self.last_relative_residual = 0.0
                self.last_iterations = 0
                # 空时间轴求和：零开销且保持与 syn/obs 的自动微分图连通，避免微批反传崩溃。
                return (syn[:, :0, :] + obs[:, :0, :]).sum(dim=1)
            needs_pack = not bool(effective_mask.all())

        if needs_pack:
            # 已切除或无效的道不进入 FFT、散射与 Sinkhorn，避免无意义算力消耗与奇异放大。
            syn_work = syn.transpose(1, 2)[effective_mask].T.unsqueeze(0)
            obs_work = obs.transpose(1, 2)[effective_mask].T.unsqueeze(0)
        else:
            syn_work = syn
            obs_work = obs

        use_cache = (
            not scattering_l2
            and self.cache_observed
            and not obs_work.requires_grad
            and not self._is_autocast_active(syn.device.type)
        )
        if scattering_l2:
            obs_state = self._prepare_observed(obs_work)
        else:
            times = self._bin_times(nt, syn.device, syn.dtype)
            if use_cache:
                obs_state = self._observed_terms(obs_work, times)
                cost = obs_state["cost"]
                observed_self = obs_state["self_terms"]
                observed_stats = obs_state["statistics"]
            else:
                obs_state = self._prepare_observed(obs_work)
                cost = 0.5 * (times[:, None] - times[None, :]).square()
                observed_self = None
                observed_stats = (0., 0, 0.)

        syn_in = syn_work / obs_state["safe_peak"] if obs_state["safe_peak"] is not None else syn_work
        a, _ = self.scattering_weights(syn_in, amplitude_floor=obs_state["floor_tensor"])
        if obs_state["obs_mass"] is not None:
            a = (a / obs_state["obs_mass"]).clamp_min(1e-12)
        if scattering_l2:
            # S1a M2 在分箱积分质量上求平方差，再对各 Morlet 通道取均值。
            values = 0.5 * (a.flatten(0, 1) - obs_state["weights"]).square().sum(dim=-1)
        else:
            values = self.divergence(
                a.flatten(0, 1),
                obs_state["weights"],
                cost,
                observed_self=observed_self,
                observed_statistics=observed_stats,
            )
        losses = values.reshape(syn_work.shape[0], syn_work.shape[2], -1).mean(dim=2)
        norm_weights = obs_state["trace_weights"]
        if norm_weights is not None:
            losses = losses * norm_weights.reshape_as(losses)
        if needs_pack:
            losses = losses.new_zeros(effective_mask.shape).masked_scatter(effective_mask, losses.flatten())
        if static_weights is not None:
            losses = losses * static_weights
        return losses

    def forward(self, syn, obs, shot_index=None):
        """返回各道散度之和，开启道均衡时为按观测质量加权的平均值。"""
        return self.trace_losses(syn, obs, shot_index=shot_index).sum()


class Misfit_WS_dUOT_PerBand(torch.nn.Module, Misfit):
    """对各 Morlet 频带独立标定的压力失配，输入 [炮, 时间, 道] 压力。

    band_kwargs_list 每项为单频求解器参数，dt 为秒，频率为 Hz，
    epsilon、rho 为 s²，time_bin 为采样点数。逐道输出为各带等权均值。
    """

    _supports_shot_index = True

    def __init__(self, band_kwargs_list):
        super().__init__()
        band_kwargs_list = list(band_kwargs_list)
        self.bands = torch.nn.ModuleList()
        for kwargs in band_kwargs_list:
            if kwargs.get("trace_normalize", False):
                raise ValueError("Per-band 失配不支持 trace_normalize=True")
            band = Misfit_WS_dUOT(**kwargs)
            if len(band.frequencies) != 1:
                raise ValueError("band_kwargs_list 每项必须指定一个 Morlet 中心频率")
            self.bands.append(band)
        if not self.bands:
            raise ValueError("band_kwargs_list 必须至少包含一个频带")

        self._joint = None
        ignored = ("frequencies", "trace_mask", "trace_weights")
        first = self.bands[0]
        common = {key: value for key, value in band_kwargs_list[0].items() if key not in ignored}
        if len(self.bands) > 1 and all(
                {key: value for key, value in options.items() if key not in ignored} == common
                and self._same_trace_buffer(band.trace_mask, first.trace_mask)
                and self._same_trace_buffer(band.trace_weights, first.trace_weights)
                for band, options in zip(self.bands[1:], band_kwargs_list[1:])):
            # 同尺度同设置时同时复用 FFT 网格和行分块，有限容差下也与多频旧路径一致。
            frequencies = tuple(band.frequencies[0] for band in self.bands)
            self._joint = Misfit_WS_dUOT(frequencies=frequencies, trace_mask=first.trace_mask,
                                        trace_weights=first.trace_weights, **common)

    @staticmethod
    def _same_trace_buffer(left, right):
        """判断 [炮, 道] 的采集掩码或道权重是否可共享。"""
        if left is None or right is None:
            return left is right
        return left.dtype == right.dtype and left.device == right.device and torch.equal(left, right)

    @property
    def last_iterations(self):
        """返回上次各带求解的最大迭代数，未求解时为 None。"""
        if self._joint is not None:
            return self._joint.last_iterations
        return max((b.last_iterations for b in self.bands if b.last_iterations is not None), default=None)

    @property
    def last_residual(self):
        """返回上次各带求解的最大绝对势残差 (s²)。"""
        if self._joint is not None:
            return self._joint.last_residual
        return max((b.last_residual for b in self.bands if b.last_residual is not None), default=None)

    @property
    def last_relative_residual(self):
        """返回上次各带求解的最大无量纲相对势残差。"""
        if self._joint is not None:
            return self._joint.last_relative_residual
        return max((b.last_relative_residual for b in self.bands if b.last_relative_residual is not None), default=None)

    def clear_observation_cache(self, *, reset_stats=False):
        """释放各带观测缓存，可选清零缓存命中与未命中计数。"""
        for band in self.bands:
            band.clear_observation_cache(reset_stats=reset_stats)
        if self._joint is not None:
            self._joint.clear_observation_cache(reset_stats=reset_stats)

    clear_cache = clear_observation_cache

    def trace_losses(self, syn, obs, shot_index=None):
        """返回 [炮, 道] 的各带散度均值 (s²)，炮索引对应全局掩码。"""
        if self._joint is not None:
            return self._joint.trace_losses(syn, obs, shot_index)
        return torch.stack([b.trace_losses(syn, obs, shot_index) for b in self.bands]).mean(dim=0)

    def trace_l2_losses(self, syn, obs, shot_index=None):
        """返回 [炮, 道] 的各带分箱散射质量平方差均值（无量纲）。"""
        if self._joint is not None:
            return self._joint.trace_l2_losses(syn, obs, shot_index)
        return torch.stack([b.trace_l2_losses(syn, obs, shot_index) for b in self.bands]).mean(dim=0)

    def forward(self, syn, obs, shot_index=None):
        """对所有有效道求和，返回标量散度 (s²)。"""
        return self.trace_losses(syn, obs, shot_index=shot_index).sum()
