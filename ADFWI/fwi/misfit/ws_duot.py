"""一阶 Morlet 散射与逐道 KL 去偏非平衡 Sinkhorn 失配。"""

import math

import torch
import torch.nn.functional as F

from .base import Misfit


class Misfit_WS_dUOT(Misfit):
    """比较形状为 [炮, 时间, 道] 的归一化压力记录，返回可反传的标量。

    dt 以秒计，中心频率以 Hz 计，epsilon 和 rho 以 s² 计。
    rho 约束每道散射质量的生成与消失，epsilon 平滑传输计划。
    """

    def __init__(self, dt, frequencies=(6., 9., 12.), J=6, epsilon=0.0036,
                 rho=0.09, time_bin=10, chunk_size=128, max_iter=256,
                 tolerance=1e-5, amplitude_floor=1e-6, cache_observed=False,
                 trace_normalize=False, time_gain_power=0.0, time_gain_cap_s=None, trace_mask=None):
        super().__init__()
        if dt <= 0 or not frequencies or any(f <= 0 or 2 * dt * f >= 1 for f in frequencies):
            raise ValueError("Morlet 中心频率必须在 0 与 Nyquist 频率之间，dt 必须为正")
        if min(epsilon, rho, tolerance, amplitude_floor) <= 0:
            raise ValueError("epsilon、rho、tolerance 和 amplitude_floor 必须为正")
        if min(time_bin, chunk_size, max_iter) < 1 or J < 0:
            raise ValueError("时间分箱、分块和最大迭代数必须为正，J 必须非负")
        if not math.isfinite(time_gain_power) or time_gain_power < 0:
            raise ValueError("时间增益指数必须有限且非负")
        if time_gain_cap_s is not None and (not math.isfinite(time_gain_cap_s) or time_gain_cap_s <= 0):
            raise ValueError("时间增益上限必须为正的有限秒数")
        self.dt = dt
        self.frequencies = tuple(frequencies)
        self.J = J
        self.epsilon = epsilon
        self.rho = rho
        self.time_bin = time_bin
        self.chunk_size = chunk_size
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.amplitude_floor = amplitude_floor
        self.cache_observed = cache_observed
        self.trace_normalize = trace_normalize
        self.time_gain_power = time_gain_power
        self.time_gain_cap_s = time_gain_cap_s
        if trace_mask is not None:
            trace_mask = torch.as_tensor(trace_mask, dtype=torch.bool).clone()
            if trace_mask.ndim != 2 or not trace_mask.any():
                raise ValueError("显式采集掩码须为 [炮, 道] 且至少有一条有效道")
        self.trace_mask = trace_mask
        self._observation_cache = None
        self.observation_cache_hits = 0
        self.observation_cache_misses = 0
        self.last_residual = None
        self.last_iterations = None

    def scattering_weights(self, waveform):
        """把归一化压力 [炮, 时间, 道] 变成 [炮×道, 通道, 箱] 的散射质量。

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
        floor = self.amplitude_floor
        modulus = (coefficients.real.square() + coefficients.imag.square() + floor ** 2).sqrt() - floor
        fwhm = (2 ** self.J) * self.dt
        gaussian_sigma = fwhm / math.sqrt(8 * math.log(2))
        radius = math.ceil(4 * gaussian_sigma / self.dt)
        offsets = torch.arange(-radius, radius + 1, device=traces.device, dtype=traces.dtype) * self.dt
        gaussian = torch.exp(-0.5 * (offsets / gaussian_sigma).square())
        gaussian = (gaussian / gaussian.sum()).reshape(1, 1, -1)
        nband = len(self.frequencies)
        scattering = F.conv1d(modulus.reshape(-1, 1, nt), gaussian, padding=radius)
        scattering = scattering.reshape(-1, nband, nt).clamp_min(floor)

        # 用秒作为积分的参考单位，质量值保持无量纲。尾箱按实际样点积分。
        right_pad = (-nt) % self.time_bin
        binned = F.pad(scattering, (0, right_pad))
        weights = binned.reshape(nshot * nreceiver, nband, -1, self.time_bin).sum(-1) * self.dt
        starts = torch.arange(0, nt, self.time_bin, device=traces.device, dtype=traces.dtype)
        lengths = (nt - starts).clamp_max(self.time_bin)
        times = (starts + 0.5 * (lengths - 1)) * self.dt
        return weights, times

    def _trace_weights(self, observed_scattering, obs):
        """按无量纲散射质量倒数分配权重，原始观测 [炮, 时间, 道] 决定有效道。

        有效道权重和为 1。全静音时权重和为 0，失配及梯度也为 0。
        """
        # 观测活性取自加散射地板前的压力。地板只用于稳定 Sinkhorn 对数。
        active = obs.abs().amax(dim=1).reshape(-1) > 0
        observed_mass = observed_scattering.sum(dim=(1, 2))
        inverse_mass = torch.where(active, (observed_mass + self.amplitude_floor).reciprocal(), 0.)
        total_mass = inverse_mass.sum()
        return inverse_mass / torch.where(total_mass > 0., total_mass, 1.)

    def _transport_cost(self, a, b, cost, label):
        """求解每行一对正离散质量的 KL-UOT，返回 s² 标度的对偶目标值。"""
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
                    if residual <= self.tolerance:
                        f, g = updated_f, updated_g
                        break
                f, g = updated_f, updated_g
            else:
                row = int(changes.argmax())
                raise RuntimeError(
                    f"Sinkhorn 未收敛，{label}，块内行索引 {row}，"
                    f"迭代 {self.max_iter}，势变化 {residual:.3g} s²"
                )
            self.last_residual = max(self.last_residual, residual)
            self.last_iterations = max(self.last_iterations, iteration)

        # 包络定理允许固定已收敛的势，质量本身保留在自动微分图中。
        marginal_a = -rho * (a * torch.expm1(-f / rho)).sum(dim=1)
        marginal_b = -rho * (b * torch.expm1(-g / rho)).sum(dim=1)
        log_rows = a.log() + f / epsilon
        log_cols = b.log() + g / epsilon
        log_plan = log_rows[:, :, None] + log_cols[:, None, :] - scaled_cost
        plan_mass = torch.logsumexp(log_plan.flatten(1), dim=1).exp()
        entropy = epsilon * (a.sum(dim=1) * b.sum(dim=1) - plan_mass)
        return marginal_a + marginal_b + entropy

    def _observed_terms(self, obs, times):
        """缓存固定压力记录的散射质量、秒平方代价及观测自项。"""
        config = (self.dt, tuple(self.frequencies), self.J, self.epsilon, self.rho, self.time_bin,
                  self.amplitude_floor, self.chunk_size, self.max_iter, self.tolerance,
                  self.trace_normalize, self.time_gain_power, self.time_gain_cap_s)
        key = (obs.shape, obs.stride(), obs.dtype, obs.device, config)
        cached = self._observation_cache
        # 框架每轮切片会创建新张量，核对数值并持有独立快照，避免地址复用或原地修改误命中。
        if cached is not None and cached["key"] == key and torch.equal(obs, cached["waveform"]):
            self.observation_cache_hits += 1
            return cached

        with torch.no_grad():
            waveform = obs.detach().clone()
            # 沿原观测的内存布局执行与无缓存路径相同的变换。
            b, _ = self.scattering_weights(obs)
            trace_weights = self._trace_weights(b, obs) if self.trace_normalize else None
            b = b.flatten(0, 1)
            cost = 0.5 * (times[:, None] - times[None, :]).square()
            self.last_residual, self.last_iterations = 0., 0
            self_terms = []
            for start in range(0, b.shape[0], self.chunk_size):
                end = min(start + self.chunk_size, b.shape[0])
                self_terms.append(self._transport_cost(b[start:end], b[start:end], cost,
                                                      f"观测自项，行 {start}–{end - 1}"))
            cached = dict(key=key, waveform=waveform, weights=b, cost=cost, self_terms=torch.cat(self_terms),
                          statistics=(self.last_residual, self.last_iterations), trace_weights=trace_weights)
        self._observation_cache = cached
        self.observation_cache_misses += 1
        return cached

    def divergence(self, a, b, cost, *, observed_self=None, observed_statistics=(0., 0)):
        """计算 [道×通道, 箱] 上的去偏 UOT，返回逐行散度及迭代诊断。"""
        self.last_residual, self.last_iterations = observed_statistics
        divergences = []
        for start in range(0, a.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, a.shape[0])
            a_chunk = a[start:end]
            b_chunk = b[start:end]
            cross = self._transport_cost(a_chunk, b_chunk, cost, f"交叉项，行 {start}–{end - 1}")
            self_a = self._transport_cost(a_chunk, a_chunk, cost, f"合成自项，行 {start}–{end - 1}")
            if observed_self is None:
                self_b = self._transport_cost(b_chunk, b_chunk, cost, f"观测自项，行 {start}–{end - 1}")
            else:
                self_b = observed_self[start:end]
            mass_difference = a_chunk.sum(dim=1) - b_chunk.sum(dim=1)
            correction = (self.epsilon / 2) * mass_difference.square()
            divergences.append(cross - 0.5 * (self_a + self_b) + correction)
        return torch.cat(divergences)

    def trace_losses(self, syn, obs):
        """输入 [炮, 时间, 道] 压力，返回 [炮, 道] 的 s² 标度通道平均散度。

        道均衡开启时返回各道对加权平均失配的贡献。
        """
        if syn.shape != obs.shape or syn.ndim != 3 or min(syn.shape) < 1:
            raise ValueError("syn 与 obs 必须为相同的非空 [炮, 时间, 道] 张量")
        if syn.dtype != obs.dtype or syn.device != obs.device or syn.dtype not in (torch.float32, torch.float64):
            raise ValueError("syn 与 obs 必须使用相同设备和 float32 或 float64 精度")
        mask = self.trace_mask
        if mask is not None:
            if mask.shape != (syn.shape[0], syn.shape[2]):
                raise ValueError("显式采集掩码与本批次炮、道数不符")
            mask = mask.to(syn.device)
            # 已切除的道没有物理残差，仅打包有效道以节省逐道传输计算。
            syn = syn.transpose(1, 2)[mask].T.unsqueeze(0)
            obs = obs.transpose(1, 2)[mask].T.unsqueeze(0)
        a, times = self.scattering_weights(syn)
        if self.cache_observed and not obs.requires_grad and not torch.is_autocast_enabled() and not torch.is_autocast_cpu_enabled():
            cached = self._observed_terms(obs, times)
            trace_weights = cached["trace_weights"]
            values = self.divergence(a.flatten(0, 1), cached["weights"], cached["cost"],
                                     observed_self=cached["self_terms"], observed_statistics=cached["statistics"])
        else:
            b, _ = self.scattering_weights(obs)
            trace_weights = self._trace_weights(b, obs) if self.trace_normalize else None
            cost = 0.5 * (times[:, None] - times[None, :]).square()
            values = self.divergence(a.flatten(0, 1), b.flatten(0, 1), cost)
        losses = values.reshape(syn.shape[0], syn.shape[2], -1).mean(dim=2)
        if trace_weights is not None:
            losses = losses * trace_weights.reshape_as(losses)
        if mask is not None:
            losses = losses.new_zeros(mask.shape).masked_scatter(mask, losses.flatten())
        return losses

    def forward(self, syn, obs):
        """返回各道散度之和，开启道均衡时为按观测质量加权的平均值。"""
        return self.trace_losses(syn, obs).sum()
