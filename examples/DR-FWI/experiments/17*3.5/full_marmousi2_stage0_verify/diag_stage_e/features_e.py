"""前向取自冻结 ws_duot.py 的 scattering_weights；仅在指定中间量提前返回。"""
from common_e import *
import torch.nn.functional as F

def feature(self,waveform,level):
    """单频带、观测峰值归一后的 [1,nt,道] 压力，返回 [道,1,时间或箱]。仅用于 drop18。"""
    require(self.pre_trace_normalize and not self.normalize_mass and self.amplitude_floor==.001
            and self.time_gain_power==0 and self.mass_floor==1e-6 and len(self.frequencies)==1,'特征配置')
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
    if level=='E1':
        return coefficients
    floor = self.amplitude_floor
    modulus = (coefficients.real.square() + coefficients.imag.square() + floor ** 2).sqrt() - floor
    if level=='E2':
        return modulus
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
    if level=='E3':
        return scattering
    right_pad = (-nt) % self.time_bin
    binned = F.pad(scattering, (0, right_pad))
    weights = binned.reshape(nshot * nreceiver, nband, -1, self.time_bin).sum(-1) * self.dt
    return weights

def pack(syn,obs,active):
    """筛掉零峰值道，按原生顺序打包并用同一观测峰值归一。"""
    valid=active & (obs.abs().amax(1)>0)
    x,y=[v.transpose(1,2)[valid].T.unsqueeze(0) for v in [syn,obs]]
    peak=observation_peak(y)
    return x/peak,y/peak,valid

def widths(p,tensor):
    """分箱宽度 s。补零部分不计入尾箱的有效积分长度。"""
    counts=torch.arange(NT,0,-p.time_bin,device=tensor.device).clamp_max(p.time_bin)
    return counts.to(tensor.dtype)*DT

def terms(p,syn,obs,active,level):
    """返回逐带标量目标、可选精确密度目标与每道质量和损失。无额外正演。"""
    x,y,valid=pack(syn,obs,active)
    a,b=feature(p,x,level),feature(p,y,level)
    residual=a-b
    if level!='E3b':
        power=residual.real.square()+residual.imag.square() if level=='E1' else residual.square()
        return .5*DT*power.sum(),None,None
    # 末箱按实际有效样点积分。密度目标不使用全带统一的名义箱宽。
    power=.5*residual.square()
    density=(power/widths(p,a)).sum()
    with torch.no_grad():
        mass=b.sum(-1,keepdim=True).clamp_min(1e-12)
        u,v=[(z/mass).clamp_min(1e-12) for z in (a,b)]
        ws=.5*(u-v).square().sum(-1)
        info=dict(mass=mass.flatten(),ws_trace_loss=ws.flatten(),tail_a=a[:,:,-1].flatten(),tail_b=b[:,:,-1].flatten(),
                  mass_l2=power.sum(-1).flatten(),effective=valid)
    return power.sum(),density,info

def chain_check(syn,obs,active):
    """一批真实压力核对分带分箱、E4 逐道损失及压力导数。相对 L2 误差均须小于 1e-6。"""
    result={}
    syn=syn.detach().requires_grad_()
    x,y,valid=pack(syn,obs,active)
    for p in d.misfit(active).bands:
        a,b=[feature(p,z,'E3b') for z in (x,y)]
        for raw,z in [(a,x),(b,y)]:
            require(torch.equal(raw,p.scattering_weights(z)[0]),'分箱前向逐比特检查')
        mass=b.sum(-1,keepdim=True).clamp_min(1e-12)
        u,v=[(z/mass).clamp_min(1e-12) for z in (a,b)]
        ours=.5*(u-v).square().sum(-1).flatten()
        ref=p.trace_l2_losses(syn,obs)[valid]
        def relative(a,b):
            """非零参考张量的 FP64 相对差。"""
            return float(torch.linalg.vector_norm((a-b).detach().double())/torch.linalg.vector_norm(b.detach().double()))
        grads=[torch.autograd.grad(z.sum(),syn,retain_graph=True)[0] for z in (ours,ref)]
        value,adj=relative(ours,ref),relative(*grads)
        require(max(value,adj)<1e-6,'E4 链路')
        count=NT%p.time_bin or p.time_bin
        result[str(p.frequencies[0])]=dict(value_rel=value,adjoint_rel=adj,bitwise_bins=True,
                tail_samples=count,pad_samples=p.time_bin-count,tail_s=count*DT,nominal_s=p.time_bin*DT)
    return result
