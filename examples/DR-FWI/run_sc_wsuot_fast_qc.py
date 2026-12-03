"""在冻结 15 Hz 算例上执行零迭代可观测性、梯度和离散误差体检。"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.signal import correlate, correlation_lags, sosfilt, butter

import sc_wsuot_diag_utils as diag
from sc_wsuot_diag_utils import imaging


def pressure(vp, data, config, wavelet, device):
    return imaging.forward_pressure(vp, data["rho"], imaging.make_survey(data, config, wavelet), config, device)


def basement_qc(data, config, device):
    """延长同一子波正演，用有/无基底差分估计可测到时与截断。"""
    truth = data["vp_true"]
    no_base = truth.copy()
    no_base[diag.BASEMENT_ROW:] = truth[diag.BASEMENT_ROW - 1]
    dt = config["dt_s"]
    extended = dict(config, nt=round(2.4 / dt) + 1)
    wavelet = np.pad(data["wavelet_full"], (0, extended["nt"] - config["nt"]))
    p_full = pressure(truth, data, extended, wavelet, device)
    delta = p_full - pressure(no_base, data, extended, wavelet, device)
    n = config["nt"]
    energy = np.square(delta, dtype=np.float64).sum(axis=(0, 2))
    ratio = energy[:n].sum() / np.square(p_full[:, :n], dtype=np.float64).sum()
    dx = config["dx_m"]
    offsets = np.abs(data["source_x"][:, None] - data["receiver_x"][None, :]) * dx
    c = np.array([1950., 2450., 2900.])
    thickness = np.array([175.-imaging.small.ACQUISITION_Z*config["dz_m"], 250., 225.])
    times = []
    for offset in (0., float(offsets.max())):
        ray = brentq(lambda p: float((2*thickness*p*c / np.sqrt(1-(p*c)**2)).sum())-offset,
                     0., .999999/c.max())
        times.append(float((2*thickness/(c*np.sqrt(1-(ray*c)**2))).sum())+config["source_delay_s"])
    cumulative = np.cumsum(energy) / energy.sum()
    return dict(basement_amp_ratio_pct=100*np.sqrt(ratio), basement_energy_ratio_pct=100*ratio,
                peak_s=float(energy[:n].argmax()*dt), energy_5_95_time_s=(np.searchsorted(cumulative,[.05,.95])*dt).tolist(),
                tail_5pct_energy_frac=float(energy[int(.95*n):n].sum()/energy[:n].sum()),
                energy_outside_record_fraction=float(energy[n:].sum()/energy.sum()), record_last_sample_s=(n-1)*dt,
                max_offset_m=float(offsets.max()), layered_specular_arrival_plus_source_delay_s=times,
                deepest_layer_head_wave_critical_offset_m=float((2*thickness*(c/3250.) / np.sqrt(1-(c/3250.)**2)).sum())), energy


def finite_difference(vp, data, config, device, g_data, g_tv):
    """两种目标分别沿内域深层方向使用同一中心差分步长。"""
    results = {}
    dt = config["dt_s"]
    obs = torch.as_tensor(data["p_full"])
    loss = imaging.Misfit_waveform_L2(dt=dt)
    for name, gradient in (("l2",g_data),("tv",g_tv)):
        direction = np.zeros_like(vp)
        direction[45:58,8:-8] = gradient[45:58,8:-8]
        direction /= max(float(np.abs(direction).max()), 1e-16)
        autodiff = float((gradient*direction).sum(dtype=np.float64))
        values = []
        for sign in (-1, 1):
            trial = vp + sign*.5*direction
            if name == "l2":
                p = pressure(trial,data,config,data["wavelet_full"],device)
                values.append(float(loss.forward(torch.as_tensor(p),obs)))
            else:
                values.append(float(imaging.SmoothTV().forward(torch.as_tensor(trial,dtype=torch.float64))))
        numerical = values[1]-values[0]
        error = abs(numerical-autodiff)/max(abs(autodiff),1e-12)
        results[name] = dict(finite_difference=numerical,autodiff=autodiff,relative_error=error,passed=error<.05)
    return results


def grid_qc(data, config, device):
    """单炮同物理模型正演，比较原网格和半网格的振幅与分窗相位时差。"""
    index = len(data["source_x"])//2
    coarse = dict(data, source_x=data["source_x"][index:index+1])
    fine = dict(coarse, source_x=2*coarse["source_x"], receiver_x=2*coarse["receiver_x"],
                rho=coarse["rho"].repeat(2,0).repeat(2,1))
    dt = config["dt_s"]
    cfg_fine = dict(config,nt=2*config["nt"]-1,dt_s=dt/2,dx_m=config["dx_m"]/2,dz_m=config["dz_m"]/2,nabc=2*config["nabc"])
    # 成像入口的炮检深度由网格索引定义。加密时同步加倍索引，保持 25 m 物理深度。
    n0 = pressure(data["vp_true"],coarse,config,data["wavelet_full"],device)
    n_fine, dt_fine = cfg_fine["nt"], cfg_fine["dt_s"]
    _, raw = imaging.small.wavelet(n_fine, dt_fine, config["source_f0_hz"], t0=config["source_delay_s"])
    wavelet = sosfilt(butter(4, config["full_band_hz"], fs=1/dt_fine, btype="bandpass", output="sos"), raw)
    # 正演直接注入源格点。网格面积缩小为 1/4，源振幅乘 4 保持平面点源积分相同。
    wavelet *= 4 * config["gain"]
    source = imaging.Source(n_fine, dt_fine, config["source_f0_hz"])
    depth_index = 2 * imaging.small.ACQUISITION_Z
    source.add_source(int(fine["source_x"][0]), depth_index, wavelet, "mt", np.eye(3))
    receiver = imaging.Receiver(n_fine, dt_fine)
    receiver.add_receivers(fine["receiver_x"], np.full(len(fine["receiver_x"]), depth_index), "pr")
    survey = imaging.Survey(source, receiver)
    n1 = imaging.forward_pressure(data["vp_true"].repeat(2,0).repeat(2,1), fine["rho"], survey, cfg_fine, device)[:,::2]
    # 逐道时差用互相关，振幅另报比例。
    rms = imaging.small.rms
    windows = {}
    for start, end in ((.25,.6),(.7,1.3)):
        a,b = (arr[0,round(start/dt):round(end/dt)] for arr in (n0,n1))
        shifts = correlation_lags(len(a),len(b))
        selected = np.abs(shifts*dt)<=.03
        lag = [int(shifts[selected][correlate(x,y)[selected].argmax()]) for x,y in zip(a.T,b.T)]
        windows[f"{start}-{end}"] = dict(median_abs_lag_ms=float(np.median(np.abs(lag))*dt*1000),
                                         amplitude_ratio_n1_n0=rms(b)/rms(a))
    return windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    data,cfg,stage1,_=diag.inputs()
    out=diag.OUTPUT/"fast_qc"
    out.mkdir(parents=True,exist_ok=True)
    basement, energy=basement_qc(data,cfg,args.device)
    l2,tv,g_data,g_tv=diag.objective_gradient(stage1,data,cfg,data["wavelet_full"],data["p_full"],args.device)
    fd=finite_difference(stage1,data,cfg,args.device,g_data,g_tv)
    base_rows = slice(imaging.small.ACQUISITION_Z, diag.BASEMENT_ROW)
    vp_profile = np.median(stage1[base_rows, 8:-8], axis=1)
    truth_profile = np.where(np.arange(imaging.small.ACQUISITION_Z, diag.BASEMENT_ROW) < 14, 1950.,
                             np.where(np.arange(imaging.small.ACQUISITION_Z, diag.BASEMENT_ROW) < 34, 2450., 2900.))
    delay = 2 * cfg["dz_m"] * (1/vp_profile - 1/truth_profile)
    basement["stage1_vertical_delay_estimate_ms"] = float(delay.sum()*1000)
    basement["stage1_425_650_vertical_delay_estimate_ms"] = float(delay[-18:].sum()*1000)
    result=dict(basement=basement, gradient=dict(data_loss=l2,tv_loss=tv,**diag.gradient_metrics(g_data,g_tv)),
                finite_difference=fd, grid_qc=grid_qc(data,cfg,args.device))
    imaging.small.save_npz(out/"diagnostics.npz",basement_time_energy=energy,data_gradient=g_data,tv_gradient=g_tv,
                          data_gradient_rms_by_depth=np.sqrt(np.mean(g_data**2,axis=1)),
                          tv_to_data_rms_ratio_by_depth=np.sqrt(np.mean(g_tv**2,axis=1))/np.maximum(np.sqrt(np.mean(g_data**2,axis=1)),1e-12))
    imaging.small.save_json(out/"summary.json",result)
    print(result,flush=True)
    if not all(check["passed"] for check in fd.values()):
        raise RuntimeError("中心差分梯度体检失败")


if __name__=="__main__":
    main()
