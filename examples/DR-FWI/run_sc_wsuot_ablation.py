"""Oracle 与 Stage 2 消融。以 15 Hz 冻结数据运行，结果单独归档。"""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
from scipy.signal import butter, sosfilt, sosfiltfilt

import sc_wsuot_diag_utils as diag
from sc_wsuot_diag_utils import imaging

STAGE2 = ("stage2_multiscale", "stage2_precond", "stage2_weak_tv", "stage2_late_weight")
ADAPTIVE = "stage2a_adaptive_tv"
HANDOFF = "stage2b_scaled_late"
ORACLE_SCALED = "oracle_p1c_frozen_scaled"
FOLLOWUP = (ORACLE_SCALED, ADAPTIVE, HANDOFF)


class ScaledGrid(imaging.AcousticModel):
    """逐格优化 u，按给定深度尺度映射到物理速度 vp（m/s）。"""

    def __init__(self, vp, rho, cfg, scale, device):
        nz, nx = vp.shape
        vp_bound = cfg.get("vp_bound_m_s", imaging.small.VP_BOUND)
        super().__init__(0,0,nx,nz,cfg["dx_m"],cfg["dz_m"],vp,rho,vp_bound=vp_bound,
                         vp_grad=True,auto_update_vp=False,auto_update_rho=False,
                         free_surface=False,abc_type=cfg.get("abc_type", "PML"),nabc=cfg["nabc"],device=device)
        self.register_buffer("vp_start", self.vp.detach().clone())
        self.register_buffer("scale", torch.as_tensor(scale,device=device))
        del self.vp
        self.u = torch.nn.Parameter(torch.zeros_like(self.vp_start))
        self.pending_grad = None
        self.forward()

    def forward(self):
        self.vp = self.vp_start + self.scale*self.u
        if self.vp.requires_grad:
            self.vp.retain_grad()
        if self.pending_grad is not None:
            self.vp.grad = self.pending_grad
            self.pending_grad = None

    def after_update(self, optimizer, args, kwargs):
        """投影物理速度范围，再把最后一次反传的物理梯度交给原有快照。"""
        with torch.no_grad():
            lo, hi = self.lower_bound["vp"], self.upper_bound["vp"]
            denom = torch.where(self.scale > 0, self.scale, 1.)
            self.u.clamp_((lo-self.vp_start)/denom, (hi-self.vp_start)/denom)
            self.pending_grad = self.vp.grad.detach()


class ScaledFWI(imaging.AcousticFWI):
    """沿用原生物理梯度预处理，再以链式法则写入 Adam 的 u 梯度。"""

    def process_gradient(self, parameter, forw, idx=None):
        super().process_gradient(parameter, forw, idx)
        if idx == 0:
            self.model.u.grad = self.model.scale * parameter.grad


def parameter_scale(cfg, frozen_depth=0.):
    """返回 [深度,1] 的速度增量倍率，深部最大 3 倍。"""
    z = np.arange(imaging.small.NZ) * cfg["dz_m"]
    scale = np.interp(z,[0.,50.,175.,425.,650.,750.],[.5,.5,1.,2.5,3.,3.])
    scale[z < frozen_depth] = 0.
    return scale[:,None].astype(np.float32)


class ScaledTV(imaging.SmoothTV):
    """复用冻结实验的 SmoothTV，scale 为无量纲权重乘数。"""
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, vp):
        return self.scale * super().forward(vp)


class LateWeightedL2(imaging.Misfit_waveform_L2):
    """对同形状 [炮, 时间, 道] 记录施加固定无量纲晚时增益。"""
    def __init__(self, dt, gain):
        super().__init__(dt=dt)
        self.gain = gain[None, :, None]

    def forward(self, syn, obs):
        return super().forward(syn*self.gain, obs*self.gain)


def band_inputs(data, config, high_hz, device):
    """优先使用零相位低通，并以真值回放检查记录与子波滤波的离散等价性。"""
    if high_hz == 28:
        return data["p_full"], data["wavelet_full"], {"filter": "frozen_full"}
    sos = butter(4, high_hz, fs=1/config["dt_s"], btype="lowpass", output="sos")
    errors = {}
    for phase, filtering in (("zero_phase", sosfiltfilt), ("causal", sosfilt)):
        pressure = filtering(sos, data["p_full"], axis=1).astype(np.float32).copy()
        wavelet = filtering(sos, data["wavelet_full"]).copy()
        survey = imaging.make_survey(data, config, wavelet)
        replay = imaging.forward_pressure(data["vp_true"], data["rho"], survey, config, device)
        errors[phase] = imaging.small.rms(replay-pressure)/imaging.small.rms(pressure)
        if errors[phase] < 1e-4:
            return pressure, wavelet, dict(filter=phase,replay_relative_errors=errors)
    raise RuntimeError(f"{high_hz} Hz 观测与子波的滤波回放不一致：{errors}")


def run_experiment(name, device):
    """运行单组。每 25 轮保存速度、数据和正则梯度；频段切换时重置 Adam。"""
    data, cfg, stage1, _ = diag.inputs()
    qc_path = diag.OUTPUT/"fast_qc"/"summary.json"
    qc = json.loads(qc_path.read_text())
    if not all(check["passed"] for check in qc["finite_difference"].values()):
        raise RuntimeError("中心差分梯度校验未通过")
    out = diag.OUTPUT/name
    out.mkdir(parents=True, exist_ok=True)
    mode = "oracle_p1c_frozen" if name == ORACLE_SCALED else name
    vp = diag.oracle_init(mode, data["vp_true"]) if mode in diag.ORACLES else stage1
    if name == HANDOFF:
        if not (diag.OUTPUT/ADAPTIVE/"summary.json").is_file():
            raise RuntimeError("请先完成 Stage 2a")
        with np.load(diag.OUTPUT/ADAPTIVE/"final.npz") as archive:
            vp = archive["vp"]
    vp_start = vp.copy()
    schedule = [(28, 150 if name in STAGE2+FOLLOWUP and name != HANDOFF else 100)]
    if name in ("stage2_multiscale", ADAPTIVE):
        schedule = [(12,40),(18,50),(28,60)]
    budget = sum(iterations for _, iterations in schedule)
    tv_scale = .1 if name == "stage2_weak_tv" else 1.
    tv_z = .25 if name in FOLLOWUP else 1.
    scaled = name in (ORACLE_SCALED,HANDOFF,"stage2_precond")
    frozen = mode == "oracle_p1c_frozen"
    eta_min = 4. if name in (ORACLE_SCALED,HANDOFF) else 1.5
    time_gain = None
    if name == "stage2_late_weight":
        # 以体检测得的 0.732–1.005 s 为中心，平滑增益覆盖基底和相邻反射。
        time_gain = (1 + 2*np.exp(-.5*((data["t"]-.87)/.14)**2)).astype(np.float32)
    elif name in (ORACLE_SCALED,HANDOFF):
        time_gain = (1 + 5*np.exp(-.5*((data["t"]-.875)/.14)**2)).astype(np.float32)
    recipe = dict(schedule=schedule,tv_scale=tv_scale,optimizer="fresh Adam per band",lr=8.,
                  eta_min=eta_min,frozen_shallow=frozen,
                  native_illumination=name!="stage2_precond",data_sha256=cfg["data_sha256"],
                  input_stage1_vp_sha256=hashlib.sha256(vp_start.tobytes()).hexdigest())
    if time_gain is not None:
        recipe["late_gain"] = dict(center_s=.875 if name in FOLLOWUP else .87, sigma_s=.14, maximum=float(time_gain.max()))
    if name in FOLLOWUP or scaled:
        recipe.update(tv_z=tv_z,band_tv_energy_scaling=name==ADAPTIVE,scaled_parameter=scaled)
    if len(schedule) > 1:
        recipe["scheduler"] = "global cosine across bands"
    recipe = json.loads(json.dumps(recipe))
    recipe_path = out/"recipe.json"
    if recipe_path.is_file() and json.loads(recipe_path.read_text()) != recipe:
        raise RuntimeError(f"已存配置与本次实验不匹配：{out}")
    if (out/"summary.json").is_file():
        return
    imaging.small.save_json(recipe_path,recipe)
    histories, losses, gradient_rows, gradients_data, gradients_tv = [], [], [], [], []
    start_time = time.perf_counter()
    total = 0
    filters = []
    for high, iterations in schedule:
        p_obs, wavelet, filter_qc = band_inputs(data,cfg,high,device)
        band_tv = tv_scale
        if name == ADAPTIVE:
            band_tv *= (imaging.small.rms(p_obs)/imaging.small.rms(data["p_full"]))**2
            filter_qc["band_tv_scale"] = band_tv
        filters.append(dict(high_hz=high,**filter_qc))
        survey = imaging.make_survey(data,cfg,wavelet)
        if scaled:
            scale = parameter_scale(cfg,425. if frozen else 0.)
            model = ScaledGrid(vp,data["rho"],cfg,scale,device)
            fwi_class = ScaledFWI
        else:
            model=imaging.make_model(vp,data["rho"],cfg,device,trainable=True)
            fwi_class = imaging.AcousticFWI
        observation=imaging.SeismicData(survey)
        observation.data={"p":p_obs}
        weights=None
        if frozen and not scaled:
            weights=np.ones_like(vp)
            weights[:diag.DEEP_ROW]=0.
        processor=imaging.GradProcessor(grad_mask=weights,norm_grad=False,grad_smooth=0,
                                         forw_illumination=recipe["native_illumination"])
        optimizer=torch.optim.Adam(model.parameters(),lr=8.)
        if scaled:
            optimizer.register_step_post_hook(model.after_update)
        if len(schedule) > 1:
            # 切段重置动量，但各轮步长保持与单频基准相同的全局余弦轨迹。
            def rate_multiplier(step, offset=total):
                angle = math.pi * (offset + step) / budget
                return (1.5 + 0.5 * (8. - 1.5) * (1 + math.cos(angle))) / 8.
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=rate_multiplier)
        else:
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=iterations,eta_min=eta_min)
        loss_fn=imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
        if time_gain is not None:
            loss_fn=LateWeightedL2(cfg["dt_s"],torch.as_tensor(time_gain,device=device))
        fwi=fwi_class(propagator=imaging.make_propagator(model,survey,device),model=model,
            optimizer=optimizer,scheduler=scheduler,loss_fn=loss_fn,
            obs_data=observation,gradient_processor=processor,regularization_fn=ScaledTV(band_tv),
            regularization_weights_x=[1.,0.],regularization_weights_z=[tv_z,0.],
            waveform_normalize=False,cache_result=True,cache_result_epoch=1)
        checkpoints=sorted(set(range(25-total%25,iterations+1,25))|{iterations})
        previous=0
        for update in checkpoints:
            block=update-previous
            args=dict(batch_size=len(data["source_x"]),checkpoint_segments=imaging.small.CHECKPOINT_SEGMENTS)
            if torch.device(device).type=="cpu":
                for step in range(previous,update):
                    fwi.forward(iteration=1,start_iter=total+step,**args)
                    fwi.iter_vp[-1]=fwi.iter_vp[-1].copy()
            else:
                fwi.forward(iteration=block,start_iter=total+previous,**args)
            vp=fwi.iter_vp[-1]
            histories.extend(fwi.iter_vp[previous:update])
            losses.extend(fwi.iter_loss[previous:update])
            previous=update
            if not np.isfinite(vp).all() or not np.isfinite(losses[-1]):
                raise RuntimeError(f"{name} 第 {total+update} 轮出现非有限值")
            if recipe["frozen_shallow"]:
                np.testing.assert_array_equal(vp[:diag.DEEP_ROW],vp_start[:diag.DEEP_ROW])
            l2,tv,gd,gt=diag.objective_gradient(vp,data,cfg,wavelet,p_obs,device,band_tv,time_gain,tv_z)
            gradient_rows.append(dict(update=total+update,filter_high_hz=high,data_loss=l2,tv_loss=tv,band_tv_scale=band_tv,
                                      **diag.gradient_metrics(gd,gt)))
            gradients_data.append(gd)
            gradients_tv.append(gt)
            imaging.small.save_npz(out/"history.npz",vp_m_s=np.array(histories),loss_before_update=losses,
                                   updates=np.arange(1,len(histories)+1),gradient_data=gradients_data,gradient_tv=gradients_tv,
                                   gradient_updates=[row["update"] for row in gradient_rows])
            imaging.small.save_json(out/"gradient_history.json",gradient_rows)
            print(f"{name} {total+update} 轮（{high} Hz），loss={losses[-1]:.6g}。",flush=True)
        total+=iterations
        del fwi, optimizer, model
    survey=imaging.make_survey(data,cfg,data["wavelet_full"])
    p_syn=imaging.forward_pressure(vp,data["rho"],survey,cfg,device)
    imaging.small.save_npz(out/"final.npz",vp=vp,p_syn=p_syn)
    result=diag.metrics(vp,data["vp_true"])
    result.update(updates=total,wall_seconds=time.perf_counter()-start_time,device=device,
                  initial=diag.metrics(vp_start,data["vp_true"]),gradient_history=gradient_rows,filter_qc=filters,
                  pressure_normalized_rmse=imaging.small.rms(p_syn-data["p_full"])/imaging.small.rms(data["p_full"]))
    imaging.small.save_json(out/"summary.json",result)


def report():
    """统一汇总实验并和既有 Stage 2 终模共享同一真值与色标。"""
    data,cfg,stage1,stage2=diag.inputs()
    truth=data["vp_true"]
    result=dict(stage1=diag.metrics(stage1,truth),frozen_stage2=diag.metrics(stage2,truth),cases={})
    models,titles=[truth,stage1,stage2],["Truth","Stage 1","Frozen Stage 2"]
    profiles = {"Truth": truth, "Frozen Stage 2": stage2}
    offsets = np.abs(data["source_x"][:,None]-data["receiver_x"][None,:])*cfg["dx_m"]
    far = offsets >= 1200.
    late = (data["t"] >= .70) & (data["t"] <= 1.05)
    observed_far_late = data["p_full"][:,late,:].transpose(0,2,1)[far]
    for name in diag.ORACLES+STAGE2+FOLLOWUP:
        folder=diag.OUTPUT/name
        if (folder/"summary.json").is_file():
            result["cases"][name]=json.loads((folder/"summary.json").read_text())
            with np.load(folder/"final.npz") as archive:
                models.append(archive["vp"])
                profiles[name] = models[-1]
                result["cases"][name].update(diag.metrics(archive["vp"],truth))
                predicted = archive["p_syn"][:,late,:].transpose(0,2,1)[far]
                result["cases"][name]["far_late_pressure_normalized_rmse"] = (
                    imaging.small.rms(predicted-observed_far_late)/imaging.small.rms(observed_far_late))
            titles.append(name)
    if ORACLE_SCALED in result["cases"]:
        with np.load(diag.OUTPUT/ORACLE_SCALED/"history.npz") as history:
            result["oracle_scaled_at_100"] = diag.metrics(history["vp_m_s"][99],truth)
    imaging.small.save_json(diag.OUTPUT/"summary.json",result)
    imaging.small.plot_velocity_comparison(diag.OUTPUT/"velocity_comparison.png",truth,models,titles)
    plt = imaging.small.plt
    fig, axes = plt.subplots(1,2,figsize=(9,5),sharey=True,layout="constrained")
    depth = np.arange(truth.shape[0])*cfg["dz_m"]
    for axis, group in zip(axes, (("Truth","oracle_p1c_frozen",ORACLE_SCALED),
                                   ("Truth","Frozen Stage 2",ADAPTIVE,HANDOFF))):
        for name in group:
            if name in profiles:
                label = name.replace("oracle_p1c_frozen_scaled","Scaled Oracle C").replace("oracle_p1c_frozen","Frozen Oracle C")
                label = label.replace(ADAPTIVE,"Stage 2a").replace(HANDOFF,"Stage 2b")
                axis.plot(np.median(profiles[name][:,8:-8],axis=1),depth,label=label)
        axis.axhline(650.,color="0.5",linestyle="--",linewidth=1)
        axis.set(xlabel="Median Vp (m/s)",ylim=(775.,400.))
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Depth (m)")
    fig.savefig(diag.OUTPUT/"basement_profiles.png",dpi=155)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp",required=True,choices=diag.ORACLES+STAGE2+FOLLOWUP+("report",))
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    if args.exp=="report":
        report()
    else:
        run_experiment(args.exp,args.device)


if __name__=="__main__":
    main()
