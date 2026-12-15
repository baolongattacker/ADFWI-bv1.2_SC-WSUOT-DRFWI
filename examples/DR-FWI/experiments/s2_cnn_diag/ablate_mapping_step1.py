"""S2.2，CPU 离线首步体检。只读 S0 梯度和 S2.1 指标，不调用波场或训练入口。"""
import ast
import csv
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.fft import dctn
import torch
from torch import nn
from torch.func import functional_call, jvp

OUT = Path(__file__).resolve().parent
DR = OUT.parents[1]
ROOT = DR.parents[1]
FROZEN = DR/"a100_multiscale_v4_dw/frozen"
S0 = OUT.parent/"s0_gpu_acceptance_20261214/ablation_3step/runs"
SOURCES = {"L2":"c_cnn_l2", "WS":"d_cnn_ws"}
MODEL = DR/"workflow/model_loss.py"
CNN_FILE = ROOT/"ADFWI/dip/model/CNN.py"
SEED = 1234
SIGMA = 4
METHODS = ("GD", "sign")
LIMITS = dict(dc_lt=.15, demeaned_cos_lt=.40, band_100_400_gt=.30, cos_minus_g_gt=.30,
              truth_gt=0., linearity_gt=.95, rms_target_m_s=1., rms_tolerance_m_s=1e-5)
DESIGN = {
    "Grid": "直接网格",
    "SmoothGrid": "工作流原有高斯映射，σ=4 格",
    "CNN": "现有 CNN，保留均值",
    "CNN_center": "现有 CNN，CenterSediment，仅作参照",
    "A_z": "相对 CNN 只换标准正态 z",
    "A_tanh": "相对 CNN 只换五处激活为 Tanh",
    "A_both": "相对 A_z 只换 Tanh，相对 A_tanh 只换 z",
    "B_IN": "相对 CNN 仅在每块卷积与激活之间加入无仿射 InstanceNorm2d",
    "C16": "固定空间噪声替代 FNN，14×38，16 倍上采样",
    "C4": "相对 C16 改为 56×152，保留后两次上采样",
    "C1": "相对 C4 改为 224×608，无上采样",
    "C1_multi": "相对 C1 仅将固定输入分为原分辨率、2 倍和 4 倍尺度"
}
REFERENCES = {"Grid","SmoothGrid","CNN","CNN_center"}
hashes = {}
torch.set_num_threads(2)


def load_metrics():
    """只提取 diagnose.py 自包含的函数定义，跳过其顶层任务和历史写入。"""
    names = {"sha","read","rms","norm","cos","definitions","measure","demean","trial","tangent"}
    path = OUT/"diagnose.py"
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),globals())


load_metrics()
previous = read(OUT/"diagnostics.json")
for path in (OUT/"diagnose.py", CNN_FILE, MODEL, DR/"workflow/evaluate.py",
             FROZEN/"models_and_geometry.npz", FROZEN/"manifest.json"):
    assert sha(path) == previous["input_sha256"][str(path.relative_to(ROOT))]
sha(Path(__file__).resolve())
with np.load(FROZEN/"models_and_geometry.npz") as data:
    x,z = data["x_m"], data["z_m"]
    v0 = data["init_linear_fine"].astype(float)
    target = data["vp_true"].astype(float)-v0
    sediment = ~data["water"]
bounds = read(FROZEN/"manifest.json")["config"]["vp_bounds_m_s"]
water_rows = int(np.argmax(sediment[:,0]))
assert water_rows==37 and sediment[37:].all() and not sediment[:37].any()
assert np.all(np.diff(x)==12.5) and np.all(np.diff(z)==12.5)
regions = definitions(DR/"workflow/evaluate.py", {"paper_masks"}, {})["paper_masks"](x,z,sediment)
nz,nx = v0[water_rows:].shape
radial = np.hypot(np.arange(nz)[:,None]/(2*nz*12.5), np.arange(nx)[None,:]/(2*nx*12.5))
edges = [0,1/800,1/400,1/200,1/100,1/50,np.inf]
labels = ["gt800_including_DC","400_800","200_400","100_200","50_100","lt50"]
env = definitions(MODEL, {"ZeroInitDeltaNet","SedimentDelta","CenterSediment",
                           "GridDelta","SmoothGrid","make_network"},
                  dict(torch=torch, F=nn.functional, CNN=runpy.run_path(str(CNN_FILE))["CNN"],
                       SEED=SEED, GRID_SIGMA=SIGMA, SHAPE=v0.shape, WATER_ROWS=water_rows))
gradients = {}
for loss,arm in SOURCES.items():
    folder = S0/arm
    path = folder/"artifacts/gradient_snapshot.npz"
    recipe = read(folder/"artifacts/recipe.json")["recipe"]
    assert recipe["fingerprints"]["models_and_geometry.npz"] == sha(FROZEN/"models_and_geometry.npz")
    assert sha(path)==read(folder/"report/metrics.jsonl")[0]["gradient_snapshot_sha256"]
    assert sha(path)==previous["input_sha256"][str(path.relative_to(ROOT))]
    with np.load(path) as snap:
        assert int(snap["step"])==1 and np.array_equal(v0,snap["vp_before"])
        gradients[loss] = np.where(sediment,snap["gradient_vp"].astype(float),0.)

# 嵌套取样，固定空间白噪声。以原线性层初始化下给定 z 的理论标准差匹配输入尺度。
spatial_noise = torch.randn((1,64,224,608),generator=torch.Generator().manual_seed(SEED))


class SpatialInput(nn.Module):
    """固定 [1,64,H,W] 无量纲卷积输入，替代 FNN，保留原输入层的激活。"""
    def __init__(self, values):
        super().__init__()
        self.register_buffer("values",values)
        self.activation = nn.LeakyReLU(.1)

    def forward(self, unused_z):
        """忽略原 z，返回固定特征经过激活的结果，不含可训练参数。"""
        return self.activation(self.values)


def make_map(name):
    """按预定义单因素对照构造 CPU 映射。输出水层冻结的零起步 [z,x] 速度增量，m/s。"""
    if name in REFERENCES:
        method = {"Grid":"grid","SmoothGrid":"smooth_grid"}.get(name,"deep_cnn")
        return env["make_network"](method,"cpu",center_sediment=name=="CNN_center")
    torch.manual_seed(SEED)
    base = env["CNN"](v0.shape,in_channels=[64,64,48,32,16],unit=1000,device="cpu")
    if name in ("A_z","A_both"):
        base.random_latent_vector = torch.randn(100,generator=torch.Generator().manual_seed(SEED))
    if name in ("A_tanh","A_both"):
        base.FNN_in[2] = nn.Tanh()
        for block in base.CNN_Blocks:
            block[2] = nn.Tanh()
    if name=="B_IN":
        for block in base.CNN_Blocks:
            block.insert(2,nn.InstanceNorm2d(block[1].out_channels,affine=False,track_running_stats=False))
    if name in ("C16","C4","C1","C1_multi"):
        factor = {"C16":16,"C4":4,"C1":1,"C1_multi":1}[name]
        fixed = spatial_noise[:,:,::factor,::factor].contiguous()
        if name=="C1_multi":
            # 保持通道数和卷积权重不变，后两组通道用粗网格双线性插值，逐通道匹配 RMS。
            fixed = fixed.clone()
            for channels, stride in ((slice(32,48),2),(slice(48,64),4)):
                src = spatial_noise[:,channels]
                low = nn.functional.interpolate(src[:,:,::stride,::stride],size=(224,608),
                                                mode="bilinear",align_corners=True)
                fixed[:,channels] = low*(src.square().mean((2,3),True)/low.square().mean((2,3),True)).sqrt()
        std = base.random_latent_vector.norm()/math.sqrt(3*100)
        base.FNN_in = SpatialInput(fixed*std)
        for i in range(4-int(math.log2(factor))):
            base.CNN_Blocks[i][0] = nn.Identity()
    return env["SedimentDelta"](env["ZeroInitDeltaNet"](base),water_rows)


def signature(net):
    """记录网络结构、权重和固定输入指纹，用于核实各对照的共同初态。"""
    assert torch.equal(net(),torch.zeros(v0.shape))
    params = dict(net.named_parameters())
    conv = hashlib.sha256()
    for k,p in params.items():
        if "CNN_" in k:
            conv.update(p.detach().numpy().tobytes())
    r = dict(parameters=sum(p.numel() for p in params.values()), architecture=str(net),
             shapes={k:list(p.shape) for k,p in params.items()},zero_start=True)
    if hasattr(net.network,"backbone"):
        base = net.network.backbone
        inp = base.FNN_in.values if isinstance(base.FNN_in,SpatialInput) else base.random_latent_vector
        r.update(conv_sha256=conv.hexdigest(),input_shape=list(inp.shape),input_mean=float(inp.mean()),
                 input_std=float(inp.std(unbiased=False)),input_sha256=hashlib.sha256(inp.numpy().tobytes()).hexdigest())
    return r


def calibrate(net,direction,scale,fp64=False):
    """沿固定方向从初态一次更新，标定沉积域 RMS=1 m/s，返回有限步和标量试探记录。"""
    eta = 1/scale
    trials = []
    lo,hi = 0.,None
    for _ in range(32):
        step = trial(net,direction,eta)
        actual = rms(step[sediment])
        trials.append([eta,actual])
        if abs(actual-1)<LIMITS["rms_tolerance_m_s"]:
            return step,trials,dict(precision="FP64" if fp64 else "FP32",fp32_ok=not fp64)
        if actual<1:
            lo = eta
        else:
            hi = eta
        if not fp64 and hi is not None and hi-lo < hi*1e-7:
            # FP32 权重舍入不能命中目标时，严格保留失败，另算同一方向的双精度诊断。
            break
        proposed = eta/actual
        if hi is not None and not lo<proposed<hi:
            proposed = (lo+hi)/2
        eta = proposed
    if fp64:
        raise ArithmeticError(f"双精度也未达到等物理步长 {trials}")
    precise = deepcopy(net).double()
    if hasattr(precise.network,"initial_output"):
        with torch.no_grad():
            precise.network.initial_output.copy_(precise.network.backbone())
    assert torch.count_nonzero(precise())==0
    direction64 = {k:p.double() for k,p in direction.items()}
    step,history,qc = calibrate(precise,direction64,scale,True)
    original = trial(net,direction,history[-1][0])
    qc.update(failed_fp32_trials=trials,fp32_at_eta_rms_m_s=rms(original[sediment]),
              fp32_vs_fp64_cos=cos(step,original),fp32_vs_fp64_rel=norm(step-original)/norm(step))
    return step,history,qc


def one_step(net, g, grad, mean_grad, opt):
    """同一份物理梯度下计算 GD 或理想 Adam sign 一步，输出 m/s 更新、谱及切线指标。"""
    d = {k:-p if opt=="GD" else -p.sign() for k,p in grad.items()}
    linear = tangent(net,d)
    scale = rms(linear[sediment])
    inner = sum(float((grad[k].double()*p).sum()) for k,p in d.items())
    adj_error = float(abs(np.sum(g*linear)/inner-1))
    assert adj_error<1e-4 and inner<0 and scale>0
    step,trials,qc = calibrate(net,d,scale)
    finite = measure(step,g,True)
    finite["band_100_400"] = finite["dct"]["100_200"]+finite["dct"]["200_400"]
    # <1,J_l d_l>/N 等于 <J_l^T(1/N),d_l>。一次伴随运算给出各层对总切线均值的贡献。
    means = {k:float((mean_grad[k].double()*p).sum())/scale for k,p in d.items()}
    closure = abs(sum(means.values())-float(linear[sediment].mean()/scale))
    assert closure<1e-4
    return step, dict(finite=finite, calibration=qc, tangent=measure(linear/scale,g,True),
            finite_vs_tangent_cos=cos(step,linear),eta=trials[-1][0],trials_eta_rms=trials,
            adjoint_relative_error=adj_error, layer_means_m_s=means,mean_closure_m_s=closure,
            nonlinear_residual_rms_m_s=rms((step-trials[-1][0]*linear)[sediment]))


def evaluate(net):
    """对同一网络初态、两种冻结梯度逐一测量，返回按优化规则分开的配对结果。"""
    params = dict(net.named_parameters())
    def vjp(field):
        """物理场 [z,x] 作为余切，返回各权重的 Jᵀ 乘积，不写入参数梯度。"""
        return dict(zip(params,torch.autograd.grad(net(),tuple(params.values()),torch.tensor(field,dtype=torch.float32))))
    mean_grad = vjp(sediment/sediment.sum())
    results = {opt:{} for opt in METHODS}
    fields = {opt:{} for opt in METHODS}
    for loss,g in gradients.items():
        grad = vjp(g)
        for opt in METHODS:
            fields[opt][loss],results[opt][loss] = one_step(net,g,grad,mean_grad,opt)
    for opt,r in results.items():
        a,b = fields[opt].values()
        r.update(cross_cos=cos(a,b),cross_demeaned=cos(demean(a),demean(b)))
    return results


def gates(pair):
    """以未舍入的两损失首步指标判定五项门禁，保留 WS 表头口径及严格双损失口径。"""
    checks = {}
    for loss in SOURCES:
        a = pair[loss]["finite"]
        checks[loss] = [a["dc"]<LIMITS["dc_lt"], pair["cross_demeaned"]<LIMITS["demeaned_cos_lt"],
                        a["band_100_400"]>LIMITS["band_100_400_gt"],
                        a["cos_minus_g"]["sediment"]>LIMITS["cos_minus_g_gt"] and
                        all(a["cos_truth"][m]>LIMITS["truth_gt"] for m in ("sediment","core","deep")),
                        pair[loss]["finite_vs_tangent_cos"]>LIMITS["linearity_gt"]]
    both = [a and b for a,b in zip(checks["WS"],checks["L2"])]
    return dict(checks=checks,both=both,ws_table_pass=all(checks["WS"]) and checks["L2"][4],
                strict_pass=all(both))


def save_table(rows):
    """按映射和优化规则导出双损失明细，能量为百分数，速度单位 m/s。"""
    with (OUT/"mapping_step1.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["mapping","rule","loss","RMS_m_s","DC_pct","demeaned_cos","100_400m_pct",
                         "cos_minus_g","truth_all","truth_core","truth_deep","finite_vs_tangent_cos",
                         "gate1","gate2","gate3","gate4","gate5","WS_table_pass","both_pass","precision","admit"])
        for name,row in rows.items():
            for opt in METHODS:
                pair = row[opt]
                for loss in SOURCES:
                    r = pair[loss]
                    a = r["finite"]
                    writer.writerow([name,opt,loss,a["rms_m_s"],a["dc"]*100,pair["cross_demeaned"],
                        a["band_100_400"]*100,a["cos_minus_g"]["sediment"],
                        *[a["cos_truth"][k] for k in ("sediment","core","deep")],
                        r["finite_vs_tangent_cos"],*pair["checks"][loss],pair["ws_table_pass"],
                        pair["strict_pass"],r["calibration"]["precision"],pair["admit"]])


def main():
    """执行固定清单，检查基线一致性，仅将离线结果写入当前独立目录。"""
    start = perf_counter()
    rows = {}
    for name in DESIGN:
        net = make_map(name)
        info = signature(net)
        if "conv_sha256" in info and name!="CNN":
            assert info["conv_sha256"]==rows["CNN"]["info"]["conv_sha256"]
        results = evaluate(net)
        for opt,pair in results.items():
            pair.update(gates(pair))
            pair["fp32_ok"] = all(pair[loss]["calibration"]["fp32_ok"] for loss in SOURCES)
            pair["admit"] = name not in REFERENCES and pair["strict_pass"] and pair["fp32_ok"]
            if name in ("CNN","CNN_center"):
                key = ("raw_" if name=="CNN" else "centered_")+opt
                for loss in SOURCES:
                    prior = previous["one_step"][loss][key]
                    for attr in ("dc","rms_m_s","mean_m_s"):
                        assert abs(pair[loss]["finite"][attr]-prior["finite"][attr])<1e-5
                    assert abs(pair[loss]["finite_vs_tangent_cos"]-prior["finite_vs_tangent_cos"])<1e-5
        rows[name]=dict(info=info,**results)
        print(name, [results[k]["both"] for k in METHODS], flush=True)
        del net
    assert "deepwave" not in sys.modules and len(rows)==len(DESIGN)
    report = dict(design=DESIGN, references=sorted(REFERENCES),methods=METHODS,limits=LIMITS,
        mask_nodes={k:int(v.sum()) for k,v in regions.items()},shape_zx=v0.shape,water_rows=water_rows,
        seed=SEED,sources=SOURCES,units={"velocity":"m/s","energy":"fraction","wavelength":"m"},
        environment=dict(python=platform.python_version(),torch=torch.__version__,device="cpu",
                         numpy=np.__version__,scipy=scipy.__version__,threads=torch.get_num_threads(),
                         executable=sys.executable,git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()),
        input_sha256=hashes, mappings=rows,elapsed_s=perf_counter()-start,
        admitted={opt:[name for name,v in rows.items() if v[opt]["admit"]] for opt in METHODS})
    save_table(rows)
    (OUT/"mapping_step1.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
