"""S2.1。仅在 CPU 上读冻结数组、计算 CNN 首步方向和历史统计，不导入传播器。"""
import ast
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys

import numpy as np
import scipy
from scipy.fft import dctn
import torch
from torch.func import functional_call, jvp

OUT = Path(__file__).resolve().parent
DR = OUT.parents[1]
ROOT = DR.parents[1]
S = OUT.parent / "s0_gpu_acceptance_20261214/ablation_3step/runs"
H = OUT.parent / "pilot_stage2a_cnn_diag"
P = OUT.parent / "pilot_stage2a"
FROZEN = DR / "a100_multiscale_v4_dw/frozen"
MODEL = DR / "workflow/model_loss.py"
CNN_FILE = ROOT / "ADFWI/dip/model/CNN.py"
PAIRS = {"L2": ("a_grid_l2", "c_cnn_l2"), "WS": ("b_grid_ws", "d_cnn_ws"),
         "Hybrid": ("e_grid_hybrid", "f_cnn_hybrid")}
torch.set_num_threads(2)
hashes = {}


def sha(path):
    """记录输入文件相对仓库路径，返回原始字节 SHA256。"""
    key = str(path.relative_to(ROOT))
    if key not in hashes:
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes[key]


def read(path):
    """读取已归档 JSON、JSONL 或 JSON 格式的配置，返回字典或记录列表。"""
    sha(path)
    text = path.read_text()
    return [json.loads(i) for i in text.splitlines()] if path.suffix == ".jsonl" else json.loads(text)


def checkpoint(path):
    """仅在 CPU 读取已有检查点的张量和元数据。"""
    sha(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def norm(a):
    """数组展平的 L2 范数，单位沿用输入。"""
    return float(np.linalg.norm(a))


def rms(a):
    """非空数组的均方根，单位沿用输入。"""
    return norm(a) / math.sqrt(a.size)


def cos(a, b):
    """同形非零场展平余弦，无量纲。"""
    return float(np.sum(a*b)) / (norm(a)*norm(b))


def definitions(file, names, env):
    """从工作树挑出指定定义，在给定命名空间加载，不执行模块级传播器导入。"""
    sha(file)
    nodes = [n for n in ast.parse(file.read_text()).body if getattr(n, "name", "") in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), env)
    return env


geo = FROZEN / "models_and_geometry.npz"
sha(geo)
with np.load(geo) as data:
    x, z = data["x_m"], data["z_m"]
    v0, truth = data["init_linear_fine"].astype(float), data["vp_true"].astype(float)
    sediment = ~data["water"]
target = truth - v0
bounds = read(FROZEN / "manifest.json")["config"]["vp_bounds_m_s"]
water_rows = int(np.argmax(sediment[:, 0]))
assert water_rows == 37 and sediment[37:].all() and not sediment[:37].any()
assert np.all(np.diff(x) == 12.5) and np.all(np.diff(z) == 12.5)
regions = definitions(DR / "workflow/evaluate.py", {"paper_masks"}, {})["paper_masks"](x, z, sediment)
n = int(sediment.sum())
nz, nx = v0[water_rows:].shape
radial = np.hypot(np.arange(nz)[:, None]/(2*nz*12.5), np.arange(nx)[None, :]/(2*nx*12.5))
edges = [0, 1/800, 1/400, 1/200, 1/100, 1/50, np.inf]
labels = ["gt800_including_DC", "400_800", "200_400", "100_200", "50_100", "lt50"]
output = dict(environment=dict(python=platform.python_version(), executable=sys.executable,
              numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__, device="cpu",
              threads=torch.get_num_threads(), git=subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()),
              shape_zx=list(v0.shape), spacing_m=12.5, water_rows=water_rows, bounds_m_s=bounds,
              region_nodes={k:int(m.sum()) for k,m in regions.items()}, input_sha256=hashes,
              reference="Δv_k = v_k - v0, truth direction = v_true - v0, g = gradient_vp[sediment]",
              units=dict(velocity="m/s", gradient="objective/(m/s)", dct="energy fraction, wavelength m"))
for path in [Path(__file__).resolve(), CNN_FILE, DR/"workflow/engine.py", DR/"workflow/_step_guard.py",
             DR/"workflow/config.py", ROOT/"ADFWI/dip/dip_acoustic_model.py"]:
    sha(path)


def measure(delta, g, spectrum=False):
    """输入 [z,x] 更新(m/s)及首步梯度，返回全沉积域能量及各分区方向。"""
    a = delta[sediment]
    assert not delta[~sediment].any() and np.isfinite(a).all()
    r = dict(rms_m_s=rms(a), mean_m_s=float(a.mean()), dc=float((a.mean()/rms(a))**2),
             structure_rms_m_s=float(a.std()), p99_m_s=float(np.quantile(abs(a), .99)),
             cos_minus_g={k: cos(delta[m], -g[m]) for k,m in regions.items()},
             cos_truth={k: cos(delta[m], target[m]) for k,m in regions.items()})
    if spectrum:
        power = dctn(delta[water_rows:], type=2, norm="ortho")**2
        total = float(power.sum())
        r["parseval_relative_error"] = abs(total/np.sum(a*a)-1)
        r["dct"] = {key:float(power[(radial >= lo) & (radial < hi)].sum()/total)
                    for key,lo,hi in zip(labels,edges,edges[1:])}
        r["gt800_without_DC"] = r["dct"][labels[0]]-r["dc"]
        assert abs(power[0,0]/total-r["dc"]) < 1e-12 and r["parseval_relative_error"] < 1e-12
        assert abs(sum(r["dct"].values())-1) < 1e-12
    return r


def demean(a):
    """对 [z,x] 沉积层做全局正交去均值，水层归零，单位不变。"""
    return np.where(sediment, a-a[sediment].mean(), 0.)


grads, fields, metrics, recipes = {}, {}, {}, {}
output["S0"] = {}
for name in sorted(itertools.chain(*PAIRS.values())):
    folder = S/name
    art = folder/"artifacts"
    rows = metrics[name] = read(folder/"report/metrics.jsonl")
    recipe = recipes[name] = read(art/"recipe.json")["recipe"]
    cfg = read(folder/"config.yaml")
    assert recipe["fingerprints"][geo.name] == sha(geo) and recipe["seed"] == 1234
    assert [i["update"] for i in rows] == [1,2,3]
    assert sha(art/"gradient_snapshot.npz") == rows[0]["gradient_snapshot_sha256"]
    sha(art/"final_model.npz")
    with np.load(art/"gradient_snapshot.npz") as snap, np.load(art/"final_model.npz") as final:
        assert int(snap["step"]) == 1 and np.array_equal(v0,snap["vp_before"])
        assert np.array_equal(x,final["x"]) and np.array_equal(z,final["z"])
        g = grads[name] = snap["gradient_vp"].astype(float)
        step, net = fields[name] = (snap["vp_after"]-v0,final["vp"]-v0)
    a,b = measure(step,g,True),measure(net,g,True)
    assert abs(a["cos_truth"]["sediment"]-rows[0]["direction_cosine"]) < 1e-7
    assert abs(a["rms_m_s"]-rows[0]["rms_update_m_s"]) < 1e-6
    assert abs(b["rms_m_s"]-rows[-1]["net_displacement_rms_m_s"]) < 1e-6
    output["S0"][name] = dict(step1=a, net3=b, gradient_water_l2=norm(g[~sediment]),
        gradient_sediment_l2=norm(g[sediment]), training=cfg["training"], band_hz=cfg["band_hz"],
        step_records=[{k:i[k] for k in ("rms_update_m_s","effective_lr","direction_cosine",
                      "objective_before_update","objective_after_update","retries")} for i in rows])
output["pairwise"] = {}
for group,names in zip(("Grid","CNN"),zip(*PAIRS.values())):
    output["pairwise"][group] = {
        a+" vs "+b:{key:{region:cos(fields[a][i][m], fields[b][i][m]) for region,m in regions.items()}
                    | {"demeaned_sediment":cos(demean(fields[a][i]),demean(fields[b][i]))}
                    for i,key in enumerate(("step1","net3"))} for a,b in itertools.combinations(names,2)}
output["gradient_matches"] = {loss:dict(relative_l2=norm((grads[a]-grads[b])[sediment])/norm(grads[b][sediment]),
    max_abs=float(abs(grads[a]-grads[b]).max()),cos=cos(grads[a][sediment],grads[b][sediment]))
    for loss,(a,b) in PAIRS.items()}

# 只加载工作树中的网络与包装层。核对 S0 未提交补丁及基线中的同一段定义。
origin = recipes["d_cnn_ws"]["environment"]
patch = S/"d_cnn_ws/artifacts/git_diff.patch"
sha(patch)
model_rel = str(MODEL.relative_to(ROOT))
patch_part = patch.read_text().split("diff --git a/"+model_rel+" ")[1].split("diff --git ")[0]
base = subprocess.check_output(["git","show",origin["git_sha"]+":"+model_rel], cwd=ROOT,text=True)
assert base.split("class ZeroInitDeltaNet")[1].split("def smooth_sediment_gradient")[0] == (
    MODEL.read_text().split("class ZeroInitDeltaNet")[1].split("def smooth_sediment_gradient")[0])
assert all(int(i.split(",")[0]) < 25 or int(i.split(",")[0]) > 153 for i in patch_part.split("@@ -")[1:])
assert subprocess.check_output(["git","show",origin["git_sha"]+":"+str(CNN_FILE.relative_to(ROOT))],
                               cwd=ROOT) == CNN_FILE.read_bytes()
assert "diff --git a/ADFWI/dip/model/CNN.py" not in patch.read_text()
env = definitions(MODEL, {"ZeroInitDeltaNet","SedimentDelta","CenterSediment","make_network"},
                  dict(torch=torch, F=torch.nn.functional, CNN=runpy.run_path(str(CNN_FILE))["CNN"],
                       SEED=1234, GRID_SIGMA=4, SHAPE=v0.shape, WATER_ROWS=water_rows))
nets = {k:env["make_network"]("deep_cnn","cpu",center_sediment=(k=="centered"))
        for k in ("raw","centered")}
raw = nets["raw"]
latent = raw.network.backbone.random_latent_vector
pars = dict(raw.named_parameters())
output["network"] = dict(architecture=str(raw), centered_architecture=str(nets["centered"]),
    s0_git=origin["git_sha"], s0_model_loss_sha=origin["source_sha256"][model_rel],
    s0_engine_matches=origin["source_sha256"][str((DR/"workflow/engine.py").relative_to(ROOT))]==sha(DR/"workflow/engine.py"),
    seed=1234, z=latent.tolist(), z_trainable=latent.requires_grad, unit=raw.network.backbone.unit,
    parameter_shapes={k:list(p.shape) for k,p in pars.items()}, parameters=sum(p.numel() for p in pars.values()),
    bias_parameters=[], normalization_parameters=[], initial_output_error={})
for net in nets.values():
    assert torch.equal(net(),torch.zeros_like(net()))
    assert all(torch.equal(p,pars[k]) for k,p in net.named_parameters())
for _,name in PAIRS.values():
    ref = checkpoint(S/name/"artifacts/checkpoint.pt")["network"]["network.initial_output"]
    err = float((ref - raw.network.initial_output).norm()/ref.norm())
    output["network"]["initial_output_error"][name] = err
    output["network"].setdefault("relative_error_below_1e-4", {})[name] = err < 1e-4
print("S0 arrays and network checked", flush=True)


@torch.no_grad()
def trial(net, direction, eta):
    """固定初态沿给定参数方向一次试探，返回限界后实际 FP32 速度差 [z,x]，m/s。"""
    params = {k:p+eta*direction[k] for k,p in net.named_parameters()}
    delta = functional_call(net, params, ())
    vp = torch.from_numpy(v0).float()+delta
    assert vp.min() > bounds[0] and vp.max() < bounds[1]
    return vp.numpy()-v0


@torch.no_grad()
def tangent(net, direction):
    """固定网络、参数切向量字典，返回 JVP [z,x]，单位 m/s 每单位系数。"""
    params = {k:p.detach() for k,p in net.named_parameters() if k in direction}
    return jvp(lambda weights:functional_call(net, weights, ()),(params,),(direction,))[1].numpy().astype(float)


def attribute(net, direction, g, grad):
    """输入首步方向、物理梯度与参数梯度，返回等 RMS 有限步、线性近似和分层贡献。"""
    linear = tangent(net,direction)
    scale = rms(linear[sediment])
    adjoint = sum(float((direction[k].double()*grad[k]).sum()) for k in direction)
    adj_error = abs(np.sum(g*linear)/adjoint-1)
    assert adj_error < 1e-4 and adjoint < 0
    # 每次均从初态试探同一方向，只校准标量，不累积更新。
    eta = 1/scale
    trials = []
    for _ in range(16):
        step = trial(net,direction,eta)
        actual = rms(step[sediment])
        trials.append([eta,actual])
        if abs(actual-1) < 1e-5:
            break
        eta /= actual
    assert abs(actual-1) < 1e-5
    pieces = {k:tangent(net,{k:v})/scale for k,v in direction.items()}
    unit = linear/scale
    closure = rms((sum(pieces.values())-unit)[sediment])
    assert closure < 1e-4
    # 分层 JVP 共用总切线的标尺。含交叉项的投影份额可相加，分层 RMS 不可直接相加。
    groups = {}
    for k,a in pieces.items():
        b = a[sediment]
        groups[k] = dict(mean_m_s=float(b.mean()), rms_m_s=rms(b), structure_rms_m_s=float(b.std()),
                         energy_projection=float(np.sum(a*unit)/np.sum(unit**2)),
                         theta_step_l2=eta*float(direction[k].double().norm()))
    return dict(finite=measure(step,g), linear=measure(unit,g), posthoc=measure(demean(step)/step[sediment].std(),g),
                eta=eta, trials_eta_rms=trials, grad_dot_linear=adjoint,
                adjoint_relative_error=adj_error, jvp_closure_rms_m_s=closure, groups=groups,
                theta_step_l2=math.sqrt(sum(row["theta_step_l2"]**2 for row in groups.values())),
                finite_vs_tangent_cos=cos(step,unit), nonlinear_residual_rms_m_s=rms((step-eta*linear)[sediment]))


output["one_step"] = {}
for loss in ("L2","WS"):
    name = PAIRS[loss][1]
    g = np.where(sediment,grads[name],0.)
    result = output["one_step"][loss] = dict(source=name, Grid=measure(-g/rms(g[sediment]),g))
    assert abs(result["Grid"]["cos_minus_g"]["sediment"]-1)<1e-12
    for mode,net in nets.items():
        params = dict(net.named_parameters())
        grad = dict(zip(params,torch.autograd.grad(net(),tuple(params.values()),torch.tensor(g,dtype=torch.float32))))
        if mode=="raw":
            # 独立检查：S0 实际 Adam 有 eps，使用记录的学习率，不与理想 sign 混同。
            row = metrics[name][0]
            eps = recipes[name]["training"]["adam_eps"]
            replay = trial(net,{k:-p/(p.abs()+eps) for k,p in grad.items()},row["effective_lr"])
            saved = fields[name][0]
            result["replay"] = dict(eps=eps, lr=row["effective_lr"], cos=cos(replay,saved),
                relative_l2=norm(replay-saved)/norm(saved), dc=measure(replay,g)["dc"],
                parameter_gradient_relative_norm_errors={
                    k:float(p.double().norm())/row["gradient_l2"][k]-1 for k,p in grad.items()})
        for opt in ("GD","sign"):
            direction = {k:(-p if opt=="GD" else -p.sign()) for k,p in grad.items()}
            result[mode+"_"+opt] = attribute(net,direction,g,grad)
    print(loss,"one-step checked",result["replay"],flush=True)


def historical(folder):
    """读取已有 20 步记录及末态。速度用 m/s，不生成历史权重或缺失梯度。"""
    cfg = read(folder/"config.yaml")["training"]
    log = read(folder/"report/metrics.jsonl")
    diag = read(folder/"report/diagnostic_history.jsonl")
    gate = read(folder/"report/first_step_gate.json")["attempts"][-1]
    ck = checkpoint(folder/"artifacts/checkpoint.pt")
    assert len(log)==20 and ck["update"]==20 and [d["update"] for d in diag]==list(range(21))
    assert np.array_equal(ck["run_initial_vp"].numpy(),v0)
    weights = {k:float(p.double().norm()) for k,p in ck["network"].items() if k in log[-1]["gradient_l2"]}
    assert len(weights)==len(log[-1]["gradient_l2"])
    result = dict(training=cfg, first_target_m_s=gate["target_rms_m_s"], terminal_layer_l2=weights,
        terminal_all_l2=math.sqrt(sum(v*v for v in weights.values())),
        missing=["theta_1_to_19","per_step_delta_theta","full_gradient_tensors","A_k_exact"],
        first_diagnostic=diag[0], last_diagnostic=diag[-1], records=[])
    if cfg["parameterization"]=="deep_cnn":
        structure = read(H/(folder.name+"_structure.json"))
        key = "network.backbone.CNN_out.0.weight"
        initial = structure["output_kernel_rms"]*math.sqrt(ck["network"][key].numel())
        result.update(output_weight_initial_l2=initial, output_weight_relative_change=weights[key]/initial-1)
        result["missing"].append("theta_0_except_output_norm")
        # 仅由末态保存的两矩和已接受 lr 计算理论步长范数，不逆推 theta_19 或梯度。
        group, = ck["adam"]["param_groups"]
        assert not group["weight_decay"] and not group["amsgrad"] and not group["maximize"]
        b1,b2 = group["betas"]
        length2 = 0.
        for k in group["params"]:
            state = ck["adam"]["state"][k]
            assert int(state["step"])==20
            first = state["exp_avg"].double()/(1-b1**20)
            second = state["exp_avg_sq"].double()/(1-b2**20)
            length2 += float(((first/(second.sqrt()+group["eps"]))**2).sum())
        length = log[-1]["effective_lr"]*math.sqrt(length2)
        result["last_moment_estimate"] = dict(theta_step_l2_before_fp32_rounding=length,
            A20_before_fp32_rounding=log[-1]["rms_update_m_s"]*math.sqrt(n)/length)
    else:
        result["grid_initial_vp_l2"] = norm(v0)
    path = 0.
    for i,row in enumerate(log,1):
        assert i==row["update"]
        step,net = row["rms_update_m_s"],row["net_displacement_rms_m_s"]
        path += step
        assert abs(path-row["cumulative_update_rms_m_s"])<1e-7
        guard = row["guard_attempts"][-1] if row["guard_attempts"] else {}
        mean = diag[i]["model_error"]["regions"]["sediment"]["bias_m_s"]-diag[i-1]["model_error"]["regions"]["sediment"]["bias_m_s"]
        result["records"].append(dict(step=i,rms_m_s=step,mean_step_m_s=mean,dc=(mean/step)**2,
            p99_m_s=guard.get("p99_m_s"),clip_ratio=guard.get("clip_ratio"),lr=row["effective_lr"],
            retries=row["retries"],path_rms_m_s=path,net_rms_m_s=net,path_over_net=path/net,
            rms_per_lr=step/row["effective_lr"],cos_truth=row["direction_cosine"],
            layer_gradient_l2=row["gradient_l2"],A_k_exact=None))
    assert abs(rms((ck["vp"].numpy()-v0)[sediment])-net)<1e-6
    return result


output["history"] = {folder.name:historical(folder) for folder in sorted(H.glob("*_20"))}
output["pilot_smoke"] = {k:[{key:s[key] for key in ("update","rms_update_m_s","direction_cosine")}
                            for s in v["samples"]] for k,v in read(P/"pilot_summary.json")["cnn_smoke"].items()}
output["guard"] = dict(source="workflow/engine.py:227-245,276-384,690-728; workflow/_step_guard.py:18-52",
    defaults=dict(max_rms=15,max_p99=60,max_clip=.02,backoff=.5,max_retries=5,max_loss_multiple=1.25),
    subsequent_requires="training.subsequent_guard=true", fixed_ceiling_with_retries=True,
    per_step_target_recalibration=False, scheduler_reduced_on_accepted_retry=True)
assert "deepwave" not in sys.modules
(OUT/"diagnostics.json").write_text(json.dumps(output,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
print("Historical logs checked. Wrote diagnostics.json")
