"""S2.3 CPU 离线首步与 K 探针。先运行 s23_fit.py，两者可传入相同的新子目录名。"""
import sys
sys.dont_write_bytecode = True
from s23_fit import DR, ROOT, OUT, FROZEN, OLD, REF, dest, digest, verify
import hashlib
import json
import platform
from pathlib import Path
import subprocess
from time import perf_counter
from types import ModuleType

import numpy as np
import scipy
import torch
from torch.func import functional_call

REFERENCES = ("Grid","SmoothGrid","CNN","B_IN")
NAMES = REFERENCES+("E1","E2")
POINTS = {"core":(1000,3750), "deep":(2300,3750), "left":(2300,1000)}
RADII = (100,200,400)


def load_s22():
    """加载 S2.2 定义及 S0 检查，只在内存处理目录迁移，不执行历史 main 或修改文件。"""
    verify()
    path = OUT/"ablate_mapping_step1.py"
    source = path.read_text()
    # 旧版散列索引以原路径为键，当前归档位于 experiments 下。
    if OLD != FROZEN:
        source = source.replace('FROZEN = DR/"a100_multiscale_v4_dw/frozen"',
                                'FROZEN = OUT.parent/"a100_multiscale_v4_dw/frozen"')
        source = source.replace('previous["input_sha256"][str(path.relative_to(ROOT))]',
            'previous["input_sha256"][str(path.relative_to(ROOT)).replace("experiments/a100_multiscale_v4_dw/", "a100_multiscale_v4_dw/")]')
    module = ModuleType("s22")
    module.__file__ = str(path)
    exec(compile(source,str(path),"exec"),module.__dict__)
    assert module.FROZEN == FROZEN
    return module


s = load_s22()
mask, x, z = s.sediment, s.x, s.z
configs = [s.read(s.S0/arm/"config.yaml")["training"] for arm in s.SOURCES.values()]
assert all(c["betas"]==[.9,.95] and c["adam_eps"]==1e-8 and not c["center_sediment"] for c in configs)
ADAM = dict(betas=tuple(configs[0]["betas"]),eps=configs[0]["adam_eps"])


def network(name, folder, fit):
    """返回同一固定 z 的 CPU 映射，沉积层增量 m/s；预训练结束后重新冻结初始输出。"""
    if name in REFERENCES:
        net = s.make_map(name)
        assert s.signature(net)==REF["mappings"][name]["info"]
    else:
        base = s.make_map("CNN").network.backbone
        meta = fit[name]
        for k,p in base.named_parameters():
            assert hashlib.sha256(p.detach().numpy().tobytes()).hexdigest()==meta["init_weights_sha256"][k]
        path = folder/f"s23_{name}.pt"
        assert digest(path)==meta["checkpoint_sha256"]
        base.vmin, base.vmax = meta["vmin"],meta["vmax"]
        base.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        net = s.env["SedimentDelta"](s.env["ZeroInitDeltaNet"](base),s.water_rows)
        assert s.signature(net)["input_sha256"]==REF["mappings"]["CNN"]["info"]["input_sha256"]
    assert np.array_equal(s.v0, (torch.tensor(s.v0,dtype=torch.float32)+net()).detach().numpy())
    return net


def vjp(net, field):
    """将 [z,x] 余切场作用于输出，返回参数字典 Jᵀfield，不累积梯度。"""
    params = dict(net.named_parameters())
    cotangent = torch.as_tensor(field,dtype=torch.float32)
    return dict(zip(params,torch.autograd.grad(net(),tuple(params.values()),cotangent)))


@torch.no_grad()
def trial(net, grad, direction, eta, opt):
    """用原始参数副本执行一次实际 Adam 或 GD/sign；返回 FP32 物理步(m/s)及新参数。"""
    if opt=="Adam":
        params = {k:p.detach().clone() for k,p in net.named_parameters()}
        optimizer = torch.optim.Adam(params.values(),lr=eta,**ADAM)
        for k,p in params.items():
            p.grad = grad[k]
        optimizer.step()
    else:
        params = {k:p+eta*direction[k] for k,p in net.named_parameters()}
    delta = functional_call(net,params,())
    vp = torch.from_numpy(s.v0).float()+delta
    assert vp.min()>s.bounds[0] and vp.max()<s.bounds[1]
    return vp.numpy()-s.v0,params


def calibrate(net, grad, direction, scale, opt):
    """调标量 η 使沉积层实际 RMS 达 1 m/s，保留 FP32 最近实测步及是否满足 S2.2 精度。"""
    eta = 1/scale
    lo,hi = 0.,None
    history = []
    best_error = float("inf")
    for i in range(32):
        field,params = trial(net,grad,direction,eta,opt)
        rms = s.rms(field[mask])
        history.append([eta,rms])
        if abs(rms-1)<best_error:
            best_error = abs(rms-1)
            best = field,params,eta
        if best_error < s.LIMITS["rms_tolerance_m_s"]:
            break
        if rms<1:
            lo = eta
        else:
            hi = eta
        if hi is not None and hi-lo < hi*1e-7:
            break
        proposed = eta/rms if rms>0 else 2*eta
        if hi is not None and (not lo<proposed<hi or i>8):
            proposed = (lo+hi)/2
        eta = proposed
    return (*best,history,dict(precision="FP32",fp32_ok=best_error<s.LIMITS["rms_tolerance_m_s"],
                               abs_error_m_s=best_error))


def direct_check(net, params, field):
    """E2 对比同一步直接输出差与冻结初值包装差，限沉积层，单位 m/s。"""
    weights = {k.removeprefix("network.backbone."):v for k,v in params.items()}
    with torch.no_grad():
        base = net.network.backbone
        change = (functional_call(base,weights,())-base()).double().numpy()[mask]
        raw = functional_call(net,params,()).double().numpy()[mask]
    assert np.array_equal(raw,change)
    return dict(direct_step_rms_m_s=s.rms(change), raw_max_diff_m_s=float(abs(raw-change).max()),
                physical_max_diff_m_s=float(abs(field[mask]-change).max()),
                physical_cos=s.cos(change,field[mask]))


def first_step(net, g, grad, mean_grad, opt, check):
    """返回等物理 RMS 的速度步及其切线、分层均值、余弦和谱能量；Adam 切线取首步解析方向。"""
    if opt=="Adam":
        direction = {k:-a/(a.abs()+ADAM["eps"]) for k,a in grad.items()}
    elif opt=="GD":
        direction = {k:-a for k,a in grad.items()}
    else:
        direction = {k:-a.sign() for k,a in grad.items()}
    linear = s.tangent(net,direction)
    scale = s.rms(linear[mask])
    inner = sum(float((grad[k].double()*p).sum()) for k,p in direction.items())
    adj = abs(float(np.sum(g*linear))/inner-1)
    assert inner<0 and scale>0 and adj<1e-4
    field,params,eta,history,qc = calibrate(net,grad,direction,scale,opt)
    finite = s.measure(field,g,True)
    finite["band_100_400"] = finite["dct"]["100_200"]+finite["dct"]["200_400"]
    means = {k:float((mean_grad[k].double()*p).sum())/scale for k,p in direction.items()}
    closure = abs(sum(means.values())-float(linear[mask].mean()/scale))
    assert closure<1e-4
    result = dict(finite=finite,tangent=s.measure(linear/scale,g,True),eta=eta,trials_eta_rms=history,
                  calibration=qc,finite_vs_tangent_cos=s.cos(field,linear),adjoint_relative_error=adj,
                  layer_means_m_s=means,mean_closure_m_s=closure,
                  nonlinear_residual_rms_m_s=s.rms((field-eta*linear)[mask]))
    if check:
        result["direct_vs_wrapped"] = direct_check(net,params,field)
    return field,result


def steps(name, net):
    """复用四组历史 GD/sign，补算实际 Adam；新两组均测试三规则、两份 S0 梯度。"""
    check = name=="E2"
    methods = ("Adam",) if name in REFERENCES else ("Adam","GD","sign")
    results = {k:REF["mappings"][name][k] for k in ("GD","sign")} if name in REFERENCES else {}
    fields = {opt:[] for opt in methods}
    mean_grad = vjp(net,mask/mask.sum())
    if check:
        direct = net.network.backbone().detach().double().numpy()
        results["direct_start"] = dict(rmse_sediment_m_s=s.rms((direct-s.v0)[mask]),
            rmse_water_m_s=s.rms((direct-s.v0)[~mask]),exact_v0=bool(np.array_equal(direct,s.v0)))
    for loss,g in s.gradients.items():
        grad = vjp(net,g)
        if check:
            direct_grad = vjp(net.network.backbone,g)
            assert all(torch.equal(p,direct_grad[k.removeprefix("network.backbone.")]) for k,p in grad.items())
            results["direct_start"][loss+"_masked_vjp_equal"] = True
        for opt in methods:
            field,row = first_step(net,g,grad,mean_grad,opt,check)
            fields[opt].append(field)
            results.setdefault(opt,{})[loss] = row
    for opt,(a,b) in fields.items():
        results[opt].update(cross_cos=s.cos(a,b),cross_demeaned=s.cos(s.demean(a),s.demean(b)))
    return results


def run_steps(folder):
    """保存首步测量与直接输出验证 JSON，仅写入新文件。"""
    fit = json.loads((folder/"s23_fit.json").read_text())
    assert fit["source_sha256"]==digest(OUT/"s23_fit.py")
    result = {}
    for name in NAMES:
        net = network(name,folder,fit)
        row = steps(name,net)
        row["wrapped_exact_v0"] = True
        result[name] = row
        print(name,[(opt,loss,row[opt][loss]["finite"]["rms_m_s"]) for opt in ("Adam","GD","sign")
                    for loss in s.SOURCES],flush=True)
    assert "deepwave" not in sys.modules
    data = dict(adam=ADAM,reused_GD_sign=REFERENCES,fit_sha256=digest(folder/"s23_fit.json"),
                reference_sha256=digest(OUT/"mapping_step1.json"),mappings=result)
    with (folder/"s23_steps.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def precision_check(folder, fit):
    """仅对新增 FP32 超差项补做同梯度 FP64 等步长校验，保留全部原始试探与实测结果。"""
    rows = json.loads((folder/"s23_steps.json").read_text())["mappings"]
    checks = {}
    for name,row in rows.items():
        for opt in (("Adam",) if name in REFERENCES else ("Adam","GD","sign")):
            for loss,g in s.gradients.items():
                rec = row[opt][loss]
                if rec["calibration"]["fp32_ok"]:
                    continue
                net = network(name,folder,fit)
                grad = {k:p.double() for k,p in vjp(net,g).items()}
                direction = {k:-a/(a.abs()+ADAM["eps"]) if opt=="Adam" else
                             (-a if opt=="GD" else -a.sign()) for k,a in grad.items()}
                net.double()
                with torch.no_grad():
                    net.network.initial_output.copy_(net.network.backbone())
                scale = s.rms(s.tangent(net,direction)[mask])
                field,params,eta,history,qc = calibrate(net,grad,direction,scale,opt)
                assert qc["abs_error_m_s"]<1.e-5
                a = s.measure(field,g,True)
                a["band_100_400"] = a["dct"]["100_200"]+a["dct"]["200_400"]
                checks[f"{name}_{opt}_{loss}"] = dict(precision="FP64",finite=a,eta=eta,
                    trials_eta_rms=history,dc_difference=a["dc"]-rec["finite"]["dc"])
    return checks


def half_width(profile, center):
    """绝对幅值剖面，取中心所在连续半高区，两侧线性插值；触边返回截断下界和标识(m)。"""
    level = profile[center]/2
    widths, clipped = [], []
    for line in (profile[:center+1][::-1],profile[center:]):
        below = np.flatnonzero(line<level)
        clipped.append(not len(below))
        if len(below):
            j = int(below[0])
            length = j-1+(line[j-1]-level)/(line[j-1]-line[j])
        else:
            length = len(line)-1
        widths.append(float(length*12.5))
    return dict(hwhm_m=sum(widths)/2,sides_m=widths,clipped=clipped)


def widths(a, iz, ix):
    """沉积层 [z,x] 幅值在指定节点的横、垂半宽(m)，水层不计入剖面。"""
    return dict(x=half_width(a[iz],ix),z=half_width(a[s.water_rows:,ix],iz-s.water_rows))


def response_metrics(r, point, radius, probe):
    """对原始 Kq 统计能量、峰位与泄漏；半宽取绝对幅值，所有距离以 m 计。"""
    iz,ix = point
    a = abs(r)
    peak = a.max()
    pz,px = np.unravel_index(a.argmax(),r.shape)
    energy = r**2
    total = energy.sum()
    assert np.isfinite(r).all() and not r[~mask].any() and total>0 and peak>0
    dz,dx = z[:,None]-z[iz],x[None,:]-x[ix]
    result = dict(local_energy={str(d):float(energy[radius<=d].sum()/total) for d in RADII},
                  dc=float(r[mask].mean()**2*mask.sum()/total),
                  peak_zx_m=[float(z[pz]),float(x[px])],peak_value=float(r[pz,px]),
                  shift_zx_m=[float(z[pz]-z[iz]),float(x[px]-x[ix])],
                  offset_m=float(radius[pz,px]),source_to_peak=float(r[iz,ix]/peak),
                  peak_width=widths(a,pz,px),source_width=widths(a,iz,ix),
                  rms_xz_m=[float(np.sqrt((energy*d**2).sum()/total)) for d in (dx,dz)],
                  row_constant_energy=float((r[mask].reshape(s.nz,s.nx).mean(1)**2).sum()*s.nx/total))
    if probe=="core":
        near,deep = radius<=100,s.regions["deep"]
        result["deep_leak"] = dict(peak_over_near100=float(a[deep].max()/a[near].max()),
                                 peak_over_global=float(a[deep].max()/peak),
                                 rms_over_near100=s.rms(r[deep])/s.rms(r[near]))
    return result


def probes():
    """返回六个无量纲 [z,x] 余切场，水层置零，高斯 σ=37.5 m，单位离散质量。"""
    for location,(zm,xm) in POINTS.items():
        iz,ix = int(np.flatnonzero(z==zm)[0]),int(np.flatnonzero(x==xm)[0])
        assert mask[iz,ix]
        radius = np.hypot(z[:,None]-zm,x[None,:]-xm)
        for kind in ("pixel","gauss"):
            q = (radius==0).astype(float) if kind=="pixel" else np.exp(-.5*(radius/37.5)**2)
            q[~mask] = 0
            q = (q/q.sum()).astype("float32").astype(float)
            yield f"{location}_{kind}",q,(iz,ix),radius


def response(net,name,arrays):
    """通过一次 VJP 和一次 JVP 得到各探针的精确线性响应，校验二次型及互易性。"""
    rows,inputs,outputs = {},[],[]
    for key,q,point,radius in probes():
        grad = vjp(net,q)
        # 若响应原始数组已写完，仅恢复统计；仍独立核对 VJP、二次型和互易性。
        array_key = f"{name}_{key}"
        r = arrays[array_key].astype(float) if array_key in arrays else s.tangent(net,grad)
        if name=="Grid":
            assert np.array_equal(q,r)
        # qᵀKq = Σ_l ||J_lᵀq||²，同时记录各层自响应贡献。
        contributions = {k:float(a.double().square().sum()) for k,a in grad.items()}
        self_energy = sum(contributions.values())
        error = abs(float((q*r).sum())/self_energy-1)
        assert self_energy>0 and error<1e-4, (name,key,error)
        row = response_metrics(r,point,radius,key.split("_")[0])
        row.update(quadratic_relative_error=error,self_energy=self_energy,
                   self_fraction={k:v/self_energy for k,v in contributions.items()})
        rows[key] = row
        arrays[f"{name}_{key}"] = r.astype("float32")
        inputs.append(q.ravel())
        outputs.append(r.ravel())
    gram = np.stack(inputs)@np.stack(outputs).T
    # 以对角几何均值归一化，避免远端接近零时相对误差失真。
    corr = gram/np.sqrt(np.outer(gram.diagonal(),gram.diagonal()))
    err = float(abs(corr-corr.T).max())
    assert err<1e-4,(name,err)
    return dict(probes=rows,normalized_gram=corr.tolist(),symmetry_error=err)


def run_local(folder):
    """保存 36 个 K 响应、数值验证、输入和环境指纹，不调用传播器。"""
    start = perf_counter()
    fit = json.loads((folder/"s23_fit.json").read_text())
    checks = precision_check(folder,fit)
    results = {}
    arrays = dict(x_m=x,z_m=z,sediment=mask)
    path = folder/"s23_responses.npz"
    if path.exists():
        with np.load(path) as saved:
            assert all(np.array_equal(a,saved[k]) for k,a in arrays.items())
            arrays.update({f"{name}_{key}":saved[f"{name}_{key}"] for name in NAMES for key,*_ in probes()})
    for name in NAMES:
        results[name] = response(network(name,folder,fit),name,arrays)
        print(name,results[name]["symmetry_error"],flush=True)
    assert "deepwave" not in sys.modules and not torch.cuda.is_initialized()
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f,**arrays)
    for p in (ROOT/"ADFWI/dip/dip_acoustic_model.py",ROOT/"ADFWI/dip/__init__.py",
              DR/"workflow/engine.py",OUT/"mapping_step1.json",OUT/"s23_fit.py",Path(__file__).resolve(),
              DR.parent/"dip/DIP-ADFWI/01_Multi-CNN/02_inversion_5layer-256-32-32-32-16.py",
              DR/"reparameterization-strategy/Overthrust-dv/03_3_inversion-vp-CNN-4x64.py"):
        s.sha(p)
    a = s.v0[mask].reshape(s.nz,s.nx)
    env = dict(device="cpu",threads=torch.get_num_threads(),dtype="float32",torch=torch.__version__,
               python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
               executable=sys.executable,git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    data = dict(points_zx_m=POINTS,order=list(results["Grid"]["probes"]),spacing_m=12.5,shape_zx=mask.shape,
                mask_nodes={k:int(v.sum()) for k,v in s.regions.items()},gaussian_sigma_m=37.5,probe_mass=1,
                v0_sediment_m_s=dict(mean=float(a.mean()),min=float(a.min()),max=float(a.max()),
                                     max_row_range=float(np.ptp(a,axis=1).max()),dz_step_range=np.array(
                                     [np.diff(a[:,0]).min(),np.diff(a[:,0]).max()]).tolist()),
                environment=env,input_sha256=s.hashes,elapsed_local_s=perf_counter()-start,
                arrays_sha256=digest(path),steps_sha256=digest(folder/"s23_steps.json"),
                fp64_calibration_checks=checks,mappings=results)
    with (folder/"s23_local.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


if __name__=="__main__":
    folder = dest()
    run_steps(folder)
    run_local(folder)
