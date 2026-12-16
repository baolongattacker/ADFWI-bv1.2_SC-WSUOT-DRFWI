"""S2.3c 单机 CPU 离线分解。默认执行 measure，另用 render 从归档复绘并导出表格。"""
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
from pathlib import Path
import json
import platform
import hashlib
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch.func import functional_call, jvp
import s23_diagnose as d

s, mask = d.s, d.mask
OUT, ROOT = d.OUT, d.ROOT
MODELS = ("CNN","B_IN","CNN_2blk")
GROUPS = ("A","B","C")
REFS = ("Grid","SmoothGrid")
RULES = ("GD","Adam")
W = "network.backbone.FNN_in.0.weight"
PROBES = list(d.probes())
BASE = json.loads((OUT/"s23_local.json").read_text())
STEPS = json.loads((OUT/"s23_steps.json").read_text())["mappings"]
TOL = s.LIMITS["rms_tolerance_m_s"]


def provenance():
    """检查 S2.3 归档与当前输入一致性，返回相对路径及 SHA256。"""
    checks = dict(BASE["input_sha256"])
    for key,value in checks.items():
        if d.digest(ROOT/key)!=value:
            raise ValueError(key)
    for name,key in [("s23_responses.npz","arrays_sha256"),("s23_steps.json","steps_sha256")]:
        assert d.digest(OUT/name)==BASE[key]
    for name in ("s23_local.json","s23_responses.npz","s23_steps.json"):
        checks[str((OUT/name).relative_to(ROOT))]=d.digest(OUT/name)
    assert [p[0] for p in PROBES]==BASE["order"]
    return checks


def construct(name):
    """从已有构造器取得固定输入、零增量网络，返回网络和三组参数名。"""
    if name=="CNN_2blk":
        # 直接传 221×601 会得到 56×151。按要求从相同的 224×608 画布起步，
        # 只给原生 forward 已有的中心裁切指定物理网格，不改变 z、卷积或上采样。
        torch.manual_seed(s.SEED)
        base = s.env["CNN"]((224,608),in_channels=[64,32,16],device="cpu",unit=1000.)
        base.h_v0,base.w_v0 = s.v0.shape
        net = s.env["SedimentDelta"](s.env["ZeroInitDeltaNet"](base),s.water_rows)
    else:
        net = d.network(name,OUT,None)
    params = dict(net.named_parameters())
    conv = [k for k in params if k.startswith(("network.backbone.CNN_Blocks.","network.backbone.CNN_out."))]
    assert set(params)=={W,*conv} and len(conv)==(3 if name=="CNN_2blk" else 5)
    base = net.network.backbone
    assert base.FNN_in[0].bias is None and net().count_nonzero()==0
    assert sum(isinstance(m,torch.nn.InstanceNorm2d) for m in net.modules())==(4 if name=="B_IN" else 0)
    info = s.signature(net)
    assert info["input_sha256"]==d.REF["mappings"]["CNN"]["info"]["input_sha256"]
    info["W_sha256"] = hashlib.sha256(params[W].detach().numpy().tobytes()).hexdigest()
    groups = dict(A=list(params),B=[W],C=conv)
    info["group_parameters"] = {k:sum(params[n].numel() for n in keys) for k,keys in groups.items()}
    z = base.random_latent_vector.double()
    info["latent"] = dict(min=float(z.min()),max=float(z.max()),norm_sq=float(z.square().sum()),
                          l1=float(z.abs().sum()),shape_after_linear=list(base.FNN_in(z.float()).shape))
    assert info["latent"]["shape_after_linear"]==[1,64,*([56,152] if name=="CNN_2blk" else [14,38])]
    assert tuple(net().shape)==s.v0.shape and np.array_equal((torch.from_numpy(s.v0).float()+net()).detach().numpy(),s.v0)
    return net,groups,info


def split_stats(a,b,c):
    """同一尺度的三个 [z,x] 线性场，返回相对闭合、范数比、平方比及交叉项。"""
    norm = s.norm(a)
    rb,rc = s.norm(b)/norm,s.norm(c)/norm
    cross = 2*float((b*c).sum())/norm**2
    err = s.norm(a-(b+c))/norm
    assert err<1e-4 and abs(rb**2+rc**2+cross-1)<2.1e-4, (err,rb,rc,cross)
    return dict(closure=err, max_abs_error=float(abs(a-(b+c)).max()),norm_B_A=rb,norm_C_A=rc,
                squared_B_A=rb**2,squared_C_A=rc**2,cross_over_A2=cross,cos_B_C=s.cos(b,c),
                rms={k:s.rms(v[mask]) for k,v in zip(GROUPS,(a,b,c))},
                mean_over_A_rms={k:float(v[mask].mean())/s.rms(a[mask]) for k,v in zip(GROUPS,(a,b,c))})


def summarize(fields):
    """从六个未缩放的 Kq 场汇总几何量、去 DC 条带占比、归一化格拉姆矩阵。"""
    rows = {}
    for key,q,point,radius in PROBES:
        r = fields[key]
        row = d.response_metrics(r,point,radius,key.split("_")[0])
        row["stripe_no_dc"] = (row["row_constant_energy"]-row["dc"])/(1-row["dc"])
        rows[key] = row
    gram = np.stack([p[1].ravel() for p in PROBES])@np.stack([fields[k].ravel() for k in rows]).T
    assert (gram.diagonal()>0).all()
    gram /= np.sqrt(np.outer(gram.diagonal(),gram.diagonal()))
    err = float(abs(gram-gram.T).max())
    assert err<1e-4,err
    return dict(probes=rows,normalized_gram=gram.tolist(),symmetry_error=err,
                deep_left_coupling=dict(pixel=float(gram[2,4]),gauss=float(gram[3,5])))


def local(name,net,groups,old,arrays):
    """对相同余切分组计算 JVP，A 独立获得，绝不由 B+C 构造；返回闭合和空间统计。"""
    fields = {k:{} for k in groups}
    qc = {}
    for key,q,_,_ in PROBES:
        grad = d.vjp(net,q)
        errors = {}
        for group,keys in groups.items():
            direction = {k:grad[k] for k in keys}
            if group=="A" and name!="CNN_2blk":
                r = old[f"{name}_{key}"].astype(float)
            else:
                r = s.tangent(net,direction)
                arrays[f"{name}_{group}_{key}"] = r.astype("float32")
            # 按块累加，避免对两块网络的全连接层同时创建多份双精度副本。
            quadratic = sum(float(t.double().square().sum()) for v in direction.values()
                            for t in v.flatten().split(2000000))
            errors[group] = abs(float((q*r).sum())/quadratic-1)
            assert errors[group]<1e-4,(name,key,group,errors)
            fields[group][key] = r
        qc[key] = split_stats(*(fields[k][key] for k in GROUPS))
        qc[key]["quadratic_relative_error"] = errors
    return {k:summarize(v) for k,v in fields.items()},qc


@torch.no_grad()
def trial(net,grad,direction,eta,rule):
    """仅复制活动参数，静止参数沿用原值；执行单次更新并返回 [z,x] 速度差(m/s)。"""
    active = {k:v for k,v in net.named_parameters() if k in grad}
    assert set(active)==set(direction)==set(grad)
    if rule=="Adam":
        new = {k:p.detach().clone() for k,p in active.items()}
        optimizer = torch.optim.Adam(new.values(),lr=eta,**d.ADAM)
        for k,p in new.items():
            p.grad = grad[k]
        optimizer.step()
    else:
        new = {k:p+eta*direction[k] for k,p in active.items()}
    delta = functional_call(net,new,(),strict=False)
    vp = torch.from_numpy(s.v0).to(delta)+delta
    assert vp.min()>s.bounds[0] and vp.max()<s.bounds[1]
    return vp.numpy()-s.v0


def calibrate(net,grad,direction,rule,scale):
    """复用 S2.3 标量试探规则，输入切线 RMS，返回最接近 1 m/s 的实测步和历史。"""
    eta = 1/scale
    lo,hi = 0.,None
    history = []
    error = float("inf")
    for i in range(32):
        field = trial(net,grad,direction,eta,rule)
        rms = s.rms(field[mask])
        history.append([eta,rms])
        if abs(rms-1)<error:
            best,error = (field,eta),abs(rms-1)
        if error<TOL:
            break
        if rms<1:
            lo = eta
        else:
            hi = eta
        if hi is not None and hi-lo<hi*1e-7:
            break
        proposed = eta/rms if rms>0 else 2*eta
        if hi is not None and (not lo<proposed<hi or i>8):
            proposed = (lo+hi)/2
        eta = proposed
    return (*best,history,error)


def gd_equivalence(net,g,grad_w,linear,eta,field):
    """独立截获激活前 a=Wz 的梯度，直接注入 a 的 GD 步，核对切线与实际速度差。"""
    layer = net.network.backbone.FNN_in[0]
    z = net.network.backbone.random_latent_vector
    norm_sq = float(z.double().square().sum())
    saved = []
    hook = layer.register_forward_hook(lambda m,args,value:saved.append(value))
    try:
        out = net()
        ga, = torch.autograd.grad(out,saved[0],torch.as_tensor(g,dtype=out.dtype))
        a = saved[0].detach()
    finally:
        hook.remove()
    # 直接把线性层输出替换为独立张量，在同一原生解码路径核对，不新增参数或网络。
    def decode(value):
        """输入线性层激活前向量，返回冻结水层的增量(m/s)。"""
        hook = layer.register_forward_hook(lambda m,args,output:value)
        try:
            return net()
        finally:
            hook.remove()
    da = -norm_sq*ga
    with torch.no_grad():
        rel = float(torch.linalg.vector_norm(-grad_w@z-da)/torch.linalg.vector_norm(da))
        _,ja = jvp(decode,(a,),(da,))
        tangent_error = s.norm(ja.numpy()-linear)/s.norm(linear)
        actual = (torch.from_numpy(s.v0).float()+decode(a+eta*da)).numpy()-s.v0
        err = s.norm(actual-field)/s.norm(field)
        cosine = s.cos(actual,field)
    assert rel<1e-5 and tangent_error<1e-4 and cosine>.9999,(rel,tangent_error,cosine)
    return dict(norm_z_sq=norm_sq,lr_W=eta,lr_a=eta*norm_sq,delta_a_relative_error=rel,
                tangent_relative_error=tangent_error,finite_relative_error=err,finite_cos=cosine,
                direct_rms_m_s=s.rms(actual[mask]))


def pair_cross(fields):
    """对 L2、WS 速度场计算原始与扣沉积层均值后的余弦。"""
    a,b = fields["L2"],fields["WS"]
    return dict(cross_cos=s.cos(a,b),cross_demeaned=s.cos(s.demean(a),s.demean(b)))


def step_metrics(net,grad,direction,linear,g,rule):
    """测量分组实际步及切线方向、正交 DCT 能量、分区余弦和标定误差。"""
    scale = s.rms(linear[mask])
    inner = sum(float((p.double()*q).sum()) for k in grad for p,q in zip(
        grad[k].flatten().split(2000000),direction[k].flatten().split(2000000)))
    adj = abs(float((g*linear).sum())/inner-1)
    assert inner<0 and adj<1e-4,(inner,adj)
    field,eta,history,error = calibrate(net,grad,direction,rule,scale)
    a = s.measure(field,g,True)
    a["band_100_400"] = a["dct"]["100_200"]+a["dct"]["200_400"]
    result = dict(finite=a,tangent=s.measure(linear/scale,g,True),eta=eta,trials_eta_rms=history,
                  finite_vs_tangent_cos=s.cos(field,linear),adjoint_relative_error=adj,
                  nonlinear_residual_rms_m_s=s.rms((field-eta*linear)[mask]),
                  calibration=dict(precision="FP32",fp32_ok=error<TOL,abs_error_m_s=error))
    return field,result


def steps(name,net,groups):
    """分离同一初态下的未标定线性贡献，另对各组独立做等 RMS 有限步。"""
    rows = {k:{rule:{} for rule in RULES} for k in GROUPS}
    qc,eq = {},{}
    for rule in RULES:
        fields = {k:{} for k in GROUPS}
        qc[rule] = {}
        for loss,g in s.gradients.items():
            grad = d.vjp(net,g)
            direction = {k:(-a if rule=="GD" else -a/(a.abs()+d.ADAM["eps"])) for k,a in grad.items()}
            linear = {}
            for group,keys in groups.items():
                subgrad = {k:grad[k] for k in keys}
                subdir = {k:direction[k] for k in keys}
                linear[group] = s.tangent(net,subdir)
                if group=="A" and name!="CNN_2blk":
                    rows[group][rule] = STEPS[name][rule]
                    old = rows[group][rule][loss]["tangent"]
                    assert abs(old["dc"]-(linear[group][mask].mean()/s.rms(linear[group][mask]))**2)<1e-6
                    continue
                field,row = step_metrics(net,subgrad,subdir,linear[group],g,rule)
                fields[group][loss] = field
                rows[group][rule][loss] = row
                if group=="B" and rule=="GD":
                    eq[loss] = gd_equivalence(net,g,grad[W],linear[group],row["eta"],field)
                print(name,group,rule,loss,round(row["finite"]["rms_m_s"],8),flush=True)
            qc[rule][loss] = split_stats(*(linear[k] for k in GROUPS))
            del grad,direction,subdir,subgrad
        for group,pair in fields.items():
            if pair:
                rows[group][rule].update(pair_cross(pair))
    return rows,qc,eq


def precision(data):
    """仅对新测 FP32 标定超差项用原梯度在 FP64 核验，结果另存，不替换实测。"""
    results = {}
    for name,model in data["models"].items():
        for group in GROUPS:
            if group=="A" and name!="CNN_2blk":
                continue
            for rule in RULES:
                for loss,g in s.gradients.items():
                    rec = model["steps"][group][rule][loss]
                    if rec["calibration"]["fp32_ok"]:
                        continue
                    net,groups,_ = construct(name)
                    grad = {k:v.double() for k,v in d.vjp(net,g).items() if k in groups[group]}
                    direction = {k:(-a if rule=="GD" else -a/(a.abs()+d.ADAM["eps"])) for k,a in grad.items()}
                    net.double()
                    with torch.no_grad():
                        net.network.initial_output.copy_(net.network.backbone())
                    scale = s.rms(s.tangent(net,direction)[mask])
                    field,eta,history,error = calibrate(net,grad,direction,rule,scale)
                    assert error<TOL
                    a = s.measure(field,g,True)
                    results[f"{name}_{group}_{rule}_{loss}"] = dict(eta=eta,trials=history,finite=a,
                        dc_difference=a["dc"]-rec["finite"]["dc"])
    return results


def measure(folder,verified_four=None):
    """CPU 离线计算，保存新增响应、原始输入指纹、分组结果和数值核验，不覆盖存档。"""
    inputs = provenance()
    start = perf_counter()
    output = dict(inputs=inputs,seed=s.SEED,spacing_m=12.5,shape_zx=mask.shape,water_rows=s.water_rows,
                  points_zx_m=d.POINTS,order=BASE["order"],sigma_m=37.5,adam=d.ADAM,rms_tolerance_m_s=TOL,
                  reused="Grid/SmoothGrid and 4-block A raw responses and finite steps from S2.3",
                  environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                    scipy=d.scipy.__version__,device="cpu",threads=torch.get_num_threads(),dtype="float32",
                    executable=sys.executable,git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()),
                  references={},models={})
    arrays = {}
    with np.load(OUT/"s23_responses.npz") as old:
        for name in REFS:
            fields = {k:old[f"{name}_{k}"].astype(float) for k in BASE["order"]}
            output["references"][name] = dict(local=summarize(fields),steps={k:STEPS[name][k] for k in RULES})
        for name in MODELS:
            if verified_four is not None and name!="CNN_2blk":
                # 仅在本次修正两块画布时复用已算完、输入一致的四块结果。
                archive,cache = verified_four
                assert archive["inputs"]==inputs
                net,groups,info = construct(name)
                assert archive["models"][name]["info"]==info
                output["models"][name]=archive["models"][name]
                for group in ("B","C"):
                    for key in BASE["order"]:
                        field_key=f"{name}_{group}_{key}"
                        arrays[field_key]=cache[field_key]
                output["reused_four_from_measure_sha256"]=archive["measure_code_sha256"]
                continue
            net,groups,info = construct(name)
            responses,checks = local(name,net,groups,old,arrays)
            print(name,"local closure",max(q["closure"] for q in checks.values()),flush=True)
            results,linear,eq = steps(name,net,groups)
            assert net().count_nonzero()==0
            output["models"][name] = dict(info=info,local=responses,local_split=checks,steps=results,
                                          tangent_split=linear,gd_equivalence=eq)
            del net
    output["fp64_checks"]=precision(output)
    assert not torch.cuda.is_initialized() and "deepwave" not in sys.modules
    path = folder/"s23c_split.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**arrays)
    output.update(elapsed_s=perf_counter()-start,arrays_sha256=d.digest(path),
                  measure_code_sha256=measure_hash())
    with (folder/"s23c_split.json").open("x") as f:
        json.dump(output,f,indent=2,allow_nan=False)
    print("CPU seconds",output["elapsed_s"])


def measure_hash():
    """仅指纹化数值部分，允许在同一脚本中独立维护绘图代码。"""
    return hashlib.sha256(Path(__file__).read_bytes().split(b"\n# RENDER")[0]).hexdigest()

# RENDER

def view_rows(data):
    """依次给出两个网格参照及三种架构的 A/B/C 组，统一图表顺序。"""
    for name in REFS:
        ref = data["references"][name]
        yield name,"",ref["local"],ref["steps"]
    for name in MODELS:
        model = data["models"][name]
        for group in GROUPS:
            yield name,group,model["local"][group],model["steps"][group]


def plot(data,folder):
    """绘制等比例沉积层响应，统一有符号相对色标，圈内能量按原始 Kq 计算。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.colors import LinearSegmentedColormap
    ink = "#132f48"
    cmap = LinearSegmentedColormap.from_list("signed",["#174178","#54a1c8","#fafaf8","#ef9967","#9b1535"],513)
    fig,axes = plt.subplots(11,6,figsize=(21,15.2))
    fig.subplots_adjust(left=.133,right=.985,top=.889,bottom=.071,wspace=.055,hspace=.255)
    fig.text(.023,.953,"S2.3c   |   Spatial response by parameter group",weight="bold",size=22,color=ink)
    fig.text(.023,.925,"A   All weights         B   Linear input layer only         C   Shared convolutions only"
             "             /             Circle   400 m around input         Label   energy inside circle",size=12,color="#355878")
    with np.load(OUT/"s23_responses.npz") as old, np.load(folder/"s23c_split.npz") as new:
        for i,(name,group,local,_) in enumerate(view_rows(data)):
            for j,(key,_,_,_) in enumerate(PROBES):
                ax = axes[i,j]
                if not group or (group=="A" and name!="CNN_2blk"):
                    raw = old[f"{name}_{key}"]
                else:
                    raw = new[f"{name}_{group}_{key}"]
                a = raw[s.water_rows:]
                zm,xm = d.POINTS[key.split("_")[0]]
                image = ax.imshow(a/np.abs(a).max(),cmap=cmap,interpolation="nearest",vmin=-1,vmax=1,
                                  extent=[-.00625,7.50625,2.75625,.45625],aspect="equal",origin="upper")
                ax.add_patch(Circle((xm/1000,zm/1000),.4,edgecolor="#123347",linewidth=.85,facecolor="none"))
                fraction = local["probes"][key]["local_energy"]["400"]
                ax.text(.98,.93,f"{100*fraction:.2f}%",ha="right",va="top",fontsize=9.3,color=ink,
                        transform=ax.transAxes,bbox=dict(boxstyle="round,pad=.14",fc="white",alpha=.88,ec="none"))
                ax.set_xticks([0,3.75,7.5],labels=["0","3.75","7.5"] if i==10 else [""]*3)
                ax.set_yticks([1,2.3],labels=["1.0","2.3"] if j==0 else [""]*2)
                ax.tick_params(length=2,labelsize=9,colors=ink)
                for spine in ax.spines.values():
                    spine.set_color("#9aaab5")
                    spine.set_linewidth(.52)
                if i==0:
                    pos = ["Core","Deep center","Deep left"][j//2]
                    ax.set_title(pos+("   /   pixel" if j%2==0 else "   /   Gaussian"),
                                 size=11.6,weight="bold",color=ink,pad=8)
                if j==0:
                    ax.text(-.29,.5,name,transform=ax.transAxes,ha="right",va="center",fontsize=12,
                            color=ink,weight="bold")
                    if group:
                        ax.text(-.204,.5,group,transform=ax.transAxes,ha="center",va="center",
                                fontsize=12,weight="bold",color="white",bbox=dict(boxstyle="round,pad=.23",
                                fc=dict(A="#53687c",B="#00776e",C="#8a4d3a")[group],ec="none"))
    for i in (1,4,7):
        y = (axes[i,0].get_position().y0+axes[i+1,0].get_position().y1)/2
        fig.add_artist(plt.Line2D([.023,.985],[y,y],transform=fig.transFigure,lw=.65,color="#a7b8c5"))
    fig.text(.023,.024,"Axes in km   /   x right, z down   /   Gaussian σ = 37.5 m",color=ink,size=11)
    bar = fig.colorbar(image,cax=fig.add_axes([.39,.028,.31,.012]),orientation="horizontal",ticks=[-1,-.5,0,.5,1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2,colors=ink)
    fig.text(.724,.026,"Response / max |response| per panel",color=ink,size=11)
    with (folder/"s23c_response.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=220)
    plt.close(fig)


def detail(data,folder):
    """按未舍入结果自动生成中文核验附表，含 66 个响应和 44 个首步。"""
    lines = ["# S2.3c　完整量测附表", "",
             "分组、单位和归一化定义见[中文报告](S2.3c_参数组响应分解.md)。A 为全参数，B 仅全连接，C 仅卷积。", ""]
    def table(header,rows):
        """把列名与等长行写为 Markdown 表。"""
        lines.extend(["|"+header+"|","|---|"+"---:|"*header.count("|")])
        for row in rows:
            assert len(row)==header.count("|")+1
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    def probe_label(key):
        """从探针键返回位置与类型。"""
        pos,kind = key.split("_")
        return dict(core="核心",deep="深中",left="深左")[pos]+("单点" if kind=="pixel" else "高斯")
    lines.extend(["## 1　局部响应分解","",
                  "范数比及平方比均为无量纲小数。交叉项为 2⟨B,C⟩/‖A‖²，末三项之和应为 1。",""])
    rows=[]
    for name,m in data["models"].items():
        for key,r in m["local_split"].items():
            rows.append([name,probe_label(key),f'{r["closure"]:.3e}',*[f'{r[k]:.8g}' for k in
                ("norm_B_A","norm_C_A","squared_B_A","squared_C_A","cross_over_A2")]])
    table("网络|探针|相对闭合误差|‖B‖/‖A‖|‖C‖/‖A‖|平方 B/A|平方 C/A|交叉项",rows)
    lines.extend(["## 2　空间响应","",
        "能量、DC 和去 DC 条带均为 %。峰偏、过峰半宽为 m，≥ 表示触边。",""])
    spatial,leak,steps,bands = [],[],[],[]
    for name,group,local,results in view_rows(data):
        label = (name+" "+group).strip()
        for key,r in local["probes"].items():
            spatial.append([label,probe_label(key),*[f'{v*100:.5g}' for v in
                (*r["local_energy"].values(),r["dc"],r["stripe_no_dc"])],f'{r["offset_m"]:.2f}',
                *[("≥" if any(w["clipped"]) else "")+f'{w["hwhm_m"]:.2f}' for w in r["peak_width"].values()]])
        for kind in ("pixel","gauss"):
            row=local["probes"]["core_"+kind]["deep_leak"]
            leak.append([label,"单点" if kind=="pixel" else "高斯",*[f'{v:.6g}' for v in
                (row["peak_over_near100"],row["rms_over_near100"],local["deep_left_coupling"][kind])]])
        for rule in RULES:
            pair = results[rule]
            for loss in s.SOURCES:
                rec = pair[loss]
                a=rec["finite"]
                head=[label,rule,loss]
                steps.append(head+[f'{a["rms_m_s"]:.8f}'+("" if rec["calibration"]["fp32_ok"] else "*"),
                    f'{a["dc"]*100:.6g}',f'{pair["cross_demeaned"]:.5f}',f'{a["band_100_400"]*100:.4f}',
                    f'{a["cos_minus_g"]["sediment"]:.5f}',*[f'{a["cos_truth"][k]:+.5f}' for k in
                    ("sediment","core","deep","deep_left","deep_right")],f'{rec["finite_vs_tangent_cos"]:.6f}'])
                bands.append(head+[f"{v*100:.6g}" for v in (*a["dct"].values(),a["band_100_400"])])
    table("组|探针|100 m|200 m|400 m|DC|条带|峰偏|横半宽|垂半宽",spatial)
    lines.extend(["## 3　浅部向深层泄漏与深部横向耦合","","泄漏分母为输入点 100 m 内同类振幅统计量，耦合为归一化内积。",""])
    table("组|类型|泄漏峰比|泄漏 RMS 比|深中与深左耦合",leak)
    lines.extend(["## 4　首步分解","",
                  "同一单位学习率的切线场。均值均除以 A 的切线 RMS，B、C 的均值可相加。",""])
    rows=[]
    for name,m in data["models"].items():
        for rule,pair in m["tangent_split"].items():
            for loss,r in pair.items():
                rows.append([name,rule,loss,f'{r["closure"]:.3e}',*[f'{v:.7g}' for v in
                  (r["norm_B_A"],r["norm_C_A"],*r["mean_over_A_rms"].values())]])
    table("网络|规则|损失|相对闭合误差|‖B‖/‖A‖|‖C‖/‖A‖|A 均值|B 均值|C 均值",rows)
    lines.extend(["## 5　独立标定到 1 m/s 的有限步","",
                  "RMS 单位 m/s，星号标记 FP32 未达到 1e−5 绝对容差。跨损失余弦扣除各自沉积层均值。C_g 为全沉积层，C_t 按区域列出。",""])
    table("组|规则|损失|RMS|DC %|跨损失|100–400 %|C_g|C_t 全|核心|深层|深左|深右|线性度",steps)
    lines.extend(["## 6　DCT-II 径向能量","",
                  "单位为总能量百分比，波长 m。第一箱含 DC，末列为 200–400 与 100–200 两箱合计。",""])
    table("组|规则|损失|>800|400–800|200–400|100–200|50–100|<50|100–400",bands)
    lines.extend(["## 7　GD 等价性","","比较先更新 W 再计算 Wz 与直接更新激活前向量 a。",""])
    rows=[]
    for name,m in data["models"].items():
        for loss,r in m["gd_equivalence"].items():
            rows.append([name,loss,*[f'{r[k]:.7g}' for k in ("lr_W","lr_a","delta_a_relative_error",
                         "tangent_relative_error","finite_relative_error")],f'{r["finite_cos"]:.12f}'])
    table("网络|损失|η_W|η_a|Δa 相对误差|切线相对误差|物理步相对误差|物理步余弦",rows)
    with (folder/"s23c_tables.md").open("x") as f:
        f.write("\n".join(lines)+"\n")


def render(folder):
    """检查依赖后仅从保存场和 JSON 绘图及制表，不运行网络。"""
    data = json.loads((folder/"s23c_split.json").read_text())
    assert data["measure_code_sha256"]==measure_hash() and data["inputs"]==provenance()
    assert data["arrays_sha256"]==d.digest(folder/"s23c_split.npz")
    detail(data,folder)
    plot(data,folder)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("measure","render","all"),nargs="?",default="measure")
    parser.add_argument("--folder",default=".")
    args = parser.parse_args()
    folder = (OUT/args.folder).resolve()
    if not folder.is_relative_to(OUT):
        raise ValueError(folder)
    folder.mkdir(exist_ok=True)
    if args.stage!="render":
        if any((folder/file).exists() for file in ("s23c_split.json","s23c_split.npz")):
            raise FileExistsError("请用 --folder 指定本目录内新的复现目录")
        measure(folder)
    if args.stage!="measure":
        render(folder)
