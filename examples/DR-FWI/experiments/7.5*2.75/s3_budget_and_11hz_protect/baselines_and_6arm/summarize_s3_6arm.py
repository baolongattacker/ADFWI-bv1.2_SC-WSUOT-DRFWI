"""只读六组 S3 归档，统一 280 步预算、区域、DCT 和留出炮口径。"""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from s3a_common import HERE,S3,RESULTS,NAMES,ORDER,HOLD,BANDS,old,now,verify_old
from prepare_s3a_configs import sources
from s3_metrics import LAYERS,FAST
from summarize_formal import flatten,BAND_LABELS
from workflow.data_io import read_json,save_json,require,sha256

FIG = RESULTS/"figures"
LABELS = ["F0  L2 peak","F2  WS-dUOT base","V2ρ  + 11 Hz","F1  WS-L2","F5  budget","F5  + 11 Hz"]
COLORS = ["#364759","#0072b2","#bb4d87","#da8700","#00876b","#bc4124"]
STYLES = ["-","--","-.",":","--","-"]
MARKERS = ["o","s","D","^","v","P"]
STEPS = [80,140,200,280]
DCT = old.DCT
FILES = ["01_6arm_trajectories","02_6arm_final_velocity_residual","03_6arm_depth_fast_body",
         "04_6arm_dct_wavelength","05_6arm_holdout_three_bands","06_6arm_vertical_profiles"]


def collect(root,name,ctrl):
    """核对指纹与接受步，返回轨迹、每十步诊断、终模 [z,x] (m/s) 和四行阶段指标。"""
    out = root/"runs"/name
    path = out/"s3_eval.json"
    data = read_json(path)
    if root==S3:
        require(sha256(path)==ctrl["s3_eval_sha256"][name],"历史评测变化")
    require(read_json(out/"state.json")["state"]=="completed" and data["arm"]==name
            and data["controls_sha256"]==sha256(root/"controls.json")
            and sha256(out/"config.yaml")==ctrl["configs"][name]
            and data["updates"]==280 and [s["update"] for s in data["stages"]]==STEPS
            and [s["stage"] for s in data["stages"]]==[s[0] for s in old.PLAN],"归档不完整 "+name)
    metrics = out/"report/metrics.jsonl"
    diagnostics = out/"report/diagnostic_history.jsonl"
    final = out/"artifacts/final_model.npz"
    require(data["metrics_sha256"]==sha256(metrics) and data["diagnostics_sha256"]==sha256(diagnostics)
            and data["final_sha256"]==sha256(final),"结果指纹异常")
    rows = list(map(json.loads,metrics.read_text().splitlines()))
    diag = [r for r in map(json.loads,diagnostics.read_text().splitlines()) if r["update"]==0 or r["stage_step"]>0]
    require([r["update"] for r in rows]==list(range(1,281)) and [r["update"] for r in diag]==list(range(0,281,10))
            and all(not r["memory_fallback"] and r["water_max_delta_m_s"]==0 for r in rows),"轨迹异常")
    np.testing.assert_allclose(np.cumsum([r["rms_update_m_s"] for r in rows]),
                               [r["cumulative_update_rms_m_s"] for r in rows])
    records = []
    for entry in data["stages"]:
        model = out/"artifacts/stage_models"/(entry["stage"]+".npz")
        require(sha256(model)==entry["model_sha256"],"阶段模型变化")
        record = flatten(name,entry)
        record.update(entry["motion"])
        for group in ("depth","fast"):
            for key,values in entry[group].items():
                record.update({f"{group}_{key}_{k}":v for k,v in values.items()})
        records.append(record)
    with np.load(final) as f,np.load(model) as last:
        vp = f["vp"]
        np.testing.assert_array_equal(vp,last["vp"])
    return rows,diag,vp,records,data["ws_params"],sha256(path)


def finish(fig,i,handles=None):
    """统一图例，原子发布第 i 张 300 dpi 图。"""
    if handles is not None:
        fig.legend(handles=handles,labels=LABELS,loc="outside lower center",ncols=3,frameon=False)
    path = FIG/(FILES[i]+".png")
    temp = path.with_suffix(".tmp")
    fig.savefig(temp,format="png",dpi=300,bbox_inches="tight",pad_inches=.14)
    temp.replace(path)
    plt.close(fig)


def trajectories(groups):
    """逐步绘制沉积层和累计更新，其他指标沿用 10 步采样，单位 m/s。"""
    fig,axes = plt.subplots(3,2,figsize=(13,10),layout="constrained")
    titles = ["Sediment RMSE","Core RMSE","Deep RMSE","Deep right RMSE",
              "DCT RMSE  ·  wavelength > 400 m","Cumulative update RMS"]
    for i,(rows,diag,*_) in enumerate(groups):
        steps = np.arange(281)
        ticks = [r["update"] for r in diag]
        errors = [r["model_error"] for r in diag]
        series = [(steps,[errors[0]["regions"]["sediment"]["rmse_m_s"]]+
                         [r["model_error"]["sediment"]["updated_rmse_m_s"] for r in rows])]
        for key in ("core","deep","deep_right"):
            series.append((ticks,[e["regions"][key]["rmse_m_s"] for e in errors]))
        # 互斥正交 DCT 波段的 RMSE 用平方和开方合并。
        series.extend([(ticks,[np.linalg.norm([e["wavelength_rmse_m_s"][k] for k in DCT[:2]]) for e in errors]),
                       (steps,[0]+[r["cumulative_update_rms_m_s"] for r in rows])])
        for ax,(x,y) in zip(axes.flat,series,strict=True):
            ax.plot(x,y,color=COLORS[i],ls=STYLES[i],lw=1.65,marker=MARKERS[i],ms=4,
                    markevery=(i*5,40) if len(x)==281 else (i,6))
    for ax,title in zip(axes.flat,titles,strict=True):
        ax.set(title=title,xlim=(0,280),xticks=[0,40,80,110,140,170,200,240,280],ylabel="m/s",xlabel="Accepted update")
        for step in STEPS[:-1]:
            ax.axvline(step,color="#858b96",ls=":",lw=1)
        ax.grid(alpha=.18)
    fig.suptitle("Stage boundaries at 80, 140 and 200    |    Core, deep, deep right and DCT sampled every 10 updates")
    finish(fig,0,axes[0,0].lines[:6])


def models(groups,truth,start):
    """左半幅 Vp、右半幅估计减真值 (m/s)，按相同网格显示，两个独立水平色标。"""
    fields = [truth,start]+[g[2] for g in groups]
    fig,axes = plt.subplots(4,4,figsize=(20,10.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.046,right=.985,top=.929,bottom=.174,wspace=.095,hspace=.34)
    fig.text(.27,.97,"P-wave velocity",ha="center",fontsize=15,weight="bold")
    fig.text(.755,.97,"Residual relative to truth",ha="center",fontsize=15,weight="bold")
    for i,(label,vp) in enumerate(zip(["Truth","Initial model"]+LABELS,fields,strict=True)):
        ax,bx = axes[i//2,i%2],axes[i//2,2+i%2]
        opts = dict(extent=(-.00625,7.50625,2.75625,-.00625),aspect="equal",interpolation="nearest")
        a = ax.imshow(vp,vmin=1400,vmax=4800,cmap="viridis",**opts)
        b = bx.imshow(vp-truth,vmin=-800,vmax=800,cmap="RdBu_r",**opts)
        for panel in (ax,bx):
            panel.set_title(label,loc="left",fontsize=11,pad=4)
            panel.set_xticks([0,1.5,3,4.5,6,7.5])
            panel.set_yticks([0,1,2])
    for ax in axes[:,0]:
        ax.set_ylabel("Depth (km)")
    for ax in axes[-1]:
        ax.set_xlabel("Distance (km)")
    left = fig.add_axes([.08,.062,.36,.018])
    right = fig.add_axes([.56,.062,.36,.018])
    fig.colorbar(a,cax=left,orientation="horizontal",ticks=[1400,2000,2600,3200,3800,4400,4800],label="Vp (m/s)")
    fig.colorbar(b,cax=right,orientation="horizontal",ticks=np.arange(-800,801,200),
                 label="Vp − truth (m/s)",extend="both")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [axis.get_tightbbox(renderer) for axis in (left,right)]
    require(boxes[0].x1<boxes[1].x0 and max(b.y1 for b in boxes)<min(
            ax.get_tightbbox(renderer).y0 for ax in axes[-1]),"色标或标签重叠")
    finish(fig,1)


def bars(ax,groups,j,keys,labels,title,unit):
    """将阶段 j 的同单位指标按六组顺序绘制为零基线柱图。"""
    centers = np.arange(len(keys))
    for i,g in enumerate(groups):
        ax.bar(centers+(i-2.5)*.14,[g[3][j][k] for k in keys],width=.135,color=COLORS[i])
    ax.set_xticks(centers,labels)
    ax.set(title=title,ylabel=unit)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
    ax.axhline(0,color="#455468",lw=.7)


def comparisons(groups):
    """比较第 140 和 280 步的分层、高速体与波长，终模另比较留出失配。"""
    fig,axes = plt.subplots(2,2,figsize=(15,8),layout="constrained",sharey="col",
                            gridspec_kw={"width_ratios":[1.65,1]})
    for (ax,bx),j in zip(axes,[1,3]):
        title = f"Update {STEPS[j]}"
        bars(ax,groups,j,[f"depth_{k}_rmse_m_s" for k in LAYERS],LAYERS,title+"   ·   depth (m)","RMSE (m/s)")
        for k,key in enumerate(FAST):
            prefix = "fast_"+key+"_"
            for i,g in enumerate(groups):
                bx.scatter(k+(i-2.5)*.11,g[3][j][prefix+"mean_m_s"],color=COLORS[i],s=54,marker=MARKERS[i])
            for field,style in (("true_mean_m_s","-"),("initial_mean_m_s","--")):
                bx.hlines(groups[0][3][j][prefix+field],k-.4,k+.4,color="#252a32",ls=style,lw=1.3)
        bx.set_xticks([0,1],["All depths","z ≥ 2500 m"])
        bx.set(title=title+"   ·   truth (solid), initial (dashed)",ylabel="Mean Vp (m/s)")
        bx.grid(axis="y",alpha=.2)
    fig.suptitle("Depth and velocity recovery    |    Right fast body  x > 3750 m, true Vp ≥ 4000 m/s")
    finish(fig,2,axes[0,0].containers)
    fig,axes = plt.subplots(2,1,figsize=(11,7.5),sharey=True,layout="constrained")
    for ax,j in zip(axes,[1,3]):
        bars(ax,groups,j,[f"dct_{k}m_rmse_m_s" for k in DCT],DCT,
             f"Update {STEPS[j]}   ·   DCT-II wavelength (m)","RMSE (m/s)")
    finish(fig,3,axes[0].containers)
    fig,axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,key,title in zip(axes,["relative_l2","ws_duot"],["Relative L2","WS-dUOT sum (s²)"]):
        bars(ax,groups,3,[f"{b}_{key}" for b in BANDS],BAND_LABELS,title,title)
    fig.suptitle("Final models   |   8 held-out shots per band")
    finish(fig,4,axes[0].containers)


def profiles(groups,truth,start):
    """冻结 12.5 m 网格的三个位置，真模、初模和六组终模使用共同深度与速度轴。"""
    fig,axes = plt.subplots(1,3,figsize=(13,7.4),layout="constrained",sharex=True,sharey=True)
    z = np.arange(len(truth))*.0125
    for ax,x in zip(axes,[1.5,3.75,6.]):
        col = int(round(x/.0125))
        ax.plot(truth[:,col],z,color="black",lw=2.25,label="Truth")
        ax.plot(start[:,col],z,color="#878787",ls="--",lw=2,label="Initial")
        for i,g in enumerate(groups):
            ax.plot(g[2][:,col],z,ls=STYLES[i],color=COLORS[i],lw=1.45,label=LABELS[i],
                    marker=MARKERS[i],markevery=(i*4,24),ms=3)
        ax.set(title=f"x = {x:g} km",xlabel="Vp (m/s)",ylim=(2.75,0),xlim=(1400,4800))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Depth (km)")
    fig.legend(handles=axes[0].lines,loc="outside lower center",ncols=4,frameon=False)
    finish(fig,5)


def main():
    """检查六组归档和相同的留出定义，发布 24 行阶段表，其中六行是终模。"""
    ctrl = read_json(HERE/"controls.json")
    require(ctrl["passed"] and ctrl["sources"]==sources() and ctrl["bundle"]==verify_old()["bundle"]
            and ctrl["s3_controls_sha256"]==sha256(S3/"controls.json") and ctrl["order"]==ORDER,"来源漂移")
    with np.load(old.FROZEN/"models_and_geometry.npz") as f:
        truth,start = f["vp_true"],f["vp_start"]
    groups = [collect(HERE if n in NAMES else S3,n,ctrl) for n in ORDER]
    require(all(g[4]==groups[0][4] for g in groups),"留出 WS 参数不一致")
    records = [row for g in groups for row in g[3]]
    FIG.mkdir(exist_ok=True)
    trajectories(groups)
    models(groups,truth,start)
    comparisons(groups)
    profiles(groups,truth,start)
    path = RESULTS/"s3_6arm_summary.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)
    save_json(RESULTS/"s3_6arm_summary.json",dict(time=now(),controls_sha256=sha256(HERE/"controls.json"),
              order=ORDER,execution=ctrl["execution"],eval_sha256=dict(zip(ORDER,[g[5] for g in groups])),
              stage_boundaries=records,final=[r for r in records if r["final"]],csv_sha256=sha256(path),
              holdout_indices=HOLD,holdout_ws=ctrl["holdout_ws"],ws_params=groups[0][4],
              ws_reduction="sum over 1208 traces, s^2",depth_intervals="[low, high) except inclusive 2750 m",
              right_fast="x > 3750 m and true Vp >= 4000 m/s",bottom_right_fast="right_fast and z >= 2500 m",
              direction_cosine="last update vs pre-update remaining truth perturbation, sediment",
              net_direction_cosine="net displacement vs truth minus start, sediment",
              figures={k+".png":sha256(FIG/(k+".png")) for k in FILES}))
    print(now(),"24 stage rows, 6 final models, 6 figures")


if __name__=="__main__":
    main()
