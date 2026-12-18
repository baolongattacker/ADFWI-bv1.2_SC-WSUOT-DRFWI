"""四组完成后仅用归档统计并出图，不再调用传播器。"""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prepare_s3_configs import (HERE, S2, FROZEN, RESULTS, BANDS, HOLD, REFERENCES, NAMES, PLAN,
                                DCT, verify_bundle, now, sources)
from s3_metrics import measure, LAYERS, UPPER, FAST
from summarize_formal import flatten, BAND_LABELS
from workflow.data_io import read_json, save_json, require, sha256

FIG = RESULTS/"figures"
LABELS = ["S3 WS-L2","S3 F5 budget","S3 F5 + 11 Hz","S3 V2 ρ + 11 Hz","S2 F1","S2 F5"]
COLORS = ["#0072b2","#d55e00","#009e73","#8c50a4","#667580","#ada08a"]
STYLES = ["-","--","-","-.","--",":"]
STEPS = np.cumsum([s[2] for s in PLAN]).tolist()


def collect(out,name,ctrl,truth,start,reference):
    """校验每组文件及四个交接点，返回逐步轨迹、诊断、终模和同口径阶段指标。"""
    path = out/("formal_eval.json" if reference else "s3_eval.json")
    data = read_json(path)
    if reference:
        require(sha256(path)==ctrl["s2_eval_sha256"][name],"S2 评测漂移")
    else:
        require(data["metrics_sha256"]==sha256(out/"report/metrics.jsonl") and
                data["diagnostics_sha256"]==sha256(out/"report/diagnostic_history.jsonl"),"S3 日志漂移")
    digest = ctrl["s2_controls_sha256"] if reference else sha256(HERE/"controls.json")
    final = out/"artifacts/final_model.npz"
    require(data["controls_sha256"]==digest and data["arm"]==out.name and data["final_sha256"]==sha256(final)
            and [r["update"] for r in data["stages"]]==STEPS and
            [r["stage"] for r in data["stages"]]==[s[0] for s in PLAN],"评测不完整")
    rows = list(map(json.loads,(out/"report/metrics.jsonl").read_text().splitlines()))
    diag = list(map(json.loads,(out/"report/diagnostic_history.jsonl").read_text().splitlines()))
    diag = [r for r in diag if r["update"]==0 or r["stage_step"]>0]
    require([r["update"] for r in rows]==list(range(1,281)) and
            [r["update"] for r in diag]==list(range(0,281,10)),"轨迹缺步")
    np.testing.assert_allclose(np.cumsum([r["rms_update_m_s"] for r in rows]),
                               [r["cumulative_update_rms_m_s"] for r in rows])
    records = []
    for entry in data["stages"]:
        path = out/"artifacts/stage_models"/(entry["stage"]+".npz")
        require(sha256(path)==entry["model_sha256"],"阶段模型变化")
        with np.load(path) as f:
            vp = f["vp"]
            if reference:
                entry.update(measure(vp,start,truth,f["x"],f["z"],rows[entry["update"]-1]))
        record = flatten(name,entry)
        record.update(entry["motion"])
        for group in ("depth","fast"):
            for key,values in entry[group].items():
                record.update({f"{group}_{key}_{k}":v for k,v in values.items()})
        records.append(record)
    with np.load(final) as f:
        np.testing.assert_array_equal(vp,f["vp"])
    return rows,diag,vp,records,data["ws_params"]


def finish(fig,name,handles=None):
    """以统一组序及 300 dpi 发布单张 PNG。"""
    if handles is not None:
        fig.legend(handles=handles,labels=LABELS,loc="outside lower center",ncols=3,frameon=False)
    path = FIG/(name+".png")
    temp = path.with_suffix(".tmp")
    fig.savefig(temp,format="png",dpi=300,bbox_inches="tight",pad_inches=.12)
    temp.replace(path)
    plt.close(fig)


def trajectories(groups):
    """展示各组 280 步累计路径、净位移与不同尺度模型误差 (m/s)。"""
    fig,axes = plt.subplots(3,2,figsize=(13,10),layout="constrained")
    titles = ["Sediment RMSE","Cumulative update RMS","Deep RMSE  ·  z ≥ 2 km",
              "Net displacement RMS","Deep left RMSE","DCT RMSE  ·  wavelength > 400 m"]
    for i,(rows,diag,*_) in enumerate(groups):
        steps = np.arange(281)
        ticks = [r["update"] for r in diag]
        series = [
            (steps,[diag[0]["model_error"]["regions"]["sediment"]["rmse_m_s"]]+
             [r["model_error"]["sediment"]["updated_rmse_m_s"] for r in rows]),
            (steps,[0]+[r["cumulative_update_rms_m_s"] for r in rows]),
            (ticks,[r["model_error"]["regions"]["deep"]["rmse_m_s"] for r in diag]),
            (steps,[0]+[r["net_displacement_rms_m_s"] for r in rows]),
            (ticks,[r["model_error"]["regions"]["deep_left"]["rmse_m_s"] for r in diag]),
            (ticks,[np.linalg.norm([r["model_error"]["wavelength_rmse_m_s"][k] for k in DCT[:2]]) for r in diag])]
        for ax,(x,y) in zip(axes.flat,series,strict=True):
            ax.plot(x,y,color=COLORS[i],ls=STYLES[i],lw=1.7 if i<4 else 1.3)
    for ax,title in zip(axes.flat,titles,strict=True):
        ax.set(title=title,xlim=(0,280),xticks=[0,40,80,110,140,170,200,240,280],ylabel="m/s",xlabel="Accepted update")
        for step in STEPS[:-1]:
            ax.axvline(step,color="#949ca8",ls=":",lw=1)
        ax.grid(alpha=.18)
    fig.suptitle("Stage boundaries    1a  1–80     ·     1b  81–140     ·     11 Hz  141–200     ·     15 Hz  201–280")
    finish(fig,"01_multiscale_motion",axes[0,0].lines[:6])


def models(groups,truth,start):
    """速度与估计减真值残差沿用 S2 色限，距离和深度单位 km。"""
    fields = [truth,start]+[g[2] for g in groups]
    fig,axes = plt.subplots(4,4,figsize=(19,9),layout="constrained",sharex=True,sharey=True)
    for i,(label,vp) in enumerate(zip(["Truth","Start"]+LABELS,fields,strict=True)):
        ax,bx = axes[i%4,2*(i//4):2*(i//4)+2]
        opts = dict(extent=(-.00625,7.50625,2.75625,-.00625),aspect="equal",interpolation="nearest")
        a = ax.imshow(vp,vmin=1400,vmax=4800,cmap="viridis",**opts)
        b = bx.imshow(vp-truth,vmin=-800,vmax=800,cmap="RdBu_r",**opts)
        ax.set_title(label,loc="left")
        bx.set_title(label+" − truth",loc="left")
    fig.colorbar(a,ax=axes[:,::2].ravel().tolist(),location="bottom",label="Vp (m/s)",shrink=.75)
    fig.colorbar(b,ax=axes[:,1::2].ravel().tolist(),location="bottom",label="Residual (m/s)",extend="both",shrink=.75)
    fig.supxlabel("Distance (km)")
    fig.supylabel("Depth (km)")
    finish(fig,"02_final_velocity_residual")


def bars(ax,groups,j,keys,labels,title,unit):
    """按阶段索引和列名绘制各组相同量纲指标，柱基线为零。"""
    centers = np.arange(len(keys))
    for i,g in enumerate(groups):
        ax.bar(centers+(i-2.5)*.14,[g[3][j][k] for k in keys],width=.135,color=COLORS[i])
    ax.set_xticks(centers,labels)
    ax.set(title=title,ylabel=unit)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
    ax.axhline(0,color="#455468",lw=.7)


def comparisons(groups):
    """对比五层、合并层、高速体、六个正交 DCT 波段和三频带留出炮。"""
    fig,axes = plt.subplots(2,2,figsize=(15,8),layout="constrained",sharey="col",
                            gridspec_kw={"width_ratios":[1.8,1]})
    for (ax,bx),j in zip(axes,[1,3]):
        title = f"Update {STEPS[j]}"
        bars(ax,groups,j,[f"depth_{k}_rmse_m_s" for k in LAYERS+[UPPER]],LAYERS+[UPPER],
             title+"   ·   depth (m), last bin is pooled","RMSE (m/s)")
        bars(bx,groups,j,[f"fast_{k}_change_m_s" for k in FAST],["All depths","z ≥ 2500 m"],
             title+"   ·   right fast body","Mean Vp change from start (m/s)")
    fig.suptitle("Depth and velocity recovery    |    Fast body  x > 3750 m, true Vp ≥ 4000 m/s")
    finish(fig,"03_depth_fast_body",axes[0,0].containers)
    fig,axes = plt.subplots(3,1,figsize=(11,9),sharey=True,layout="constrained")
    for ax,j in zip(axes,[1,2,3]):
        bars(ax,groups,j,[f"dct_{k}m_rmse_m_s" for k in DCT],DCT,
             f"Update {STEPS[j]}   ·   DCT-II wavelength (m)","RMSE (m/s)")
    finish(fig,"04_dct_wavelength",axes[0].containers)
    fig,axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,key,title in zip(axes,["relative_l2","ws_duot"],["Relative L2","WS-dUOT sum (s²)"]):
        bars(ax,groups,3,[f"{b}_{key}" for b in BANDS],BAND_LABELS,title,title)
    fig.suptitle("Final models   |   8 held-out shots per band")
    finish(fig,"05_holdout",axes[0].containers)


def main():
    """核对全部来源和留出尺度，发布 24 行阶段表、终模表、成对差值及五张图。"""
    ctrl = read_json(HERE/"controls.json")
    require(ctrl["bundle"]==verify_bundle() and ctrl["sources"]==sources() and
            ctrl["s2_controls_sha256"]==sha256(S2/"controls.json"),"来源漂移")
    with np.load(FROZEN/"models_and_geometry.npz") as f:
        truth,start = f["vp_true"],f["vp_start"]
    groups = [collect(HERE/"runs"/n,n,ctrl,truth,start,False) for n in NAMES]
    groups.extend(collect(S2/"runs"/v,k,ctrl,truth,start,True) for k,v in REFERENCES.items())
    require(all(g[4]==groups[0][4] for g in groups),"留出 WS 参数不一致")
    records = [row for g in groups for row in g[3]]
    deltas = []
    for i,j in [(0,4),(1,5),(1,0),(2,1),(3,2)]:
        for a,b in zip(groups[i][3],groups[j][3],strict=True):
            diff = {k:v-b[k] for k,v in a.items() if type(v) is float and b[k] is not None}
            deltas.append(dict(arm=a["arm"],reference=b["arm"],update=a["update"],arm_minus_reference=diff))
    FIG.mkdir(exist_ok=True)
    trajectories(groups)
    models(groups,truth,start)
    comparisons(groups)
    path = RESULTS/"s3_summary.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)
    save_json(RESULTS/"s3_summary.json",dict(time=now(),controls_sha256=sha256(HERE/"controls.json"),
              stage_boundaries=records,final=[r for r in records if r["final"]],comparisons=deltas,
              holdout_indices=HOLD,holdout_ws=ctrl["holdout_ws"],ws_reduction="sum over 1208 traces, s^2",
              depth_intervals="[low, high) except inclusive 2750 m, 462.5-2500 pooled",
              right_fast="x > 3750 m and true Vp >= 4000 m/s",bottom_right_fast="right_fast and z >= 2500 m",
              direction_cosine="last update vs pre-update remaining truth perturbation, sediment",
              net_direction_cosine="net displacement vs truth minus start, sediment",
              figures={p.name:sha256(p) for p in FIG.glob("*.png")}))
    print(now(),"24 stage rows, 6 final models, 5 figures")


if __name__=="__main__":
    main()
