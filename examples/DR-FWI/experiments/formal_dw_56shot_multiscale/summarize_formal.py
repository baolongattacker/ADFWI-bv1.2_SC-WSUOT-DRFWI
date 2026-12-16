"""汇总六组完整实验。只读已发布的模型及诊断，无新增正演。"""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from formal_common import HERE, FROZEN, RESULTS, BANDS, HOLD, verify_bundle, now
from prepare_formal_configs import NAMES, PLAN, DCT
from workflow.data_io import read_json, save_json, require, sha256

FIG = RESULTS/"figures"
LABELS = ["F0  L2 peak","F1  WS-L2 matched","F2  WS-dUOT base","F3  WS-dUOT v2",
          "F4  Hybrid base","F5  Hybrid delayed"]
COLORS = ["#445367","#d78411","#0072b2","#009e73","#aa5ea0","#c63b32"]
STYLES = ["-","--","-","--","-","-."]
STEPS = np.cumsum([s[2] for s in PLAN]).tolist()
BAND_LABELS = ["2.5–8.5 Hz","2.5–11 Hz","2.5–15 Hz"]
REGIONS = ["sediment","core","deep","deep_left","deep_right","deep_corners"]


def flatten(name,row):
    """将阶段评测转成一行，列名包含区域、单位、频带和从零计数的炮索引。"""
    record = dict(arm=name,stage=row["stage"],update=row["update"],final=row["update"]==280,
                  first_rms_m_s=row["first_rms_m_s"])
    err = row["model_error"]
    for region in REGIONS:
        for metric in ("rmse_m_s","bias_m_s"):
            record[f"{region}_{metric}"] = err["regions"][region][metric]
    for k,v in {**err["wavelength_rmse_m_s"],**row["combined_rmse_m_s"]}.items():
        record[f"dct_{k}m_rmse_m_s"] = v
    for key in BANDS:
        h = row["holdout"][key]
        require([s["index_0based"] for s in h["per_shot"]]==HOLD,"留出炮索引变化")
        for metric in ("relative_l2","ws_duot"):
            record[f"{key}_{metric}"] = h[metric]
            for s in h["per_shot"]:
                record[f'{key}_idx{s["index_0based"]}_{metric}'] = s[metric]
    return record


def finish(fig,name,legend=None):
    """以 300 dpi 原子发布 PNG，六组统一颜色和图例。"""
    if legend is not None:
        fig.legend(handles=legend,loc="outside lower center",ncols=3,frameon=False,fontsize=9)
    path = FIG/(name+".png")
    temp = FIG/(name+".tmp")
    fig.savefig(temp,format="png",dpi=300,bbox_inches="tight",pad_inches=.12)
    temp.replace(path)
    plt.close(fig)


def plot_trajectories(histories,diagnostics):
    """画逐步沉积层 RMSE、净位移及每 10 步深层和长波误差，单位 m/s。"""
    fig,axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    titles = ["Sediment RMSE","RMS displacement from start","Deep RMSE  ·  z ≥ 2 km","Wavelength >400 m RMSE"]
    for i,(rows,diag) in enumerate(zip(histories,diagnostics,strict=True)):
        style = dict(color=COLORS[i],ls=STYLES[i],label=LABELS[i],lw=1.6)
        x = [0]+[r["update"] for r in rows]
        axes[0,0].plot(x,[rows[0]["model_error"]["sediment"]["initial_rmse_m_s"]]+[
            r["model_error"]["sediment"]["updated_rmse_m_s"] for r in rows],**style)
        axes[0,1].plot(x,[0]+[r["net_displacement_rms_m_s"] for r in rows],**style)
        ticks = [r["update"] for r in diag]
        axes[1,0].plot(ticks,[r["model_error"]["regions"]["deep"]["rmse_m_s"] for r in diag],**style)
        axes[1,1].plot(ticks,[np.linalg.norm([r["model_error"]["wavelength_rmse_m_s"][k] for k in DCT[:2]])
                               for r in diag],**style)
    for ax,title in zip(axes.flat,titles):
        ax.set(title=title,xlim=(0,280),xticks=[0,40,80,110,140,170,200,240,280],ylabel="m/s",xlabel="Accepted update")
        for step in STEPS[:-1]:
            ax.axvline(step,color="#949ca8",ls=":",lw=1)
        ax.grid(alpha=.18)
    fig.suptitle("Model evolution   |   1a  1–80     ·     1b  81–140     ·     11 Hz  141–200     ·     15 Hz  201–280")
    finish(fig,"01_multiscale_trajectories",axes[0,0].lines[:6])


def plot_models(truth,start,models):
    """统一速度和有符号残差色标，距离 km，剖面采样落在指定网格列。"""
    for error in (False,True):
        fields = [vp-truth for vp in models] if error else [truth,start,*models]
        labels = LABELS if error else ["True velocity","Linear start",*LABELS]
        lo,hi,cmap = (-800,800,"RdBu_r") if error else (1400,4800,"viridis")
        fig,axes = plt.subplots(len(fields)//2,2,figsize=(13,2.85*(len(fields)//2)),layout="constrained",
                                sharex=True,sharey=True)
        for ax,field,label in zip(axes.flat,fields,labels,strict=True):
            img = ax.imshow(field,extent=(-.00625,7.50625,2.75625,-.00625),aspect="equal",
                            interpolation="nearest",vmin=lo,vmax=hi,cmap=cmap)
            ax.set_title(label,loc="left",fontsize=10)
        fig.supxlabel("Distance (km)")
        fig.supylabel("Depth (km)")
        fig.colorbar(img,ax=axes.ravel().tolist(),shrink=.75,extend="both" if error else "neither",
                     label="Final − true Vp (m/s)" if error else "Vp (m/s)")
        finish(fig,"03_final_error_maps" if error else "02_final_velocity_models")
    fig,axes = plt.subplots(1,3,figsize=(12,7),layout="constrained",sharey=True,sharex=True)
    z = np.arange(truth.shape[0])*.0125
    for ax,ix in zip(axes,[120,300,480]):
        ax.plot(truth[:,ix],z,color="black",lw=1.8,label="Truth")
        ax.plot(start[:,ix],z,color="#888888",ls=":",lw=1.8,label="Start")
        for i,v in enumerate(models):
            ax.plot(v[:,ix],z,color=COLORS[i],ls=STYLES[i],lw=1.2,label=LABELS[i])
        ax.set(xlim=(1400,4800),ylim=(2.75,0),xlabel="Vp (m/s)",title=f"x = {ix*.0125:g} km")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Depth (km)")
    finish(fig,"04_vertical_profiles",axes[0].lines)


def bars(ax,data,labels):
    """绘制组内六柱，纵轴从零开始。"""
    centers = np.arange(len(labels))
    for i,series in enumerate(data):
        ax.bar(centers+(i-2.5)*.14,series,width=.135,color=COLORS[i],label=LABELS[i])
    ax.set_xticks(centers,labels)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
    ax.yaxis.set_major_locator(MaxNLocator(6))


def plot_bars(tables):
    """按同一尺度比较低频末及终模波长误差，并展示终模三档留出指标。"""
    fig,axes = plt.subplots(2,1,figsize=(11,7),sharey=True,layout="constrained")
    for ax,j in zip(axes,[1,3]):
        bars(ax,[[r[j]["model_error"]["wavelength_rmse_m_s"][k] for k in DCT] for r in tables],DCT)
        ax.set(title=["","End of 1b   ·   update 140","","Final   ·   update 280"][j],ylabel="RMSE (m/s)")
    axes[-1].set_xlabel("DCT-II wavelength (m)")
    finish(fig,"05_dct_wavelength_bars",axes[0].containers)
    fig,axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,key,title in zip(axes,["relative_l2","ws_duot"],["Relative L2","WS-dUOT sum (s²)"]):
        bars(ax,[[r[-1]["holdout"][b][key] for b in BANDS] for r in tables],BAND_LABELS)
        ax.set_ylabel(title)
    fig.suptitle("Final models   |   8 held-out shots per band")
    finish(fig,"06_holdout_three_bands",axes[0].containers)


def main():
    """只汇总通过来源和完整性校验的六组，输出 24 行阶段表和六行终模主表。"""
    ctrl = read_json(HERE/"controls.json")
    require(verify_bundle()==ctrl["bundle"],"冻结输入漂移")
    digest = sha256(HERE/"controls.json")
    models,histories,diagnostics,tables,records = [],[],[],[],[]
    with np.load(FROZEN/"models_and_geometry.npz") as m:
        truth,start = m["vp_true"],m["vp_start"]
    for name in NAMES:
        out = HERE/"runs"/name
        data = read_json(out/"formal_eval.json")
        final = out/"artifacts/final_model.npz"
        require(data["controls_sha256"]==digest and data["arm"]==name and data["final_sha256"]==sha256(final)
                and [r["update"] for r in data["stages"]]==STEPS and
                [r["stage"] for r in data["stages"]]==[s[0] for s in PLAN],"评测结果不完整")
        with np.load(final) as values:
            models.append(values["vp"])
        rows = list(map(json.loads,(out/"report/metrics.jsonl").read_text().splitlines()))
        require([r["update"] for r in rows]==list(range(1,281)),"训练轨迹缺步")
        histories.append(rows)
        diag = list(map(json.loads,(out/"report/diagnostic_history.jsonl").read_text().splitlines()))
        diagnostics.append([r for r in diag if r["update"]==0 or r["stage_step"]>0])
        tables.append(data["stages"])
        records.extend(flatten(name,r) for r in data["stages"])
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"medium","axes.titlepad":7})
    plot_trajectories(histories,diagnostics)
    plot_models(truth,start,models)
    plot_bars(tables)
    path = RESULTS/"formal_summary.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)
    save_json(RESULTS/"formal_summary.json",dict(time=now(),controls_sha256=digest,stage_boundaries=records,
              final=[r for r in records if r["final"]],holdout_indices=HOLD,holdout_ws=ctrl["holdout_ws"],
              ws_reduction="sum over 1208 traces, s^2",figures={p.name:sha256(p) for p in FIG.glob("*.png")}))
    print(now(),"24 stage rows, 6 final models, 6 figures")


if __name__=="__main__":
    main()
