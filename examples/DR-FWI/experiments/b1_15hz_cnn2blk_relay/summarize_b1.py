"""步 200 和三个步 280 终点的同口径汇总，不重新反演或传播历史模型。"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from prepare_b1_configs import (HERE, GRID, FROZEN, NAMES, START, END, RESULTS, HOLD,
                                BANDS, old, fingerprints)
from run_b1_arm import motion, step_stats
from workflow.data_io import read_json, save_json, sha256, require

LABELS = ["Start 200","Grid","SmoothGrid","CNN_2blk B"]
COLORS = ["#98a6b8","#37598b","#008674","#c75120"]
NOTE = "Grid uses gradient smoothing (z, x) = (0.8, 1.2) cells. Both B1 arms use none."
FILES = ["01_b1_trajectories.png","02_b1_dct_short_wavelength.png",
         "03_b1_velocity_and_delta.png","04_b1_cnn_health_and_holdout.png"]


def diagnostics(folder):
    """只取 15 Hz 阶段 0 至 80 步的原始诊断，避免混入步 200 的 11 Hz 留出值。"""
    with (folder/"report/diagnostic_history.jsonl").open() as file:
        rows = [r for r in map(json.loads,file) if r["stage"]=="stage_3_15hz"]
    require([r["stage_step"] for r in rows]==list(range(0,81,10)),"诊断步不完整")
    return [dict(update=200+r["stage_step"],holdout=r["holdout_relative_l2"],
                 **{k:r["model_error"]["regions"][k]["rmse_m_s"] for k in ("sediment","core","deep")},
                 **r["model_error"]["wavelength_rmse_m_s"]) for r in rows]


def grid_steps():
    """Grid 逐步平均更新取沉积域偏差一阶差分，RMS (m/s) 来自当步日志。"""
    with (GRID/"report/metrics.jsonl").open() as f:
        rows = [r for r in map(json.loads,f) if r["stage"]=="stage_3_15hz"]
    require([r["update"] for r in rows]==list(range(201,281)),"Grid 步记录不全")
    previous = rows[0]["model_error"]["sediment"]["initial_bias_m_s"]
    steps = []
    for row in rows:
        bias = row["model_error"]["sediment"]["updated_bias_m_s"]
        steps.append(step_stats(row,bias-previous))
        previous = bias
    return steps


def flatten(entry):
    """把区域、分层、波长、净位移、留出及步级统计展开为一行可差分数值。"""
    err = entry["model_error"]
    row = {}
    for group,items in (("region",err["regions"]),("depth",entry["depth"]),("fast",entry["fast"]),
                        ("net",entry["net"]),("holdout",entry["holdout"])):
        for key,values in items.items():
            for metric,value in values.items():
                if metric not in ("per_shot","nodes"):
                    row[f"{group}_{key}_{metric}"] = value
    row.update({f"dct_{k}_m_s":v for k,v in err["wavelength_rmse_m_s"].items()})
    steps = entry["steps"]
    row.update(retries=sum(s["retries"] for s in steps) if steps else None,
               mean_dc_fraction=float(np.mean([s["dc_fraction"] for s in steps])) if steps else None,
               sum_step_rms_m_s=sum(s["rms_m_s"] for s in steps) if steps else None)
    return row


def table(entries):
    """生成步 200 和三方步 280 数值表，差值统一为当前值减 Grid 终点值。"""
    values = [flatten(e) for e in entries]
    grid = values[1]
    return [dict(model=label,step=step,**row,**{
        "minus_grid_"+k:(v-grid[k] if v is not None and grid[k] is not None else None)
        for k,v in row.items()}) for label,step,row in zip(LABELS,[200,280,280,280],values,strict=True)]


def figures(dest,entries,models,truth,curves):
    """输入四个 [z,x] 速度模型 (m/s) 及真实诊断，输出统一物理坐标和分行共用色标的四幅图。"""
    dest.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","axes.grid":True,"axes.axisbelow":True,"grid.alpha":.18})
    def finish(fig,index,title):
        """输出带控制量注记的高分辨率 PNG 并释放图形。"""
        fig.suptitle(title+"\n"+NOTE,fontsize=12)
        fig.savefig(dest/FILES[index],dpi=210,bbox_inches="tight")
        plt.close(fig)

    fig,axs = plt.subplots(2,3,figsize=(14,7),layout="constrained")
    for ax,key in zip(axs.flat,["sediment","core","deep","50–100","<50","holdout"],strict=True):
        for i,curve in enumerate(curves,1):
            ax.plot([p["update"] for p in curve],[p[key] for p in curve],color=COLORS[i],
                    marker=["o","s","^"][i-1],ms=4,label=LABELS[i])
        ax.set_title({"holdout":"15 Hz holdout (8 shots)","50–100":"DCT 50–100 m",
                      "<50":"DCT <50 m"}.get(key,key.capitalize()))
        ax.set(xlabel="Global update",ylabel="Relative L2" if key=="holdout" else "RMSE (m/s)")
    axs[0,0].legend()
    finish(fig,0,"15 Hz refinement   |   Diagnostics every 10 accepted updates")

    def bars(ax,values,labels,first):
        """按列分组展示给定物理量，所有组固定配色。"""
        x = np.arange(len(labels))
        width = .8/len(values)
        for i,val in enumerate(values):
            ax.bar(x+(i-(len(values)-1)/2)*width,val,width,color=COLORS[first+i],label=LABELS[first+i])
        ax.set_xticks(x,labels)
        ax.axhline(0,color="0.35",lw=.8)
        ax.legend(fontsize=9,ncol=2)

    w = np.array([[e["model_error"]["wavelength_rmse_m_s"][k] for k in old.DCT] for e in entries])
    fig,axs = plt.subplots(1,2,figsize=(14,5.2),layout="constrained",width_ratios=[1.45,1])
    bars(axs[0],w,old.DCT,0)
    bars(axs[1],w[1:,3:]-w[0,3:],old.DCT[3:],1)
    axs[0].set(title="Orthogonal DCT-II",ylabel="RMSE (m/s)",xlabel="Wavelength (m)")
    axs[1].set(title="Short waves   |   positive = worse",ylabel="RMSE change since 200 (m/s)",
               xlabel="Wavelength (m)")
    for ax in axs:
        ax.margins(y=.24)
    finish(fig,1,"Sediment velocity error   |   12.5 m sampling")

    fig,axs = plt.subplots(3,3,figsize=(16,7.5),layout="constrained")
    for j,ref in enumerate([None,truth,models[0]]):
        images = np.stack(models[1:])
        if ref is not None:
            images = images-ref
        peak = float(abs(images).max())
        lo,hi = (1400.,4800.) if j==0 else (-peak,peak)
        for i,field in enumerate(images):
            ax = axs[j,i]
            ax.grid(False)
            image = ax.imshow(field,extent=(-.00625,7.50625,2.75625,-.00625),interpolation="nearest",
                              vmin=lo,vmax=hi,cmap="viridis" if j==0 else "RdBu_r",aspect="equal")
            if i==0:
                ax.set_ylabel("Depth (km)")
            if j==0:
                ax.set_title(LABELS[i+1])
            if j==2:
                ax.set_xlabel("Distance (km)")
        bar = fig.colorbar(image,ax=axs[j,:].tolist(),shrink=.84,pad=.015,aspect=18)
        bar.set_label(["Vp 280","280 − truth","280 − 200"][j]+" (m/s)")
    finish(fig,2,"Final velocity, residual and stage update   |   One shared scale per row")

    fig,axs = plt.subplots(2,3,figsize=(15,7.6),layout="constrained")
    for ax,key,title,scale in zip(axs.flat,["dc_fraction","rms_m_s","direction_cosine","retries"],
                                   ["DC energy (%)","Step RMS (m/s)","Cosine to remaining truth","Guard retries"],
                                   [100,1,1,1]):
        for i,e in enumerate(entries[1:],1):
            ax.plot([p["update"] for p in e["steps"]],[p[key]*scale for p in e["steps"]],
                    lw=1.6,label=LABELS[i],color=COLORS[i])
        ax.set(title=title,xlabel="Global update")
    axs[0,0].legend()
    for ax,metric,title in zip(axs[1,1:],["relative_l2","ws_duot"],["Relative L2","WS-dUOT sum (s²)"],strict=True):
        bars(ax,[[e["holdout"][key][metric] for key in BANDS] for e in entries],["8.5","11","15"],0)
        ax.set(title="8-shot holdout   |   "+title,xlabel="Upper frequency (Hz)")
        ax.margins(y=.3)
    finish(fig,3,"Accepted-step diagnostics and independent holdout")


def summarize():
    """验证归档及新增评测，写入表、来源、原始诊断与相对 Grid 和共同起点的变化。"""
    ctrl = read_json(HERE/"controls.json")
    require(ctrl["sources"]==fingerprints(),"冻结来源漂移")
    grid = read_json(GRID/"s3_eval.json")
    entries = grid["stages"][-2:]
    entries[0]["steps"],entries[1]["steps"] = [],grid_steps()
    curves = [diagnostics(GRID)]
    with np.load(FROZEN/"models_and_geometry.npz") as f:
        truth,linear = f["vp_true"],f["vp_start"]
    models = []
    for path,e in zip([START,END],entries,strict=True):
        with np.load(path) as model:
            vp = model["vp"]
        models.append(vp)
        e["net"] = dict(from_200=motion(vp,models[0],truth),from_linear=motion(vp,linear,truth))
    for name in reversed(NAMES):
        out = HERE/"runs"/name
        e = read_json(out/"b1_eval.json")
        path = out/"artifacts/final_model.npz"
        require(e["arm"]==name and e["updates"]==80 and e["controls_sha256"]==sha256(HERE/"controls.json")
                and sha256(path)==e["final_sha256"] and e["ws_params"]==grid["ws_params"],"终模或评测口径异常")
        with np.load(path) as model:
            models.append(model["vp"])
        entries.append(e)
        curves.append(diagnostics(out))
    for curve,e in zip(curves,entries[1:],strict=True):
        require(len(e["steps"])==80 and all([s["index_0based"] for s in h["per_shot"]]==HOLD
                for h in e["holdout"].values()),"步数或留出炮异常")
        np.testing.assert_allclose([curve[0]["holdout"],curve[-1]["holdout"]],
            [v["holdout"]["band_15"]["relative_l2"] for v in (entries[0],e)],rtol=1e-5)
    rows = table(entries)
    for row in rows:
        for key in old.DCT:
            col = "dct_"+key+"_m_s"
            row["minus_start_"+col] = row[col]-rows[0][col]
    figures(RESULTS/"figures",entries,models,truth,curves)
    with (RESULTS/"b1_summary.csv").open("x",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(RESULTS/"b1_summary.json",dict(table=rows,models=dict(zip(LABELS,entries)),
              trajectories=dict(zip(LABELS[1:],curves)),figures=FILES,controls_sha256=sha256(HERE/"controls.json"),
              differences=ctrl["differences"],execution=ctrl["execution"],matching=ctrl["matching"],
              note=NOTE,dc="mean(delta Vp)^2 / RMS(delta Vp)^2. Grid mean from consecutive sediment biases.",
              net_cosine="cos(Vp - reference, truth - reference) in sediment. Undefined for zero displacement.",
              right_fast="x > 3750 m and true Vp >= 4000 m/s. Bottom also requires z >= 2500 m.",
              ws_params=grid["ws_params"]))
    print("B1 summary complete",RESULTS)


if __name__=="__main__":
    summarize()
