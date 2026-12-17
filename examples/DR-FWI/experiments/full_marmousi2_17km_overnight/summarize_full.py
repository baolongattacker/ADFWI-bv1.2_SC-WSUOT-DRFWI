"""双臂全部完成后按相同网格、坐标、色标和评价口径自动汇总。"""
import csv
import json
import numpy as np
from full_common import HERE, RESULTS, ARMS, PARTS, BANDS, HOLD, now
from full_metrics import inputs, measure
from workflow.data_io import save_json, read_json, require, sha256
import matplotlib.pyplot as plt

NAMES = ["L2 peak","WS-dUOT v2 + Hybrid"]
COLORS = ["#c55224","#14699d"]


def finish(fig,name):
    """输出 300 dpi PNG，布局由各独立轴和色标共同决定。"""
    fig.savefig(RESULTS/name,dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plots(traces,evals,truth,start,final):
    """输入细网 [z,x] 模型、每步轨迹及阶段报告，输出五幅共尺度对照图。"""
    fig,axes = plt.subplots(5,1,figsize=(11,11),sharex=True,layout="constrained")
    boundaries = np.cumsum(evals[0]["steps"])
    for j,(ax,key) in enumerate(zip(axes,["sediment","core","deep","long_rmse","path_rms"])):
        for i,rows in enumerate(traces):
            y = [r[key] if j>=3 else r["regions"][key]["rmse"] for r in rows]
            ax.plot([r["update"] for r in rows],y,color=COLORS[i],label=NAMES[i])
        for x in boundaries[:-1]:
            ax.axvline(x,ls=":",color=".35")
        ax.set_ylabel(["Sediment","Core","Deep",">400 m","Cumulative step"][j]+"\n(m/s)")
        ax.grid(alpha=.16)
    axes[0].legend(ncol=2)
    axes[0].set_title("Model RMSE and cumulative RMS update on the 12.5 m grid")
    axes[-1].set_xlabel("Accepted updates")
    finish(fig,"01_full_trajectories.png")

    models = [truth,start,*final]
    residuals = [m-truth for m in models[1:]]
    vmin,vmax = min(float(m.min()) for m in models),max(float(m.max()) for m in models)
    limit = max(float(abs(m).max()) for m in residuals)
    fig = plt.figure(figsize=(19,10),layout="constrained")
    gs = fig.add_gridspec(5,2,height_ratios=[1,1,1,1,.12])
    for col,group in enumerate((models,residuals)):
        for k,m in enumerate(group):
            row = k+col
            ax = fig.add_subplot(gs[row,col])
            im = ax.imshow(m,extent=(-.00625,17.00625,3.50625,-.00625),interpolation="nearest",
                cmap="RdBu_r" if col else "viridis",vmin=-limit if col else vmin,vmax=limit if col else vmax)
            ax.set_title(["Truth","Linear initial",*NAMES][row]+(" minus truth" if col else ""),loc="left")
            ax.set_ylabel("Depth (km)")
            if row==3:
                ax.set_xlabel("Distance (km)")
            else:
                ax.tick_params(labelbottom=False)
        fig.colorbar(im,cax=fig.add_subplot(gs[4,col]),orientation="horizontal",
                     label=["Vp (m/s)","Signed residual (m/s)"][col])
    header = fig.add_subplot(gs[0,1])
    header.axis("off")
    header.text(.02,.62,"Marmousi-2   /   17 km × 3.5 km",fontsize=22)
    header.text(.02,.32,"Fixed true density   •   72 training shots   •   12 holdout shots",fontsize=14)
    finish(fig,"02_full_velocity_and_residual.png")

    fig,axes = plt.subplots(1,4,figsize=(15,7),sharey=True,sharex=True,layout="constrained")
    for ax,x in zip(axes,[3.,6.5,10.5,14.]):
        for m,label,color in zip(models,["Truth","Initial",*NAMES],["black","gray",*COLORS]):
            ax.plot(m[:,round(x*80)],np.arange(281)*.0125,label=label,color=color,lw=1.25)
        ax.set_title(f"x = {x:g} km")
        ax.set_xlabel("Vp (m/s)")
        ax.grid(alpha=.2)
    axes[0].set_ylim(3.5,0)
    axes[0].set_ylabel("Depth (km)")
    axes[0].legend(fontsize=8)
    finish(fig,"03_full_vertical_profiles.png")

    fig,axes = plt.subplots(2,1,figsize=(11,7),layout="constrained")
    for ax,key,title in zip(axes,["depth","dct"],["Depth (km)","DCT-II wavelength (m)"]):
        for i,e in enumerate([evals[0]["initial"],*[a["stages"][-1] for a in evals]]):
            data = e[key]
            ax.bar(np.arange(6)+(i-1)*.26,[v["rmse"] if key=="depth" else v for v in data.values()],
                   width=.25,color=["#999999",*COLORS][i],label=["Initial",*NAMES][i])
        ax.set_xticks(np.arange(6),list(data))
        ax.set_xlabel(title)
        ax.set_ylabel("RMSE (m/s)")
        ax.legend()
    finish(fig,"04_full_depth_and_dct.png")

    fig,axes = plt.subplots(3,2,figsize=(14,9),layout="constrained")
    for row,band in enumerate(BANDS):
        for ax,key in zip(axes[row],["relative_l2","ws_duot"]):
            for i,e in enumerate(evals):
                val = e["stages"][-1]["holdout"][band]
                ax.plot(HOLD,[s[key] for s in val["per_shot"]],"o-",color=COLORS[i],
                        label=f'{NAMES[i]}  ({val[key]:.4g} pooled)')
            ax.set_xticks(HOLD)
            ax.set_title(f'{BANDS[band][1]:g} Hz   '+("Relative L2" if key=="relative_l2" else "WS-dUOT (s²)"))
            ax.legend(fontsize=8)
            if row==2:
                ax.set_xlabel("Shot index (zero based)")
    finish(fig,"05_full_holdout_12shots.png")


def main():
    """校验双臂终模与完整轨迹并展开模型、频谱和留出炮统计到 CSV 与 JSON。"""
    truth,start,_ = inputs()
    evals,traces,final,rows = [],[],[],[]
    for arm in ARMS:
        folder = HERE/"runs"/arm
        e = read_json(folder/"full_eval.json")
        path = folder/"trajectory.jsonl"
        require(e["arm"]==arm and sha256(path)==e["trajectory_sha256"],"评测轨迹指纹不符")
        trace = [json.loads(s) for s in path.read_text().splitlines()]
        require(len(trace)==sum(e["steps"])+1 and len(e["stages"])==4,"评测未完成")
        traces.append(trace)
        evals.append(e)
        with np.load(folder/PARTS[1]/"artifacts/final_model.npz") as data:
            final.append(data["vp"])
        require(measure(final[-1],truth,start)["regions"]==trace[-1]["regions"],"终模统计不符")
        for s in [e["initial"],*e["stages"]]:
            row = dict(arm=arm,stage=s["stage"],update=s["update"],path_rms=s["path_rms"],
                       net_rms=s["net_rms"],long_rmse=s["long_rmse"],parseval_m2_s2=s["parseval_m2_s2"])
            for key in ("regions","depth"):
                for region,stat in s[key].items():
                    row.update({f"{key}_{region}_{metric}":value for metric,value in stat.items()})
            row.update({"dct_"+k:v for k,v in s["dct"].items()})
            for band,v in s.get("holdout",{}).items():
                for metric in ("relative_l2","ws_duot"):
                    row[f"{band}_{metric}"] = v[metric]
                    for shot in v["per_shot"]:
                        row[f'{band}_{metric}_{shot["index_0based"]}'] = shot[metric]
            rows.append(row)
    require(evals[0]["steps"]==evals[1]["steps"],"两组步数不同")
    with (RESULTS/"full_summary.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    plots(traces,evals,truth,start,final)
    save_json(RESULTS/"full_summary.json",dict(arms=evals,completed=now()))


if __name__=="__main__":
    main()
