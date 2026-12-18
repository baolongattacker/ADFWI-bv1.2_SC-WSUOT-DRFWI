"""只读汇总已完成的 S1b-2 全七组同频带 20 步结果，未完成组不插值。"""
import csv
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prepare_configs import HERE,FROZEN,NAMES,REGIONS,BANDS,DCT,STEPS,SHOTS

RESULTS = HERE/"results"
FIG = RESULTS/"figures"
LABELS = ["A0  L2 peak","A1  WS-L2","A2  WS base","A3  WS low","A4  WS per-band",
          "A5  Hybrid base","A6  Hybrid delayed"]
COLORS = ["#344458","#bb7924","#2264a1","#00856b","#ba3255","#7861b3","#008cae"]


def digest(path):
    """计算输入文件 SHA-256。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flatten(name,ev):
    """展开终步指标，误差 m/s，留出相对 L2 无量纲，变化均为终值减初值。"""
    row = dict(arm=name,**ev["stats"])
    def values(pt):
        """从同一步提取区域、频谱和双带整体、逐炮值。"""
        e = pt["model_error"]
        d = {k+"_rmse_m_s":e["regions"][k]["rmse_m_s"] for k in REGIONS}
        d.update({"dct_"+k+"_rmse_m_s":e["wavelength_rmse_m_s"][k] for k in DCT})
        d["dct_gt200_rmse_m_s"] = pt["long_gt200_rmse_m_s"]
        for band in BANDS:
            h = pt["holdout"][band]
            d[band+"_relative_l2"] = h["relative_l2"]
            for s in SHOTS:
                d[f"{band}_shot{s}_relative_l2"] = h["per_shot"][str(s)]
        return d
    init = values(ev["trajectory"][0])
    for k,v in values(ev["final"]).items():
        row[k] = v
        row["delta_"+k] = v-init[k]
    return row


def save(fig,name):
    """原子导出 200 dpi PNG，统一图例与量纲。"""
    tmp = FIG/(name+".tmp")
    fig.savefig(tmp,format="png",dpi=200,bbox_inches="tight")
    tmp.replace(FIG/(name+".png"))
    plt.close(fig)


def plots(series,delta):
    """七组固定次序，输入逐步指标及 V20−V0 [组,z,x] m/s，输出四图。"""
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.titleweight":"bold","axes.spines.top":False,
                         "axes.spines.right":False,"legend.frameon":False})
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
    for ax,k in zip(axes.flat,["sediment","core","deep","deep_right","band_8p5","shot27"]):
        for i,n in enumerate(NAMES):
            vals = []
            for p in series[n]:
                if k in REGIONS:
                    vals.append(p["model_error"]["regions"][k]["rmse_m_s"])
                else:
                    vals.append(p["holdout"]["band_8p5"]["relative_l2" if k=="band_8p5" else "shot_27"])
            ax.plot(STEPS,vals,marker="o",ms=4,lw=1.8,label=LABELS[i],color=COLORS[i])
        title = {"band_8p5":"Holdout 25–28  |  2.5–8.5 Hz","shot27":"Shot 27  |  2.5–8.5 Hz"}.get(k,k.replace("_"," ").title())
        ax.set(title=title,xlabel="Accepted update",ylabel="RMSE (m/s)" if k in REGIONS else "Relative L2",xticks=STEPS)
        ax.grid(alpha=.2)
        ax.ticklabel_format(axis="y",useOffset=False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=4,loc="outside upper center")
    save(fig,"01_trajectories")

    fig,ax = plt.subplots(figsize=(14,6),layout="constrained")
    xx = np.arange(len(DCT))
    for i,n in enumerate(NAMES):
        data = series[n][-1]["model_error"]["wavelength_rmse_m_s"]
        ax.bar(xx+(i-3)*.117,[data[k] for k in DCT],.112,color=COLORS[i],label=LABELS[i])
    ax.set_xticks(xx,DCT)
    ax.set(xlabel="DCT-II wavelength (m)",ylabel="RMSE (m/s)",title="Sediment velocity error by wavelength  |  update 20")
    ax.grid(axis="y",alpha=.2)
    fig.legend(*ax.get_legend_handles_labels(),ncol=4,loc="outside upper center")
    save(fig,"02_dct")

    fig,axes = plt.subplots(1,2,figsize=(13,5.8),layout="constrained",sharey=True)
    for ax,band,hi in zip(axes,BANDS,[8.5,15]):
        ax.axvspan(26.55,27.45,color="#f6ebd3")
        for i,n in enumerate(NAMES):
            vals = [series[n][-1]["holdout"][band]["per_shot"][str(s)] for s in SHOTS]
            ax.scatter(np.array(SHOTS)+(i-3)*.09,vals,s=44,color=COLORS[i],label=LABELS[i])
        init = series[NAMES[0]][0]["holdout"][band]["per_shot"]
        ax.scatter(SHOTS,[init[str(k)] for k in SHOTS],marker="_",s=320,color="black",label="Initial")
        ax.set(title=f"2.5–{hi} Hz  |  update 20",xlabel="Holdout shot ID",xticks=SHOTS)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Relative L2")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc="outside upper center")
    save(fig,"03_holdout")

    fig,axes = plt.subplots(4,2,figsize=(14,12),sharex=True,sharey=True,layout="constrained")
    bound = float(np.max(np.abs(delta)))
    for ax,field,title in zip(axes.flat,delta,LABELS):
        img = ax.imshow(field,cmap="RdBu_r",vmin=-bound,vmax=bound,interpolation="nearest",
                        extent=[-.00625,7.50625,2.75625,-.00625],aspect="equal")
        ax.set_title(title,loc="left")
        ax.axhline(2,color="k",ls="--",lw=.55)
        ax.tick_params(labelbottom=True)
    axes[-1,-1].axis("off")
    fig.supxlabel("Distance (km)")
    fig.supylabel("Depth (km)")
    fig.colorbar(img,ax=axes,orientation="horizontal",shrink=.65,pad=.02,aspect=50,label="Vp20 − Vp0 (m/s)")
    save(fig,"04_delta_vp")


def main():
    """要求七组五个实测节点与同源终模齐全，输出 CSV、JSON 和图件。"""
    ctrl = HERE/"controls.json"
    expected = json.loads(ctrl.read_text())["frozen_sha256"]
    model = FROZEN/"models_and_geometry.npz"
    if digest(model)!=expected[model.name]:
        raise ValueError("初模发生改变")
    with np.load(model) as m:
        start = m["init_linear_fine"]
    rows,series,delta = [],{},[]
    for n in NAMES:
        out = HERE/"runs"/n
        ev = json.loads((out/"s1b_eval.json").read_text())
        final = out/"artifacts/final_model.npz"
        if (ev["name"]!=n or ev["steps"]!=20 or ev["final_sha256"]!=digest(final)
                or ev["control_sha256"]!=digest(ctrl) or ev["final"]!=ev["trajectory"][-1]
                or [p["update"] for p in ev["trajectory"]]!=STEPS):
            raise ValueError("组别、指纹或诊断步数异常 "+n)
        with np.load(final) as f:
            delta.append(f["vp"]-start)
        series[n] = ev["trajectory"]
        rows.append(flatten(n,ev))
    plots(series,np.stack(delta))
    tmp = RESULTS/"summary.csv.tmp"
    with tmp.open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(RESULTS/"summary.csv")
    tmp = RESULTS/"trajectories.json.tmp"
    tmp.write_text(json.dumps(series,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    tmp.replace(RESULTS/"trajectories.json")
    print("7/7 summary and plots complete")


if __name__=="__main__":
    main()
