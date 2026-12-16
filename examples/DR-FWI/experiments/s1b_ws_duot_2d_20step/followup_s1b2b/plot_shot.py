"""基于已核验的第 27 炮结果绘图，跨组和跨频带共享各指标色标。"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent/"results"
F = R/"figures"
DATA = json.loads((R/"shot27.json").read_text())
BANDS = ["band_8p5","band_15"]
LABELS = ["A0","A1","A2","A4","A6"]
OFF = ["0-1","1-2.5","2.5-4.5",">4.5"]
WINDOWS = ["0-1.5","1.5-3","3-5.5"]
COLORS = ["#475668","#be7407","#3977af","#a7294f","#008972"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False})


def save(fig,name):
    """导出 180 dpi PNG，关闭当前图。"""
    fig.savefig(F/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)


def heat():
    """画终模减初模的时间窗 × 偏移距热图，正值红色。"""
    metrics = ["delta_relative_l2","delta_l2_sq","delta_ws_A2","delta_ws_A4"]
    names = ["Local relative L2","Contribution to shot L2²","WS-dUOT A2 (s²)","WS-dUOT A4 (s²)"]
    index = {(r["band"],r["label"],r["window"],r["abs_offset_km"]):r for r in DATA["windows"]}
    cells = np.array([[[[ [index[b,l,t,o][k] for o in OFF] for t in WINDOWS] for k in metrics]
                       for l in LABELS] for b in BANDS])
    limits = np.max(np.abs(cells),axis=(0,1,3,4))
    for i,band in enumerate(BANDS):
        fig,axes = plt.subplots(5,4,figsize=(15,11),layout="constrained")
        for j,label in enumerate(LABELS):
            for k,ax in enumerate(axes[j]):
                matrix = cells[i,j,k]
                bound = limits[k]
                im = ax.imshow(matrix,aspect="auto",cmap="RdBu_r",vmin=-bound,vmax=bound)
                for (r,c),v in np.ndenumerate(matrix):
                    weak = index[band,label,WINDOWS[r],OFF[c]]["obs_energy_fraction"]<1e-6
                    val = ("<.001" if abs(v)<.0005 else f"{v:+.3f}")+("*" if weak else "")
                    ax.text(c,r,val,ha="center",va="center",fontsize=8.6,
                            color="white" if abs(v)>bound*.58 else "#13253c")
                ax.set_xticks(range(4),OFF)
                ax.set_yticks(range(3),WINDOWS)
                ax.tick_params(length=0,labelleft=k==0,labelbottom=j==4)
                if j==0:
                    ax.set_title(names[k],weight="bold",pad=9)
                    fig.colorbar(im,ax=axes[:,k],orientation="horizontal",shrink=.9,aspect=25,pad=.025)
                if k==0:
                    ax.set_ylabel(label+"  |  s",weight="bold")
        hi = [8.5,15][i]
        fig.suptitle(f"Shot 27   /   2.5–{hi} Hz   /   Update 20 minus initial     •     Red = increase",weight="bold")
        fig.supxlabel("Absolute offset (km)    |    * observed cell energy < 1 ppm of shot energy    |    <.001 denotes magnitude")
        save(fig,"heat_"+band)


def overlay():
    """四档代表道和一条高增量道，三条曲线同除以该道全记录观测峰值。"""
    fig,axes = plt.subplots(5,2,figsize=(15,11),layout="constrained",sharey=True)
    for i,b in enumerate(BANDS):
        with np.load(R/(b+"_shot27.npz")) as d:
            ref,p = d["obs"],d["pred"]
        for j,offset in enumerate([500,1750,3500,4600,3950]):
            ix = (4650-offset)//50
            t = np.arange(5501)*.001
            ax = axes[j,i]
            for field,label,color,ls in zip([ref,p[0],p[4]],["Observed","Initial","A4 @ 20"],
                                            ["#13253c","#d38a21","#078974"],["-","--","-"]):
                ax.plot(t,field[:,ix]/np.max(abs(ref[:,ix])),color=color,lw=1.15,ls=ls,label=label)
            ax.set_xlim((0,5.5) if j<4 else (3,4.4))
            ax.set_title(f"Receiver {ix*50} m   /   |offset| {offset} m"+("   /   late detail" if j==4 else ""),
                         fontsize=10,loc="left")
            if j<4:
                ax.axvspan(3,5.5,color="#3366aa",alpha=.045)
            ax.grid(alpha=.18)
            if not i:
                ax.set_ylabel("Pressure / obs. peak")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=3)
    fig.suptitle("Shot 27    /    2.5–8.5 Hz (left)     •     2.5–15 Hz (right)",weight="bold")
    axes[-1,0].set_xlabel("Time (s)   |   All receivers shown are left of the source")
    axes[-1,1].set_xlabel("Time (s)")
    save(fig,"shot27_waveforms")


def profile():
    """对照炮下垂直误差剖面与两种横向半宽的局部 RMSE 变化，单位 m/s。"""
    dat = np.genfromtxt(R/"profile.csv",delimiter=",",names=True)
    fig = plt.figure(figsize=(14,7.5),layout="constrained")
    grid = fig.add_gridspec(2,4,width_ratios=[1,1,1,1])
    ax = fig.add_subplot(grid[:,0])
    bx = fig.add_subplot(grid[:,1])
    ax.plot(dat["init"],dat["depth_m"],c="black",lw=1.3,label="Initial")
    for l,color in zip(LABELS,COLORS):
        ax.plot(dat[l],dat["depth_m"],c=color,alpha=.8,lw=1,label=l)
        bx.plot(abs(dat[l])-abs(dat["init"]),dat["depth_m"],c=color,lw=1.2)
    for panel,title in [(ax,"Signed error"),(bx,"Change in absolute error")]:
        panel.set(title=title,ylim=(2750,450),xlabel="m/s")
        panel.axvline(0,c="k",lw=.6)
        for z in [1200,2000]:
            panel.axhline(z,c="grey",lw=.8,ls="--")
        panel.grid(alpha=.16)
    ax.set_ylabel("Depth (m)")
    for j,width in enumerate([1000,500]):
        panel = fig.add_subplot(grid[j,2:])
        layers = ["shallow","middle","deep"]
        for i,l in enumerate(LABELS):
            pts = [r for r in DATA["local"] if r["label"]==l and r["half_width_m"]==width and r["update"]==20]
            panel.bar(np.arange(3)+(i-2)*.16,[r["delta_m_s"] for r in pts],.15,color=COLORS[i])
        panel.axhline(0,c="black",lw=.8)
        panel.set(ylim=(-17,3),title=f"Sediment RMSE change   |   x = 4650 ± {width} m",ylabel="Final − initial (m/s)")
        panel.set_xticks(range(3),["< 1.2 km","1.2–2 km","≥ 2 km"])
        panel.grid(axis="y",alpha=.16)
    fig.legend(*ax.get_legend_handles_labels(),loc="outside lower center",ncol=6)
    fig.suptitle("Shot 27   /   Vertical profiles at x = 4650 m   •   Local recovery after 20 updates",weight="bold")
    save(fig,"shot27_velocity")


def aperture():
    """以检波点横坐标展示晚窗误差增量和包络时移，保留所有 151 道。"""
    with (R/"shot27_traces.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["window"]=="3-5.5"]
    fig,axes = plt.subplots(2,2,figsize=(14,6.8),layout="constrained",sharex=True,sharey="row")
    for i,b in enumerate(BANDS):
        for label,color in zip(LABELS,COLORS):
            d = [r for r in rows if r["label"]==label and r["band"]==b]
            x = np.array([float(r["rx_m"]) for r in d])*.001
            axes[0,i].plot(x,[float(r["delta_l2_sq"]) for r in d],c=color,lw=1.3,label=label)
        for label,color in [("init","#142641"),("A4",COLORS[3])]:
            d = [r for r in rows if r["label"]==label and r["band"]==b]
            axes[1,i].scatter(x,[int(r["lag_ms"]) for r in d],s=11,c=color,label=label)
        for ax in axes[:,i]:
            ax.axvline(4.65,color="black",ls="--",lw=.9)
            ax.axvspan(.15,2.15,color="#447799",alpha=.1)
            ax.axvspan(7.15,7.5,color="#447799",alpha=.1)
            ax.axhline(0,c="grey",lw=.6)
            ax.set_xlim(0,7.5)
            ax.grid(alpha=.15)
        axes[0,i].set_title(["2.5–8.5 Hz","2.5–15 Hz"][i])
        axes[1,i].set_xlabel("Receiver x (km)")
    axes[0,0].set_ylabel("Contribution to Δ relative L2²")
    axes[1,0].set_ylabel("Envelope lag (ms)")
    axes[1,1].legend(ncol=2,loc="lower center")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=5)
    fig.suptitle("Shot 27   /   3.0–5.5 s   /   Shaded: 2.5–4.5 km offset   •   Dashed: source",weight="bold")
    save(fig,"shot27_receivers")


if __name__=="__main__":
    heat()
    overlay()
    profile()
    aperture()
