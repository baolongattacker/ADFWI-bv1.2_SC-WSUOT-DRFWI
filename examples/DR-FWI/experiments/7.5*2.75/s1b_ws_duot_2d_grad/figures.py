"""从诊断存档绘制统一尺度的 2D 方向、余弦与首次更新对比图。"""
import matplotlib.pyplot as plt
import numpy as np
from summarize import HERE, OUT, NAMES, IDS, REG, BANDS, LONG, read_json

FIG = HERE/"figures"
COLORS = ["#485262","#99732f","#00609b","#079981","#c84932","#7356a9","#a12b6c","#248bb5"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.titlelocation":"left","axes.labelcolor":"#253141",
                     "axes.titlecolor":"#18293d","figure.facecolor":"white","legend.frameon":False})


def save(fig,name):
    """输出 200 dpi 的 PNG 图，保留物理单位及符号说明。"""
    fig.savefig(FIG/(name+".png"),dpi=200,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


def main():
    """读取八组同口径结果，展示原幅值方向、各域余弦和等 RMS 首步效果。"""
    FIG.mkdir(exist_ok=True)
    data = read_json(OUT/"diagnostics.json")
    metrics = {(r["name"],r["scope"]):r for r in data["metrics"]}
    g = np.stack([-np.load(OUT/(n+".npz"))["g_smooth"] for n in NAMES])
    bound = abs(g).max()
    fig,axs = plt.subplots(4,2,figsize=(14,11.8),sharex=True,sharey=True,layout="constrained")
    for ax,field,name in zip(axs.flat,g,NAMES):
        img = ax.imshow(field,extent=[-.00625,7.50625,2.75625,-.00625],vmin=-bound,vmax=bound,
                        cmap="RdBu_r",interpolation="nearest",aspect="equal")
        ax.set_title(name.replace("_"," "),fontsize=11)
        ax.axhline(2,color="#243750",lw=.55,ls="--")
        ax.set_yticks([0,.5,1,1.5,2,2.5])
        if ax in axs[:,0]:
            ax.set_ylabel("Depth (km)")
        if ax in axs[-1]:
            ax.set_xlabel("Distance (km)")
    fig.suptitle("Smoothed descent directions  |  24 shots, 2.5–8.5 Hz",fontsize=16)
    fig.colorbar(img,ax=axs,orientation="horizontal",shrink=.6,aspect=50,pad=.025,
                 label="−∂J / ∂Vp after smoothing   •   objective units per (m/s), common full range")
    save(fig,"01_descent")

    fig,axs = plt.subplots(2,2,figsize=(15,8),layout="constrained",sharey=True)
    for j,keys in enumerate([REG,BANDS]):
        for i,kind in enumerate(["g_raw","g_smooth"]):
            ax = axs[i,j]
            xx = np.arange(len(keys))
            for h,n in enumerate(NAMES):
                y = [metrics[n,k][kind+"_cos"] for k in keys]
                ax.bar(xx+(h-3.5)*.106,y,width=.1,color=COLORS[h],label=IDS[h])
            ax.set_xticks(xx,[k.replace("_"," ") for k in keys])
            ax.axhline(0,color="#243244",lw=.8)
            ax.grid(axis="y",alpha=.18)
            ax.set_axisbelow(True)
            ax.set_title(["Raw","Smoothed"][i]+["   /   Region","   /   DCT wavelength (m)"][j])
            if not j:
                ax.set_ylabel("cos(−g, Vtrue − Vinit)")
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=8,loc="outside upper center")
    save(fig,"02_direction_cosines")

    mat = np.array([[r[n] for n in NAMES] for r in data["cosine_matrix"]])
    fig,ax = plt.subplots(figsize=(8.6,7.2),layout="constrained")
    img = ax.imshow(mat,cmap="Blues",vmin=min(0.,mat.min()),vmax=1.)
    for (i,j),val in np.ndenumerate(mat):
        ax.text(j,i,f"{val:.4f}",ha="center",va="center",color="white" if img.norm(val)>.65 else "#16304a")
    ax.set_xticks(range(8),IDS)
    ax.set_yticks(range(8),IDS)
    ax.set_title("Smoothed gradients   /   sediment cosine similarity",pad=16,fontsize=14)
    fig.colorbar(img,ax=ax,shrink=.78)
    save(fig,"03_cosine_matrix")

    fig,axs = plt.subplots(2,1,figsize=(12,8.2),layout="constrained",sharex=True)
    xx = np.arange(8)
    for ax,keys,labels,ylabel,title in [
            (axs[0],["core","deep",LONG],["Core","Deep","DCT >200 m"],"ΔRMSE (m/s)","Model error"),
            (axs[1],["band_8p5","band_15"],["2.5–8.5 Hz","2.5–15 Hz"],"Relative L2 change (%)","Four held-out shots")]:
        for j,(key,label) in enumerate(zip(keys,labels)):
            vals = ([metrics[n,key]["delta_rmse_m_s"] for n in NAMES] if ax is axs[0]
                    else [r[key+"_change_pct"] for r in data["summary"]])
            ax.bar(xx+(j-(len(keys)-1)/2)*.25,vals,.23,label=label,color=["#225589","#df762e","#008570"][j])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.axhline(0,lw=.85,color="#243244")
        ax.set_title(title,pad=10)
        ax.legend(ncol=len(keys),loc="lower right",bbox_to_anchor=(1.,1.))
    axs[1].set_xticks(xx,IDS)
    fig.suptitle("First Adam step   /   sediment RMS 2.0 m/s   •   negative = improvement", fontsize=15)
    save(fig,"04_first_step")


if __name__=="__main__":
    main()
