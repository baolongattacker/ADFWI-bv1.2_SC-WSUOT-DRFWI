"""S2.3 复绘 36 个沉积层响应。仅需 s23_local.json 和 s23_responses.npz。"""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap


def plot(folder):
    """按实际 x,z 等比例绘制所有响应，共用有符号相对峰值色标，返回 PNG 文件。"""
    data = json.loads((folder/"s23_local.json").read_text())
    path = folder/"s23_responses.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==data["arrays_sha256"]
    names = list(data["mappings"])
    fig,axes = plt.subplots(6,6,figsize=(20,8.9))
    ink = "#152e43"
    fig.subplots_adjust(left=.114,right=.986,top=.861,bottom=.121,wspace=.055,hspace=.29)
    fig.text(.025,.943,"S2.3   |   Spatial response of J Jᵀ",size=21,color=ink,weight="bold")
    fig.text(.025,.905,"Open circle   400 m radius around input     /     Label   energy inside circle     /     Gaussian   σ = 37.5 m",
             size=12,color="#456074")
    cmap = LinearSegmentedColormap.from_list("kernel",["#153d76","#3d9bca","#f8f8f6","#ec9360","#9a1532"],N=513)
    with np.load(path) as arrays:
        x,z = arrays["x_m"]/1000,arrays["z_m"]/1000
        top = int(np.nonzero(arrays["sediment"][:,0])[0][0])
        dx = (x[1]-x[0])/2
        extent = [x[0]-dx,x[-1]+dx,z[-1]+dx,z[top]-dx]
        for i,key in enumerate(data["order"]):
            pos,kind = key.split("_")
            zm,xm = data["points_zx_m"][pos]
            for j,name in enumerate(names):
                ax = axes[i,j]
                a = arrays[f"{name}_{key}"][top:]
                row = data["mappings"][name]["probes"][key]
                image = ax.imshow(a/np.abs(a).max(),extent=extent,cmap=cmap,interpolation="nearest",
                                  aspect="equal",vmin=-1,vmax=1,origin="upper")
                ax.add_patch(Circle((xm/1000,zm/1000),.4,edgecolor="#092d3e",linewidth=.85,facecolor="none"))
                ax.text(.98,.93,f'{100*row["local_energy"]["400"]:.2f}%',ha="right",va="top",
                        fontsize=9.5,color=ink,transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=.16",fc="white",alpha=.87,ec="none"))
                ax.set_xticks([0,3.75,7.5],labels=["0","3.75","7.5"] if i==5 else [""]*3)
                ax.set_yticks([1,2.3],labels=["1.0","2.3"] if j==0 else [""]*2)
                ax.tick_params(length=2,labelsize=9,colors=ink)
                for spine in ax.spines.values():
                    spine.set_color("#94a3ad")
                    spine.set_linewidth(.55)
                if i==0:
                    ax.set_title(["Grid","SmoothGrid","CNN","B_IN","E1   linear","E2   bounded"][j],
                                 size=13,weight="bold",color=ink,pad=7)
                if j==0:
                    label = dict(core="Core",deep="Deep center",left="Deep left")[pos]
                    ax.text(-.21,.65,label,ha="right",va="center",transform=ax.transAxes,
                            fontsize=12,color=ink,weight="bold")
                    ax.text(-.21,.35,"Pixel" if kind=="pixel" else "Gaussian",ha="right",va="center",
                            transform=ax.transAxes,fontsize=11,color="#456074")
    fig.text(.025,.055,"Axes in km    /    x right, z down",color=ink,size=11)
    bar = fig.colorbar(image,cax=fig.add_axes([.362,.055,.35,.016]),orientation="horizontal",
                       ticks=[-1,-.5,0,.5,1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2,colors=ink)
    fig.text(.732,.055,"Response / max |response| per panel",color=ink,size=11)
    with (folder/"s23_local.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=250)
    plt.close(fig)


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    directory = (root/(sys.argv[1] if len(sys.argv)>1 else ".")).resolve()
    assert directory.is_relative_to(root)
    plot(directory)
