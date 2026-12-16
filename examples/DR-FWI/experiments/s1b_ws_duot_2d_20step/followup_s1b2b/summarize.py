"""按表征 × 度量汇总 20 步实验；A6 仅为额外参考，正降幅表示误差下降。"""
import csv
import math
import numpy as np
import matplotlib.pyplot as plt
from prepare_configs import HERE, OLD, FROZEN, base, NAMES, STEPS, BANDS, DCT, PAIRS
from workflow.data_io import read_json, save_json, sha256, read_checkpoint, require

R = HERE/"results"
ORDER = {"A1":base.NAMES[1],"A2":base.NAMES[2],"L3":NAMES[0],"A3":base.NAMES[3],
         "L4":NAMES[1],"A4":base.NAMES[4],"A6":base.NAMES[6]}
METRICS = [*base.REGIONS[:5],"gt200","gt400","200_400"]
HOLD = ["h85","s27_85","h15","s27_15"]


def table(name,rows):
    """将同字段字典行原子写为 UTF-8 CSV。"""
    tmp = R/(name+".tmp")
    with tmp.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(R/(name+".csv"))


def values(p):
    """展开实测误差与留出值。正交 DCT 波长段按能量合并，单位 m/s。"""
    err = p["model_error"]
    w = err["wavelength_rmse_m_s"]
    row = {k:err["regions"][k]["rmse_m_s"] for k in METRICS[:5]}
    row.update(gt200=p["long_gt200_rmse_m_s"],gt400=math.hypot(w[DCT[0]],w[DCT[1]]),**{"200_400":w[DCT[2]]})
    for key,band in zip(("85","15"),BANDS):
        row["h"+key] = p["holdout"][band]["relative_l2"]
        row["s27_"+key] = p["holdout"][band]["shot_27"]
    return row


def collect():
    """校验归档、步数、配方、初值，按沉积域计算实际净位移 RMS 和真解方向余弦。"""
    with np.load(FROZEN/"models_and_geometry.npz") as m:
        start = m["init_linear_fine"].astype(float)
        goal = (m["vp_true"]-start)[37:].ravel()
    series,rows = {},[]
    for label,name in ORDER.items():
        root = HERE if name in NAMES else OLD
        folder = root/"runs"/name
        ev = read_json(folder/"s1b_eval.json")
        ctrl = read_json(root/"controls.json")
        art = folder/"artifacts"
        require(ev["name"]==name and ev["control_sha256"]==sha256(root/"controls.json")
                and ev["final_sha256"]==sha256(art/"final_model.npz") and ev["steps"]==20
                and ev["trajectory"][-1]==ev["final"] and [p["update"] for p in ev["trajectory"]]==STEPS
                and sha256(folder/"config.yaml")==ctrl["configs"][name],"来源错误 "+name)
        if name in NAMES:
            params = read_json(OLD/"runs"/PAIRS[name]/"report/ws_params_stage_1.json")
            require(params==ctrl["resolved_ws"][name],"WS 参数不匹配")
        series[label] = ev["trajectory"]
        require(series[label][0]==series["A1"][0],"初值不一致")
        initial = values(series[label][0])
        for p in series[label]:
            step = p["update"]
            cosine,rms = None,0.
            if step:
                state = read_checkpoint(art/(f"step_{step:02}.pt" if step<20 else "final_model.npz"))
                delta = (state["vp"].numpy()-start)[37:].ravel()
                cosine = float(delta@goal/(np.linalg.norm(delta)*np.linalg.norm(goal)))
                rms = float(np.sqrt(np.mean(delta**2)))
            v = values(p)
            gains = {"gain_"+k:initial[k]-v[k] for k in v}
            if step:
                np.testing.assert_allclose(v["sediment"]**2,initial["sediment"]**2+rms**2-
                                           2*rms*initial["sediment"]*cosine,rtol=1e-10)
            rows.append(dict(label=label,arm=name,update=step,net_rms_m_s=rms,cosine=cosine,**v,**gains))
    return series,rows


def main():
    """自动输出两因素表、配对差与交互差，统计限于同一初模的单次实验。"""
    series,rows = collect()
    final = {r["label"]:r for r in rows if r["update"]==20}
    table("trajectories",rows)
    table("summary",list(final.values()))
    save_json(R/"trajectories.json",series)
    pairs = []
    for rep,l,u in [("default","A1","A2"),("low","L3","A3"),("perband","L4","A4")]:
        for k in METRICS+HOLD:
            key = "gain_"+k
            effect = final[u][key]-final[l][key]
            base_effect = final["A2"][key]-final["A1"][key]
            rep_gain = final[l][key]-final["A1"][key]
            total = final[u][key]-final["A2"][key]
            np.testing.assert_allclose(total,rep_gain+effect-base_effect,atol=1e-10)
            pairs.append(dict(representation=rep,metric=k,l2=l,duot=u,l2_gain=final[l][key],
                              duot_gain=final[u][key],paired_extra=effect,l2_vs_A1=rep_gain,
                              interaction=effect-base_effect,duot_vs_A2=total))
    table("contrasts",pairs)
    save_json(R/"factorial.json",dict(initial=values(series["A1"][0]),final=final,contrasts=pairs,
                                     source_sha256=sha256(__file__)))
    fig,axes = plt.subplots(3,4,figsize=(16,10),layout="constrained")
    for ax,k in zip(axes.flat,METRICS+HOLD):
        for i,label in enumerate(ORDER):
            data = [r for r in rows if r["label"]==label]
            ax.plot(STEPS,[r["gain_"+k] if k in METRICS else r[k] for r in data],
                    c=["#356ba3","#d97912","#01856e","#8d497c"][i//2],
                    ls=":" if i==6 else ("--" if i%2==0 else "-"),marker="o",ms=3,
                    label=label+" "+["WS-L2","dUOT","WS-L2 low","dUOT low","WS-L2 per band","dUOT per band","hybrid"][i])
        ax.set(xticks=STEPS,title=k.replace("gt",">").replace("_"," ").replace("200 400","200–400"),
               ylabel="RMSE reduction (m/s)" if k in METRICS else "Relative L2")
        ax.grid(alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside upper center",ncol=4,frameon=False)
    fig.supxlabel("Accepted updates   |   h = holdout 25–28,  s27 = shot 27,  85 = 8.5 Hz,  15 = 15 Hz")
    fig.savefig(R/"figures/factorial.png",dpi=180)
    plt.close(fig)
    print("Validated 2 x 3 plus A6",flush=True)


if __name__=="__main__":
    main()
