"""S1b-2b 第 27 炮诊断。只读终模、检查点和已验证波形，不调用传播或训练。"""
import numpy as np
from scipy.signal import hilbert, fftconvolve
from prepare_configs import OLD, FROZEN, base, STEPS, BANDS
from workflow.data_io import save_json, read_json, sha256, read_checkpoint, require
from summarize import table, R
from shot_fields import LABELS

OFF = ["0-1","1-2.5","2.5-4.5",">4.5"]
TIMES = ["0-1.5","1.5-3","3-5.5"]
LAYERS = ["shallow","middle","deep"]
CUTS = [0,1500,3000,5501]


def locality():
    """从冻结网格与四个更新节点计算沉积层各深度带局部 RMSE (m/s)，返回几何与剖面。"""
    with np.load(FROZEN/"models_and_geometry.npz") as m:
        x,z = m["x_m"],m["z_m"]
        sx,rx = x[m["source_x"]],x[m["receiver_x"]]
        start,truth = m["init_linear_fine"].astype(float),m["vp_true"].astype(float)
    center = sx[26]
    geometry = []
    for j,s in enumerate(sx):
        left,right = sx[:24][sx[:24]<s],sx[:24][sx[:24]>s]
        geometry.append(dict(shot=j+1,role="train" if j<24 else "holdout",x_m=float(s),
                             left_distance_m=float(s-left.max()) if len(left) else None,
                             right_distance_m=float(right.min()-s) if len(right) else None))
    table("geometry",geometry)
    require(center==4650 and len(rx)==151 and np.all(np.diff(rx)==50),"采集几何变化")
    initial = start-truth
    column = np.flatnonzero(x==center).item()
    prof = {"init":initial[:,column]}
    masks = [(z>=z[37])&(z<1200),(z>=1200)&(z<2000),z>=2000]
    rows = []
    for label in LABELS[1:]:
        root = OLD/"runs"/base.NAMES[int(label[1])]/"artifacts"
        require(sha256(root/"final_model.npz")==read_json(root.parent/"s1b_eval.json")["final_sha256"],"终模变化")
        for step in STEPS:
            err = initial
            if step:
                saved = read_checkpoint(root/("final_model.npz" if step==20 else f"step_{step:02}.pt"))
                if step<20:
                    require(saved["update"]==step,"模型步数异常")
                err = saved["vp"].numpy()-truth
                require(np.array_equal(err[:37],initial[:37]),"水层变化")
            if step==20:
                prof[label] = err[:,column]
            for width in (1000,500,0):
                for layer,mask in zip(LAYERS,masks):
                    cells = np.ix_(mask,abs(x-center)<=width)
                    old = np.sqrt(np.mean(initial[cells]**2))
                    rmse = np.sqrt(np.mean(err[cells]**2))
                    rows.append(dict(label=label,update=step,half_width_m=width,layer=layer,
                                     nodes=err[cells].size,rmse_m_s=rmse,delta_m_s=rmse-old,
                                     bias_m_s=float(err[cells].mean())))
    table("local_rmse",rows)
    table("profile",[dict(depth_m=float(d),**{k:v[j] for k,v in prof.items()}) for j,d in enumerate(z)])
    return rx,center,geometry,rows


def lag_ms(pred,obs):
    """输入 [时间,道] 包络，输出逐道零延拓互相关峰时移 (ms)。正值表示合成偏晚。"""
    radius = 250
    mid = len(obs)-1
    cc = fftconvolve(pred,obs[::-1],mode="full",axes=0)[mid-radius:mid+radius+1]
    return np.argmax(cc,axis=0)-radius


def waveform(band,rx,center):
    """从双频数据的一个频带分解相对 L2²、零时延相关、包络时移与两类 WS 失配。"""
    with np.load(R/(band+"_shot27.npz")) as data:
        np.testing.assert_array_equal(data["labels"],LABELS)
        recorded = data["obs"].astype(float)
        models = data["pred"].astype(float)
        ws = {key:data[key] for key in ("ws_A2","ws_A4")}
    energy = np.sum(recorded**2)
    analytic = hilbert(recorded,axis=0)
    dist = np.abs(rx-center)
    masks = [dist<1000,(dist>=1000)&(dist<2500),(dist>=2500)&(dist<=4500),dist>4500]
    require(np.all(np.sum(masks,axis=0)==1),"偏移距未完整分区")
    rows,traces = [],[]
    # 连续全道 Hilbert 变换后再切窗，避免单独切窗产生的边缘相位突变。
    for i,(name,model) in enumerate(zip(LABELS,models)):
        synthetic = hilbert(model,axis=0)
        for it,(begin,end) in enumerate([(0,5501),*zip(CUTS[:-1],CUTS[1:])]):
            t = slice(begin,end)
            lag = lag_ms(abs(synthetic[t]),abs(analytic[t]))
            e_obs = (recorded[t]**2).sum(0)
            e_syn = (model[t]**2).sum(0)
            sse = ((model[t]-recorded[t])**2).sum(0)
            initial_sse = ((models[0,t]-recorded[t])**2).sum(0)
            cross = (model[t]*recorded[t]).sum(0)
            for j in range(len(rx)):
                traces.append(dict(band=band,label=name,window="full" if it==0 else TIMES[it-1],
                                   rx_m=float(rx[j]),offset_m=float(rx[j]-center),lag_ms=int(lag[j]),
                                   obs_energy_fraction=e_obs[j]/energy,delta_l2_sq=(sse[j]-initial_sse[j])/energy,
                                   ws_A2=ws["ws_A2"][it,i,j],ws_A4=ws["ws_A4"][it,i,j]))
            groups = [("all",np.ones(len(rx),bool)),*zip(OFF,masks)]
            if it==3:
                groups += [("2.5-4.5_left",masks[2]&(rx<center)),("2.5-4.5_right",masks[2]&(rx>center))]
            for group,m in groups:
                norm = e_obs[m].sum()
                ratio = np.sqrt(e_syn[m].sum()/norm)
                corr = cross[m].sum()/(norm*ratio) if ratio else None
                # 按整炮观测能量归一化的误差增量可在互斥子窗内严格相加。
                contribution = (sse[m]-initial_sse[m]).sum()/energy
                row = dict(band=band,label=name,window="full" if it==0 else TIMES[it-1],
                           abs_offset_km=group,n=int(m.sum()),obs_energy_fraction=norm/energy,
                           relative_l2=np.sqrt(sse[m].sum()/norm),delta_l2_sq=contribution,
                           cc0=corr,norm_ratio=ratio,median_abs_lag_ms=float(np.median(abs(lag[m]))),
                           mean_abs_lag_ms=float(np.mean(abs(lag[m]))),
                           energy_mean_abs_lag_ms=float(np.average(abs(lag[m]),weights=e_obs[m])),
                           lag_limit_count=int((abs(lag[m])==250).sum()))
                for key,w in ws.items():
                    row[key] = w[it,i,m].sum()
                    row["delta_"+key] = row[key]-w[it,0,m].sum()
                if group=="all" and it==0:
                    # 全炮实信号的精确恒等式与解析信号的幅相分解分别核对。
                    row["scale_sq"] = (ratio-1)**2
                    row["shape_sq"] = 2*ratio*(1-corr)
                    np.testing.assert_allclose(row["relative_l2"]**2,row["scale_sq"]+row["shape_sq"],atol=1e-12)
                    denom = np.sum(abs(analytic)**2)
                    row["envelope_sq"] = np.sum((abs(synthetic)-abs(analytic))**2)/denom
                    row["phase_sq"] = 2*np.sum(abs(synthetic)*abs(analytic)-(synthetic*analytic.conj()).real)/denom
                    row["analytic_diff"] = row["phase_sq"]+row["envelope_sq"]-row["relative_l2"]**2
                rows.append(row)
    for r in rows:
        ref = next(o for o in rows if o["label"]=="init" and o["window"]==r["window"]
                   and o["abs_offset_km"]==r["abs_offset_km"])
        r["delta_relative_l2"] = r["relative_l2"]-ref["relative_l2"]
    totals = [r for r in rows if r["window"]=="full" and r["abs_offset_km"]=="all"]
    for r in totals:
        cells = [c for c in rows if c["label"]==r["label"] and c["window"] in TIMES and c["abs_offset_km"] in OFF]
        np.testing.assert_allclose(sum(c["delta_l2_sq"] for c in cells),r["delta_l2_sq"],atol=1e-12)
        np.testing.assert_allclose(sum(c["obs_energy_fraction"] for c in cells),1.,atol=1e-12)
        expected = read_json(R/"shot27_audit.json")["checks"][band+r["label"]]["archived"]
        np.testing.assert_allclose(r["relative_l2"],expected,rtol=1e-6)
    return totals,[r for r in rows if r not in totals],traces


def main():
    """生成可核验 JSON 与 CSV，按实测节点检查原七组趋势。"""
    rx,center,geometry,local = locality()
    full,cells,traces,history = [],[],[],[]
    for band in BANDS:
        a,b,c = waveform(band,rx,center)
        full.extend(a)
        cells.extend(b)
        traces.extend(c)
        for arm,series in read_json(OLD/"results/trajectories.json").items():
            values = [p["holdout"][band]["shot_27"] for p in series]
            history.append(dict(arm=arm,band=band,**{f"step_{k}":v for k,v in zip(STEPS,values)},
                                increasing=bool(np.all(np.diff(values)>0))))
    table("shot27_full",full)
    table("shot27_windows",cells)
    table("shot27_traces",traces)
    table("shot27_history",history)
    save_json(R/"shot27.json",dict(geometry=geometry,local=local,full=full,windows=cells,history=history,
              source_sha256=sha256(__file__),lag_search_ms=[-250,250],lag_positive="synthetic late",
              offset_bins_m="[0,1000), [1000,2500), [2500,4500], (4500,inf)",
              time_indices=CUTS,ws_windows="full-trace mass, bin centers, independent transport"))
    print("PASS",len(full),"full,",len(cells),"windows and margins,",len(traces),"trace records")


if __name__=="__main__":
    main()
