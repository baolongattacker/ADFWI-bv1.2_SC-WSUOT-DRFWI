"""仅从 S1b-1 已存数组和标量计算 FP64 诊断，不调用正演或优化。"""
import csv
import numpy as np
from scipy.fft import dctn
from run_step import HERE, ROOT, OUT, NAMES, FROZEN, LOCK, read_json, save_json, sha256, require, evaluate

REG = ["sediment","core","deep","deep_left","deep_right"]
BANDS = [">800","400–800","200–400","100–200","50–100","<50"]
LONG = ">200"
LABELS = REG+BANDS+[LONG]
KEYS = ["g_raw","g_smooth"]
IDS = [n.split("_")[0] for n in NAMES]


def cosine(a,b):
    """返回两个同域非零 FP64 向量的方向余弦，无量纲。"""
    a,b = a.ravel(),b.ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def subsets(field, masks, x, z):
    """从 [z,x] 物理场返回五区及沉积层正交 DCT-II 分量，波长单位 m。"""
    f = field.astype(np.float64)
    parts = {k:f[masks[k]] for k in REG}
    rect = f[masks["sediment"].all(axis=1)]
    nz,nx = rect.shape
    coef = dctn(rect,type=2,norm="ortho")
    radial = np.hypot(np.arange(nz)[:,None]/(2*nz*np.diff(z)[0]),
                      np.arange(nx)[None,:]/(2*nx*np.diff(x)[0]))
    edges = [0,1/800,1/400,1/200,1/100,1/50,np.inf]
    for name,lo,hi in zip(BANDS,edges,edges[1:]):
        parts[name] = coef[(radial>=lo)&(radial<hi)]
    parts[LONG] = coef[radial<1/200]
    np.testing.assert_allclose(sum(np.dot(parts[k],parts[k]) for k in BANDS),
                               np.dot(parts["sediment"],parts["sediment"]), rtol=1e-12)
    return parts


def table(name,rows):
    """把同字段诊断记录写为 UTF-8 CSV，与 JSON 同口径。"""
    with (OUT/(name+".csv")).open("w", newline="",encoding="utf-8") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """检查单步状态与指纹，汇总各组方向、模型误差 m/s、留出与资源指标。"""
    for i in (0,1):
        meta = read_json(OUT/f"gpu{i}.json")
        require("finished" in meta and meta["sha256"] == LOCK, "不完整的运行记录")
        require(all(sha256(ROOT/p)==h for p,h in meta["source_sha256"].items()), "源码已变")
    model = FROZEN/"models_and_geometry.npz"
    require(sha256(model)==LOCK[model.name],"模型指纹异常")
    with np.load(model) as m:
        start, truth = m["init_linear_fine"],m["vp_true"]
        x,z = m["x_m"].astype(float),m["z_m"].astype(float)
        sed = ~m["water"].astype(bool)
    np.testing.assert_array_equal(sed, np.broadcast_to(np.arange(len(z))[:,None]>=37,start.shape))
    masks = evaluate.paper_masks(x,z,sed)
    ref = subsets(truth.astype(float)-start,masks,x,z)
    initial = read_json(OUT/"initial.json")
    def errors(vp):
        """按 workflow.evaluate 原口径求分区、六段及长波合并 RMSE，单位 m/s。"""
        data = evaluate.paper_model_metrics(vp,truth,x,z,sed)
        res = {k:data["regions"][k]["rmse_m_s"] for k in REG}
        res.update(data["wavelength_rmse_m_s"])
        res[LONG] = float(np.linalg.norm([res[k] for k in BANDS[:3]]))
        return res
    e0 = errors(start)
    for k in BANDS+[LONG]:
        np.testing.assert_allclose(np.linalg.norm(ref[k])/np.sqrt(sed.sum()), e0[k],rtol=1e-12)
    metrics, support, held, summaries, hybrid = [], {}, [], [], []
    for name in NAMES:
        r = read_json(OUT/(name+".json"))
        path = OUT/(name+".npz")
        require(sha256(path)==r["arrays_sha256"],"数组指纹异常")
        with np.load(path) as a:
            vp,update = a["vp1"],a["delta_vp"]
            np.testing.assert_array_equal(vp-start,update)
            require(np.isfinite(vp).all() and vp.min()>=1400 and vp.max()<=4800 and
                    not update[~sed].any() and not a["g_smooth"][~sed].any(), "投影失败")
            rms = float(np.sqrt(np.mean(update[sed].astype(float)**2)))
            require(abs(rms-2.)<=1e-6 and not r["step"]["guard"]["reasons"],"步长异常")
            support[name] = {kind:subsets(a[kind],masks,x,z) for kind in KEYS}
        e1 = errors(vp)
        delta = {k:e1[k]-e0[k] for k in LABELS}
        for k in LABELS:
            row = dict(name=name, domain="region" if k in REG else "DCT_m", scope=k,
                       rmse0_m_s=e0[k],rmse1_m_s=e1[k],delta_rmse_m_s=delta[k])
            for kind,parts in support[name].items():
                row[kind+"_cos"] = cosine(-parts[k],ref[k])
                row[kind+"_norm"] = float(np.linalg.norm(parts[k]))
                row[kind+"_energy_fraction"] = (float(np.dot(parts[k],parts[k])/np.dot(parts["sediment"],parts["sediment"]))
                                                if k not in REG else None)
            metrics.append(row)
        change = {}
        for band,before in initial.items():
            for sid,v0,v1 in zip(["all",*meta["holdout"]],before,r["holdout"][band],strict=True):
                held.append(dict(name=name,band=band,shot_id=sid,initial=v0,after=v1,
                                 delta=v1-v0,relative_change_pct=100*(v1/v0-1)))
                if sid=="all":
                    change[band+"_delta"] = v1-v0
                    change[band+"_change_pct"] = 100*(v1/v0-1)
        mem = r["memory"]
        pre,post = r["before"]["times"],r["after"]["times"]
        summaries.append(dict(name=name, gpu=r["gpu"], rms_m_s=rms, lr=r["step"]["lr"],
                              water_max_m_s=r["step"]["water_max_m_s"], loss0=r["before"]["loss"],
                              loss1=r["after"]["loss"], loss_drop_pct=100*r["loss_decrease_fraction"],
                              **{k+"_delta_rmse_m_s":delta[k] for k in REG+[LONG]}, **change,
                              gradient_s=pre["wall_s"], propagation_forward_s=pre["forward_s"],
                              propagation_backward_s=pre["backward_s"], misfit_forward_backward_s=pre["misfit_s"],
                              recheck_forward_s=post["forward_s"], recheck_misfit_s=post["misfit_s"],
                              train_step_s=r["train_s"], including_holdout_s=r["including_holdout_s"],
                              peak_allocated_GiB=mem["peak_allocated_bytes"]/2**30,
                              peak_allocated_pct=100*mem["peak_allocated_bytes"]/mem["total_bytes"],
                              peak_reserved_plus_external_pct=100*mem["peak_reserved_fraction"]))
    for k in LABELS:
        row = dict(scope=k)
        for kind in KEYS:
            ws,l2 = (support[NAMES[i]][kind][k] for i in (2,0))
            ratio = float(np.linalg.norm(ws)/np.linalg.norm(l2))
            row.update({kind+"_ratio":ratio, kind+"_lambda0":ratio*.25, kind+"_cos":cosine(ws,l2)})
        row["lambda0_smooth_minus_raw"] = row["g_smooth_lambda0"]-row["g_raw_lambda0"]
        hybrid.append(row)
    b6 = read_json(OUT/(NAMES[7]+".json"))["hybrid"]
    np.testing.assert_allclose(b6["lambda0"],hybrid[0]["g_raw_lambda0"],rtol=1e-10)
    comparison = [dict(multiplier=m, weight=m*b6["lambda0"], **summaries[i]) for m,i in [(0.,2),(.5,7)]]
    sm = [support[n]["g_smooth"]["sediment"] for n in NAMES]
    matrix = np.array([[cosine(a,b) for b in sm] for a in sm])
    np.testing.assert_allclose(matrix,matrix.T,atol=1e-12)
    np.testing.assert_allclose(matrix.diagonal(),1.,atol=1e-12)
    tables = dict(summary=summaries,metrics=metrics,holdout=held,hybrid_calibration=hybrid,
                  hybrid_comparison=comparison,cosine_matrix=[dict(name=n,**dict(zip(NAMES,row.tolist())))
                                                            for n,row in zip(NAMES,matrix)])
    for key,rows in tables.items():
        table(key,rows)
    save_json(OUT/"diagnostics.json",dict(**tables, hybrid_check=b6, input_sha256=LOCK,
                                        analysis_sha256=sha256(__file__)))
    print("8 组 QC 完成，沉积层 RMS 最大绝对误差",max(abs(r["rms_m_s"]-2) for r in summaries))


if __name__=="__main__":
    main()
