"""S2/S3 共用的模型恢复与位移统计，输入数组按 [z,x] 排列。"""
import numpy as np

EDGES = [462.5,1000,1500,2000,2500,2750]
LAYERS = [f"{a:g}-{b:g}" for a,b in zip(EDGES,EDGES[1:])]
UPPER = "462.5-2500"
FAST = ["right_fast","bottom_right_fast"]
MOTION = ["cumulative_update_rms_m_s","net_displacement_rms_m_s","direction_cosine"]


def measure(vp,start,truth,x,z,row):
    """由阶段 Vp、初模、真值 (m/s)、坐标 (m) 和最后一步日志计算分层误差及沉积域方向余弦。"""
    X,Z = np.meshgrid(x,z)
    sediment = Z>=EDGES[0]
    masks = {}
    for label,lo,hi in zip(LAYERS,EDGES[:-1],EDGES[1:],strict=True):
        masks[label] = (Z>=lo)&((Z<=hi) if hi==EDGES[-1] else (Z<hi))
    np.testing.assert_array_equal(sum(masks.values()),sediment)
    masks[UPPER] = sediment & (Z<2500)
    vp,start,truth = (a.astype(np.float64) for a in (vp,start,truth))
    err = vp-truth
    depth = {k:dict(nodes=int(m.sum()),rmse_m_s=float(np.sqrt(np.mean(err[m]**2))),
                    bias_m_s=float(err[m].mean())) for k,m in masks.items()}
    # 同时保留题设全深度条件及 S2 诊断限定底部 250 m 的高速体。
    right = (X>3750)&(truth>=4000)
    fast = {}
    for key,m in zip(FAST,[right,right&(Z>=2500)],strict=True):
        fast[key] = dict(nodes=int(m.sum()),true_mean_m_s=float(truth[m].mean()),
                         initial_mean_m_s=float(start[m].mean()),mean_m_s=float(vp[m].mean()),
                         change_m_s=float((vp[m]-start[m]).mean()),bias_m_s=float(err[m].mean()),
                         rmse_m_s=float(np.sqrt(np.mean(err[m]**2))))
    # 日志给出最后一步对该步剩余真值扰动的余弦，另计初模至当前模型的总体方向。
    delta,target = (vp-start)[sediment],(truth-start)[sediment]
    norm = np.linalg.norm(delta)*np.linalg.norm(target)
    motion = {k:row[k] for k in MOTION}
    motion["net_direction_cosine"] = float(delta@target/norm) if norm else None
    np.testing.assert_allclose(motion["net_displacement_rms_m_s"],np.sqrt(np.mean(delta**2)),rtol=1e-6)
    return dict(depth=depth,fast=fast,motion=motion)
