"""只读双网格归档，在不变更门禁和振幅的条件下分解跨网格差异。"""
import numpy as np
from full_common import FROZEN, RESULTS, HOLD
from workflow.data_io import read_json, save_json, require
from full_metrics import inputs, measure, refine


def audit():
    """检查嵌套、解析初模与四炮振幅比例，返回原误差及最小二乘缩放后的剩余差。"""
    q = [read_json(d/"qc_report.json") for d in FROZEN]
    require(all(x["passed"] for x in q),"归档未通过")
    with np.load(FROZEN[0]/"models_and_geometry.npz") as c,np.load(FROZEN[1]/"models_and_geometry.npz") as f:
        for key in ("vp_true","vp_start","rho"):
            np.testing.assert_array_equal(c[key],f[key][::2,::2])
        for key in ("source_x","source_z","receiver_x","receiver_z"):
            np.testing.assert_array_equal(2*c[key],f[key])
        for key in ("train_indices","holdout_indices"):
            np.testing.assert_array_equal(c[key],f[key])
        np.testing.assert_array_equal(c["holdout_indices"],HOLD)
        offset_mask = 25*abs(c["source_x"][:,None]-c["receiver_x"])<=11000
        vp0 = c["vp_start"]
    truth,start,bounds = inputs()
    stats = measure(start,truth,start)
    interpolated = refine(vp0,truth,bounds)
    ids = q[0]["cross_grid"]["indices"]
    with np.load(FROZEN[0]/"bands/band_8p5.npz") as c,np.load(FROZEN[1]/"bands/band_8p5.npz") as f:
        np.testing.assert_array_equal(c["mask"],offset_mask)
        np.testing.assert_array_equal(f["mask"],offset_mask)
        np.testing.assert_array_equal(c["wavelet"],f["wavelet"][::2])
        a,b = c["obs"][ids],f["obs"][ids,::2]
    # 同一批有效道上一次性拟合单一比例因子，严禁用它重写观测或改变分支判定。
    x,y = [v.transpose(0,2,1)[offset_mask[ids]].astype(float).ravel() for v in (a,b)]
    alpha = float((x@y)/(x@x))
    result = dict(nested=True,trace_count=int(offset_mask.sum()),initial=stats,
                  interpolated_initial_max_difference_m_s=float(abs(interpolated-start).max()),
                  sample=ids,coarse_source=q[0]["reference"],fine_source="12.5m/160",
                  raw_relative_l2=float(np.linalg.norm(x-y)/np.linalg.norm(y)),
                  norm_ratio=float(np.linalg.norm(x)/np.linalg.norm(y)),
                  scale_coarse_to_fine=alpha,
                  residual_after_scalar_fit=float(np.linalg.norm(alpha*x-y)/np.linalg.norm(y)))
    save_json(RESULTS/"grid_audit.json",result)
    print({k:v for k,v in result.items() if k!="initial"})
    for qc in q:
        print(qc["step_ratio"],qc["passed"],{k:round(v["relative_l2"],7) for k,v in qc["cpml"].items()})


if __name__=="__main__":
    audit()
