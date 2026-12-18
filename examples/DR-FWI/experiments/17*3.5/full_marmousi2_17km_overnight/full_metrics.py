"""全尺寸指标。所有正式报告统一在 12.5 m 网格、非水层上计算。"""
import numpy as np
from full_common import FROZEN, BANDS, HOLD, now
from workflow.data_io import require, read_json, load_data
from workflow.evaluate import paper_model_metrics, holdout_fields
from workflow.model_loss import _build_ws_misfit, resolve_ws_params
from prepare_full_configs import SAFE

DEPTH = ["0.45–1.0","1.0–1.5","1.5–2.0","2.0–2.5","2.5–3.0","3.0–3.5"]


def inputs():
    """读取细网真值、解析初模 [z,x] 和速度上下界，单位 m/s。"""
    with np.load(FROZEN[1]/"models_and_geometry.npz") as m:
        return m["vp_true"],m["vp_start"],read_json(FROZEN[1]/"manifest.json")["vp_bounds_m_s"]


def refine(vp,truth,bounds):
    """将粗网 Vp 双线性插值到 2:1 嵌套节点，限幅、复冻水层并检查公共节点。"""
    require(vp.shape==(141,681) and truth.shape==(281,1361) and np.isfinite(vp).all()
            and bounds[0]<=vp.min()<=vp.max()<=bounds[1],"粗网模型异常")
    out = np.empty(truth.shape,np.float32)
    out[::2,::2] = vp
    out[::2,1::2] = .5*(vp[:,:-1]+vp[:,1:])
    out[1::2] = .5*(out[:-1:2]+out[2::2])
    np.clip(out,*bounds,out=out)
    out[:37] = truth[:37]
    np.testing.assert_array_equal(out[::2,::2],vp)
    return out


def measure(vp,truth,initial):
    """返回细网区域、深度、速度异常体、正交 DCT-II 误差和净位移，单位 m/s。"""
    require(vp.shape==truth.shape==(281,1361) and np.isfinite(vp).all() and
            np.array_equal(vp[:37],truth[:37]),"评测网格或水层变化")
    x,z = np.arange(1361)*12.5,np.arange(281)*12.5
    X,Z = x[None,:],z[:,None]
    sed = np.broadcast_to(Z>450,truth.shape)
    deep = sed & (Z>=2500)
    masks = dict(sediment=sed,core=sed&(X>=2000)&(X<=15000)&(Z<=2500),deep=deep,
                 deep_left=deep&(X<3000),deep_center=deep&(X>=3000)&(X<=14000),deep_right=deep&(X>14000),
                 high=sed&(truth>=4000),low=sed&(truth<1400))
    err = vp.astype(float)-truth
    def stats(keep):
        """输入物理掩码，输出节点数、RMSE 和预测减真值的有符号偏差。"""
        values = err[keep]
        return dict(n=values.size,rmse=float(np.sqrt(np.mean(values**2))),bias=float(values.mean()))
    regions = {k:stats(v) for k,v in masks.items() if v.any()}
    bounds = [450,1000,1500,2000,2500,3000,3500]
    layers = {k:stats(sed&(Z>=a)&((Z<b) if b<3500 else (Z<=b)))
              for k,a,b in zip(DEPTH,bounds[:-1],bounds[1:],strict=True)}
    require(sum(d["n"] for d in layers.values())==sed.sum(),"深度分层未闭合")
    spec = paper_model_metrics(vp,truth,x,z,sed)
    dct = spec["wavelength_rmse_m_s"]
    return dict(regions=regions,depth=layers,dct=dct,parseval_m2_s2=spec["parseval_difference_m2_s2"],
                long_rmse=float(np.hypot(dct[">800"],dct["400–800"])),
                net_rms=float(np.sqrt(np.mean((vp[sed].astype(float)-initial[sed])**2))))


def holdout(cfg,models,entries):
    """为每个阶段终模补充三频带留出结果，按 S3 固定标定及有效道求和计算 WS。"""
    import torch
    params = {}
    for key,hz in BANDS.items():
        print(now(),"holdout",key,flush=True)
        stage = dict(file=key,band_hz=hz)
        b = load_data(cfg,stage=stage)
        np.testing.assert_array_equal(b["holdout_ids"]-1,HOLD)
        ref,predict = holdout_fields(cfg,b,"cuda:0",stage=stage)
        mask = b["holdout_mask"]
        params[key] = resolve_ws_params(.001,9001,hz,SAFE)
        ws = _build_ws_misfit(.001,9001,hz,torch.as_tensor(mask,device="cuda:0"),SAFE)
        den = np.array([np.sum(x.astype(float)**2) for x in ref])
        require((den>0).all(),"留出炮无能量")
        for entry,vp in zip(entries,models,strict=True):
            pred = predict(vp)
            num = np.array([np.sum((x.astype(float)-y)**2) for x,y in zip(pred,ref,strict=True)])
            scores = []
            with torch.no_grad():
                for ids in np.array_split(np.arange(12),6):
                    val = ws.trace_losses(torch.as_tensor(pred[ids],device="cuda:0"),
                                          torch.as_tensor(ref[ids],device="cuda:0"),shot_index=ids)
                    scores.extend(val.double().sum(1).cpu().tolist())
            require(np.isfinite(scores).all() and np.isfinite(num).all(),"留出误差非有限")
            shots = [dict(index_0based=s,x_m=float(b["holdout"]["source_x"][i]*12.5),
                         valid=int(mask[i].sum()),relative_l2=float(np.sqrt(num[i]/den[i])),ws_duot=scores[i])
                     for i,s in enumerate(HOLD)]
            entry["holdout"][key] = dict(relative_l2=float(np.sqrt(num.sum()/den.sum())),
                                         ws_duot=sum(scores),per_shot=shots)
        del ws,predict,b
    return params
