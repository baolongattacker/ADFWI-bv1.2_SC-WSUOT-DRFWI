"""第 27 炮只读诊断。重放初模单炮，终模只读存档，计算两套固定参数的逐道散度。"""
from prepare_configs import HERE, OLD, base, BANDS, SHOTS, UUIDS, bind, frozen_hashes
import numpy as np
from workflow.data_io import load_data, read_json, save_json, save_npz, sha256, require
from workflow.evaluate import holdout_fields
from marmousi_working_window_common import rel_l2_fp64
from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
import torch

R = HERE/"results"
LABELS = ["init","A0","A1","A2","A4","A6"]
WINDOWS = [(0,1.5),(1.5,3),(3,5.501)]


def ws_parts(pred, obs, params):
    """输入已处理压力 [模型,时间,道]，返回全记录和三窗独立 WS 散度 [4,模型,道]，单位 s²。"""
    values, checks = [], []
    for options in params.get("bands",[params]):
        ws = Misfit_WS_dUOT(dt=.001,**options)
        require(ws.pre_trace_normalize and not ws.trace_normalize and not ws.normalize_mass, "归一化变化")
        full = ws.trace_losses(pred,obs)
        state = ws._prepare_observed(obs)
        mass,t = ws.scattering_weights(pred/state["safe_peak"],amplitude_floor=state["floor_tensor"])
        a = (mass/state["obs_mass"]).clamp_min(1e-12).flatten(0,1)
        b = state["weights"]
        parts = [full]
        # 沿用全道观测峰值、总质量和完整 Morlet 支撑，按箱中心分窗，避免弱窗独立归一化。
        for lo,hi in WINDOWS:
            select = (t>=lo)&(t<hi)
            centers = t[select]
            cost = .5*(centers[:,None]-centers[None,:]).square()
            d = ws.divergence(a[:,select],b[:,select],cost)
            parts.append(d.reshape(*full.shape,-1).mean(-1))
            checks.append([options["frequencies"],lo,len(centers),ws.last_iterations,ws.last_relative_residual])
        values.append(torch.stack(parts))
    return torch.stack(values).mean(0).cpu().numpy(),checks


@torch.no_grad()
def main():
    """核对双频带归档与第 27 炮相对 L2，生成压力和 FP64 散度缓存。"""
    base.inventory()
    bind(UUIDS[0])
    ctrl = read_json(OLD/"controls.json")
    require(frozen_hashes()==ctrl["frozen_sha256"] and base.sources()==ctrl["source_sha256"],"冻结输入或实现变化")
    audit = dict(source_sha256=sha256(__file__),parent=sha256(OLD/"controls.json"),labels=LABELS,
                 initial="Deepwave single shot 27",predictions={},checks={},solver={})
    trajectory = read_json(OLD/"results/trajectories.json")
    for band,high,suffix in zip(BANDS,[8.5,15.],["","_15"]):
        cfg = dict(base.config_for(base.NAMES[4]),band_hz=[2.5,high])
        bundle = load_data(cfg)
        require(bundle["holdout_ids"].tolist()==SHOTS and bundle["obs_preprocessed"],"留出数据变化")
        for key in ["source_x","source_z"]:
            bundle["holdout"][key] = bundle["holdout"][key][2:3]
        for key in ["holdout_obs","holdout_direct","holdout_taper","holdout_mask"]:
            if bundle[key] is not None and bundle[key].shape[0]==4:
                bundle[key] = bundle[key][2:3]
        ref, predict = holdout_fields(cfg,bundle,"cuda:0")
        obs = ref[0]
        require(obs.shape==(5501,151) and (np.max(abs(obs),axis=0)>0).all(),"静音道或维度异常")
        fields = [predict(bundle["data"]["start"])[0]]
        for label in LABELS[1:]:
            name = base.NAMES[int(label[1])]
            out = OLD/"runs"/name
            path = out/"report"/("holdout_prediction"+suffix+".npz")
            digest = sha256(path)
            if not suffix:
                require(digest==read_json(out/"report/holdout_metrics.json")["prediction_sha256"],"预测指纹不符")
            audit["predictions"][str(path.relative_to(OLD))] = digest
            with np.load(path) as data, np.load(out/"artifacts/final_model.npz") as model:
                np.testing.assert_array_equal(data["shot_ids"],SHOTS)
                np.testing.assert_array_equal(data["band_hz"],cfg["band_hz"])
                np.testing.assert_array_equal(data["vp"],model["vp"])
                np.testing.assert_allclose(data["time_s"],np.arange(5501)*.001,atol=1e-6)
                fields.append(data["prediction"][2])
        for label,field in zip(LABELS,fields):
            name = base.NAMES[0 if label=="init" else int(label[1])]
            target = trajectory[name][0 if label=="init" else -1]["holdout"][band]["shot_27"]
            actual = rel_l2_fp64(field,obs)
            print(band,label,actual,target,flush=True)
            np.testing.assert_allclose(actual,target,rtol=1e-6,atol=1e-9)
            audit["checks"][band+label] = dict(actual=actual,archived=target)
        fields = np.stack(fields)
        results = {}
        for i in (2,4):
            # 固定 S1b-2 的 A2/A4 参数，15 Hz 数据同样沿用原频点。
            params = ctrl["resolved_ws"][base.NAMES[i]]
            syn = torch.as_tensor(fields,device="cuda",dtype=torch.float64)
            ref_t = torch.as_tensor(obs,device="cuda",dtype=torch.float64).expand_as(syn)
            results[f"ws_A{i}"],audit["solver"][band+f"_A{i}"] = ws_parts(syn,ref_t,params)
            require(np.isfinite(results[f"ws_A{i}"]).all(),"非有限 WS")
        save_npz(R/(band+"_shot27.npz"),obs=obs,pred=fields,labels=LABELS,**results)
    save_json(R/"shot27_audit.json",audit)


if __name__=="__main__":
    main()
