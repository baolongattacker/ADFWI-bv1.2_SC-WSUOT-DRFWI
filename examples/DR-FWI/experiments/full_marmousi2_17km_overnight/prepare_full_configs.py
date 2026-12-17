"""复用 S3 的频带、损失和优化器，仅替换本次网格、预算和护栏。"""
import json
from copy import deepcopy
from full_common import HERE, ROOT, DR, RESULTS, ARMS, PARTS, S3, FROZEN, SEED, base, environment
from workflow.config import load_config, resolve_stages
from workflow.data_io import read_json, require, save_json, sha256

PROBE = RESULTS/"probe_full_report.json"
SAFE = dict(tolerance=1e-5,relative_tolerance=True,cache_observed=True,chunk_size=1024,symmetric_self=True)


def config(arm,part,pair,steps,*,probe=False):
    """按臂、网格、批量与分段、四段步数返回工作流配置，探测固定使用解析初模。"""
    src = load_config(S3,training=True)
    stages = src["stages"]
    require([s["loss_type"] for s in stages]==["ws_duot","hybrid","hybrid","l2_peak"],"S3 损失变化")
    for i,s in enumerate(stages):
        s["updates"] = steps[i]
        if i<2:
            s["grad_sigma_zx"] = [v/2 for v in s["grad_sigma_zx"]]
            s["first_step_rms_targets_m_s"] = [[18.,14.,10.,6.,4.],[6.,4.,2.,1.]][i]
        if i<3:
            expected = dict(SAFE,frequencies=[3.,5.,7.5] if i<2 else [3.5,6.5,10.],
                            per_band_matched=True,rho_ref=.035)
            require(s["ws_config"]==expected,"S3 WS 标定变化")
        if arm==ARMS[0]:
            s.update(loss_type="l2_peak")
            s.pop("ws_config",None)
            s.pop("hybrid_calibration",None)
    selected = stages[2*part:2*part+2]
    tr = dict(src["training"],updates=sum(s["updates"] for s in selected),batch_size=pair[0],
              checkpoint_segments=pair[1],memory_soft_limit_fraction=.82,memory_hard_limit_fraction=.90)
    hi = read_json(RESULTS/"source.json")["vp_bounds_m_s"][1]
    cfg = dict(base(part,hi),stages=selected,training=tr,diagnostics=dict(every=10,gradient_step=1,save_waveforms=False))
    if part and not probe:
        cfg["initial_vp"] = str((HERE/"runs"/arm/"handoff_25m_to_12p5m.npy").relative_to(ROOT))
    return cfg


def fingerprints():
    """核对双归档验收，返回清单和 QC 的 SHA256，压力文件另由 load_data 校验。"""
    result = {}
    for p in FROZEN:
        qc = read_json(p/"qc_report.json")
        require(qc["passed"] and qc["manifest_sha256"]==sha256(p/"manifest.json"),"冻结 QC 未通过")
        result[p.name] = [qc["manifest_sha256"],sha256(p/"qc_report.json")]
    return result


def sources():
    """返回实验脚本及依赖源码指纹，禁止运行时静默换配方。"""
    files = [*HERE.glob("*.py"),*HERE.glob("*.sh"),S3,* (DR/"workflow").glob("*.py"),
             ROOT/"ADFWI/propagator/acoustic_deepwave.py",ROOT/"ADFWI/fwi/misfit/ws_duot.py",
             HERE.parent/"formal_dw_56shot_multiscale/formal_common.py"]
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(files)}


def main():
    """据实测锁定两臂四份配置，复读并逐项验证非损失控制量。"""
    from workflow.model_loss import resolve_ws_params
    report = read_json(PROBE)
    require(report["passed"] and report["bundles"]==fingerprints() and report["estimate_s"]<=11.2*3600,
            "探测未通过，禁止锁定")
    ctrl = dict(runtime=environment(),seed=SEED,allow_tf32=False,configs={},ws={},sources=sources(),
                bundles=fingerprints(),probe_sha256=sha256(PROBE))
    for part,suffix in enumerate(PARTS):
        common = []
        for arm in ARMS:
            cfg = config(arm,part,report["selected"][part],report["steps"])
            path = HERE/"configs"/f"{arm}_{suffix}.yaml"
            if not path.exists():
                with path.open("x") as stream:
                    json.dump(cfg,stream,indent=2)
                    stream.write("\n")
            parsed = load_config(path,training=True)
            require(parsed==cfg,"配置复读异常")
            ctrl["configs"][path.name] = sha256(path)
            control = deepcopy(parsed)
            control.pop("initial_vp",None)
            for stage in control["stages"]:
                for key in ("loss_type","ws_config","hybrid_calibration"):
                    stage.pop(key,None)
            common.append(control)
            for s in resolve_stages(parsed):
                if s["ws_config"]:
                    ctrl["ws"][s["name"]] = resolve_ws_params([.002,.001][part],[4501,9001][part],
                                                               s["band_hz"],s["ws_config"])
        require(common[0]==common[1],"两臂共享参数不一致")
    require(not (HERE/"controls.json").exists(),"已有锁定配置")
    save_json(HERE/"controls.json",dict(ctrl,passed=True))
    print("configs validated",report["steps"],report["selected"])


if __name__=="__main__":
    main()
