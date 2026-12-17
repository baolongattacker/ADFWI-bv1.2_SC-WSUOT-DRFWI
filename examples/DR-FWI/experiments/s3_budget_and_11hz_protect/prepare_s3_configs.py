"""S3 四组控制量、冻结数据及实际损失构造检查。仅写入 S3 目录。"""
from copy import deepcopy
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
S2 = HERE.parent/"formal_dw_56shot_multiscale"
sys.path.append(str(S2))
from formal_common import (ROOT, FROZEN, BANDS, BASE, HOLD, SEED, UUIDS, bind, now,
                           environment, verify_bundle)
import prepare_formal_configs as s2
from workflow.config import load_config, resolve_stages

NAMES = ["s3_f1_ws_l2","s3_f5_budget","s3_f5_11hz_protect","s3_v2rho_11hz_protect"]
QUEUES = [NAMES[::2],NAMES[1::2]]
REFERENCES = {"s2_f1":s2.NAMES[1],"s2_f5":s2.NAMES[5]}
SAFE, DCT = s2.SAFE, s2.DCT
WS_V2_8P5 = dict(SAFE,frequencies=[3.,5.,7.5],per_band_matched=True,rho_ref=.035)
WS_V2_11HZ = dict(SAFE,frequencies=[3.5,6.5,10.],per_band_matched=True,rho_ref=.035)
WS_V2RHO_8P5 = dict(SAFE,frequencies=[3.5,5.5,7.5],J=7,epsilon=.00844835,rho=.04,time_bin=76)
PLAN = [
    ("stage_1a_low","band_8p5",80,[3.,5.],[16.,12.,8.,4.,2.]),
    ("stage_1b_low","band_8p5",60,[1.6,2.4],[6.,4.,2.,1.,.5]),
    ("stage_2_11hz","band_11",60,[1.,1.5],[4.,2.5,1.5,.75]),
    ("stage_3_15hz","band_15",80,[.8,1.2],[3.,2.,1.,.5])]
LOSSES = [
    ["ws_l2","ws_l2","l2_peak","l2_peak"],
    ["ws_duot","hybrid","l2_peak","l2_peak"],
    ["ws_duot","hybrid","hybrid","l2_peak"],
    ["ws_duot","hybrid","hybrid","l2_peak"]]


def config_for(name):
    """由组名生成完整工作流配置，频率 Hz，平滑单位格，首步 RMS 单位 m/s。"""
    i = NAMES.index(name)
    cfg = s2.config_for(s2.NAMES[1 if i==0 else 5],12,16)
    cfg["training"].update(memory_soft_limit_fraction=.75,memory_hard_limit_fraction=.85)
    for j,(label,key,n,sigma,targets) in enumerate(PLAN):
        stage = dict(name=label,file=key,band_hz=BANDS[key],updates=n,grad_sigma_zx=sigma,
                     first_step_rms_targets_m_s=targets,eta_min_fraction=.25,loss_type=LOSSES[i][j])
        if j<2:
            stage["ws_config"] = WS_V2RHO_8P5 if i==3 else WS_V2_8P5
        if stage["loss_type"]=="hybrid":
            if j==2:
                stage["ws_config"] = WS_V2_11HZ
            stage["hybrid_calibration"] = dict(mode="grad_norm_ratio",target_ratio=.25 if j==1 else .5,
                                               schedule=[0.,2.5 if j==1 else 2.])
        cfg["stages"][j] = stage
    return deepcopy(cfg)


def sources():
    """返回 S2 依赖、工作流和 S3 入口的工作树 SHA-256。"""
    from workflow.data_io import sha256
    paths = [*HERE.glob("*.py"),HERE/"launch_s3_dual_gpu.sh"]
    return {**s2.sources(),**{str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}}


def main():
    """逐组复读 YAML，核对相邻对照及设备，构建不同阶段，不执行正演或更新。"""
    from dispatch import inventory
    dest = HERE/"controls.json"
    if dest.exists():
        raise FileExistsError(dest)
    cards = inventory()
    print(now(),cards,flush=True)
    torch = bind(UUIDS[0])
    from workflow.data_io import load_data,read_json,require,save_json,sha256
    from workflow.model_loss import build_stage,resolve_ws_params
    old = read_json(S2/"controls.json")
    bundle = verify_bundle()
    require(old["passed"] and bundle==old["bundle"] and old["sources"]==s2.sources()
            and old["selected"]==[12,16] and old["holdout_ws"]==SAFE,"S2 冻结输入或基线变化")
    print("Verified",bundle,flush=True)
    manifest = read_json(FROZEN/"manifest.json")
    require(manifest["dx_m"]==manifest["dz_m"]==12.5 and manifest["dt_s"]==.001
            and manifest["shape_zx"]==[221,601] and manifest["water_rows"]==37,"采样或水层不符")
    configs,actual,ws,checks = {},{},{},[]
    common = None
    for i,name in enumerate(NAMES):
        cfg = config_for(name)
        path = HERE/"configs"/(name+".yaml")
        if not path.exists():
            with path.open("x") as stream:
                json.dump(cfg,stream,indent=2)
                stream.write("\n")
        parsed = load_config(path,training=True)
        stages = resolve_stages(parsed)
        require(parsed==cfg and sum(s["updates"] for s in stages)==parsed["training"]["updates"]==280
                and [s["loss_type"] for s in stages]==LOSSES[i],"配置复读失败")
        control = deepcopy(parsed)
        for j,s in enumerate(control["stages"]):
            for field in ("loss_type","ws_config","hybrid_calibration"):
                s.pop(field,None)
            stage = stages[j]
            if stage["loss_type"]!="l2_peak":
                options = stage["ws_config"]
                require(all(options[k]==v for k,v in SAFE.items()),"WS 数值底座变化")
                ws[f"{name}/{j}"] = resolve_ws_params(.001,5501,stage["band_hz"],options)
        if common is None:
            common = control
        require(common==control,"跨组控制量不一致")
        configs[name],actual[name] = sha256(path),stages
        print(name,LOSSES[i],flush=True)
    a,b,c,d = [actual[k] for k in NAMES]
    require(a[2:]==b[2:] and b[:2]==c[:2] and b[3]==c[3] and c[2:]==d[2:]
            and all(dict(c[j],ws_config=WS_V2RHO_8P5)==d[j] for j in (0,1))
            and c[2]["ws_config"]==WS_V2_11HZ and a[0]["ws_config"]==a[1]["ws_config"]==WS_V2_8P5,
            "目标函数差异越界")
    for key,hz in BANDS.items():
        require(manifest["bands"][key]["file"]=="bands/"+key+".npz" and
                manifest["bands"][key]["nt"]==5501,"频带清单不符")
        data = load_data(BASE,stage=dict(file=key,band_hz=hz))
        require((data["holdout_ids"]-1).tolist()==HOLD and data["ids"].size==48 and data["mask"].all()
                and data["obs"].shape==(48,5501,151),"炮道或采样不符")
        for name,stages in actual.items():
            for stage in stages:
                if stage["file"]!=key or stage in checks:
                    continue
                prop,network,loss = build_stage(config_for(name),data,data["data"]["start"],"cuda:0",stage=stage)
                require(loss.loss_type==stage["loss_type"] and (loss.ws is None)==(stage["ws_config"] is None),
                        "损失实例与配置不符")
                print("build_stage OK",name,stage["name"],type(loss.ws).__name__,flush=True)
                checks.append(stage)
                del prop,network,loss
        del data
        torch.cuda.empty_cache()
    refs = {name:sha256(S2/"runs"/folder/"formal_eval.json") for name,folder in REFERENCES.items()}
    save_json(dest,dict(passed=True,seed=SEED,configs=configs,common=common,resolved=actual,ws_params=ws,
              build_stage_checks=checks,queues=QUEUES,uuids=UUIDS,inventory=cards,sources=sources(),bundle=bundle,
              environment=environment(),holdout_ws=SAFE,holdout_indices=HOLD,s2_eval_sha256=refs,
              s2_controls_sha256=sha256(S2/"controls.json")))
    print("S3 preflight passed",len(checks),"distinct stages")


if __name__=="__main__":
    main()
