"""固定 6 组 4 阶段的实验设计，JSON 子集 YAML 由工作流复读。"""
from copy import deepcopy
import json
from formal_common import (HERE, ROOT, DR, BASE, BANDS, RESULTS, UUIDS, SEED, HOLD,
                           environment, verify_bundle)
from workflow.config import load_config, resolve_stages

NAMES = ["f0_l2_peak","f1_ws_l2_perband","f2_ws_duot_base","f3_ws_duot_v2","f4_hybrid_base","f5_hybrid_v2_delayed"]
QUEUES = [[NAMES[i] for i in ids] for ids in ((0,2,5),(1,3,4))]
SAFE = dict(tolerance=1e-5,relative_tolerance=True,cache_observed=True,chunk_size=1024,symmetric_self=True)
PER = dict(SAFE,frequencies=[3.,5.,7.5],per_band_matched=True,rho_ref=.035)
PLAN = [
    ("stage_1a_low","band_8p5",80,[2.4,3.6],[4.,3.,2.,1.,.5],.35),
    ("stage_1b_low","band_8p5",60,[1.6,2.4],[2.5,2.,1.,.5],.30),
    ("stage_2_11hz","band_11",60,[1.,1.5],[2.,1.,.5,.25],.30),
    ("stage_3_15hz","band_15",80,[.8,1.2],[2.,1.,.5,.25],.25)]
DCT = [">800","400–800","200–400","100–200","50–100","<50"]
CANDIDATES = [[24,8],[24,12],[24,16],[16,8],[16,12],[12,16]]


def config_for(name,batch,segments):
    """输入组名、每批炮数和分段数，返回独立配置，速度 m/s、频率 Hz、平滑单位网格。"""
    i = NAMES.index(name)
    tr = dict(loss_type="l2_peak",parameterization="grid",center_sediment=False,updates=280,
              batch_size=batch,checkpoint_segments=segments,allow_segment_fallback=False,
              lr=2.,adam_eps=1e-8,betas=[.9,.95],scheduler_type="cosine",decay_every=1,decay=1.,
              subsequent_guard=True,guard_config=dict(max_rms=35.,max_p99=100.,max_clip=.05,max_retries=5,
                                                       backoff=.5,max_loss_multiple=1.25),
              memory_soft_limit_fraction=.85,memory_hard_limit_fraction=.92)
    stages = []
    for k,(label,key,n,sigma,targets,floor) in enumerate(PLAN):
        s = dict(name=label,file=key,band_hz=BANDS[key],updates=n,grad_sigma_zx=sigma,
                 first_step_rms_targets_m_s=targets,eta_min_fraction=floor,loss_type="l2_peak")
        if k<2 and i:
            s.update(loss_type="ws_l2" if i==1 else "ws_duot",ws_config=PER if i in (1,3,5) else SAFE)
            if i==4 or (i==5 and k==1):
                schedule = [[.5,1.5],[1.,2.5]][k] if i==4 else [0.,2.5]
                s.update(loss_type="hybrid",hybrid_calibration=dict(mode="grad_norm_ratio",target_ratio=.25,
                                                                     schedule=schedule))
        stages.append(s)
    return deepcopy(dict(BASE,training=tr,stages=stages,diagnostics=dict(every=10,save_waveforms=True,gradient_step=1)))


def sources():
    """返回实验入口及实际工作树传播、损失和训练代码的 SHA-256。"""
    from workflow.data_io import sha256
    paths = [*HERE.glob("*.py"),HERE/"launch_overnight.sh",*(DR/"workflow").glob("*.py"),
             DR/"marmousi_working_window_common.py",ROOT/"ADFWI/fwi/misfit/ws_duot.py"]
    paths += [ROOT/"ADFWI"/k for k in ("propagator/acoustic_propagator.py","propagator/acoustic_deepwave.py",
                                         "model/acoustic_model.py","dip/dip_acoustic_model.py")]
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}


def choose(rows):
    """两阶段各两步均满足 80% 上限后，最小化两个热步的总时间，单位秒。"""
    if [r["pair"] for r in rows]!=CANDIDATES:
        raise ValueError("候选组合不完整")
    valid = [r for r in rows if len(r["stages"])==2 and all(
        len(s["steps"])==2 and max(x["peak_reserved_fraction"] for x in s["steps"])<=.8 for s in r["stages"])]
    if not valid:
        raise RuntimeError("无候选通过 80% 门禁")
    return min(valid,key=lambda r:sum(s["steps"][1]["seconds"] for s in r["stages"]))["pair"]


def main():
    """验证探测来源、三频带及每个解析阶段，保存全组共同控制量和配置指纹。"""
    from workflow.data_io import read_json,require,save_json,sha256,load_data
    from workflow.model_loss import resolve_ws_params
    dest = HERE/"controls.json"
    require(not dest.exists(),"保留已有控制清单")
    hashes = verify_bundle()
    probe = RESULTS/"probe_report.json"
    report = read_json(probe)
    require(report["script_sha256"]==sha256(HERE/"probe_a10_throughput.py") and report["uuid"]==UUIDS[0],
            "探测入口或物理设备变化")
    pair = choose(report["candidates"])
    require(report["selected"]==pair and report["bundle"]==hashes and report["passed"],"探测来源变化")
    configs,actual,ws = {},{},{}
    base = None
    for i,name in enumerate(NAMES):
        cfg = config_for(name,*pair)
        path = HERE/"configs"/(name+".yaml")
        if not path.exists():
            with path.open("x") as f:
                json.dump(cfg,f,indent=2)
                f.write("\n")
        parsed = load_config(path,training=True)
        require(parsed==cfg and sum(s["updates"] for s in cfg["stages"])==280,"配置变化")
        stages = resolve_stages(parsed)
        actual[name] = stages
        common = deepcopy(parsed)
        for k,s in enumerate(common["stages"][:2]):
            for field in ("loss_type","ws_config","hybrid_calibration"):
                s.pop(field,None)
            if i:
                ws[f"{name}/{k}"] = resolve_ws_params(.001,5501,stages[k]["band_hz"],stages[k]["ws_config"])
        if base is None:
            base = common
        require(common==base and all(s["loss_type"]=="l2_peak" and s["ws_config"] is None
                                     for s in stages[2:]),"跨组控制不一致")
        configs[name] = sha256(path)
        print(name,[s["loss_type"] for s in stages],flush=True)
    require(actual[NAMES[3]][0]==actual[NAMES[5]][0],"F3/F5 首阶段不一致")
    default = ws[NAMES[2]+"/0"]
    require(tuple(default["frequencies"])==(4.4,6.4,8.) and default["J"]==8 and abs(default["rho"]-.330)<.0001,
            "默认 WS 尺度不符")
    for k in (0,1):
        require(ws[f"{NAMES[2]}/{k}"]==ws[f"{NAMES[4]}/{k}"]==default and
                ws[f"{NAMES[1]}/{k}"]==ws[f"{NAMES[3]}/{k}"]==ws[f"{NAMES[5]}/{k}"],"低频标定不一致")
    for key,hz in BANDS.items():
        b = load_data(BASE,stage=dict(file=key,band_hz=hz))
        require((b["holdout_ids"]-1).tolist()==HOLD and b["ids"].size==48 and b["mask"].all(),"炮划分异常")
    save_json(dest,dict(passed=True,seed=SEED,configs=configs,common=base,resolved=actual,ws_params=ws,
                        queues=QUEUES,uuids=UUIDS,probe_sha256=sha256(probe),selected=pair,
                        sources=sources(),bundle=hashes,environment=environment(),holdout_ws=SAFE,
                        holdout_indices=HOLD))
    print("validated",pair)


if __name__=="__main__":
    main()
