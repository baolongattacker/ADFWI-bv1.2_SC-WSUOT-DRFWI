"""锁定探测结论，核对六组预算，写出新增两组 YAML 和控制清单。"""
from copy import deepcopy
import json
import numpy as np
from s3a_common import (HERE, S3, ROOT, UUIDS, NAMES, ORDER, PROBE, SEED, HOLD, BANDS, old, bind,
                        environment, config_for, resolve_stages, load_config, verify_old)
from probe_ckpt1 import choose

EXECUTION = ("batch_size","checkpoint_segments","memory_soft_limit_fraction","memory_hard_limit_fraction")


def sources():
    """返回 S3-A、原 S3、工作流及建模依赖相对仓库根路径的 SHA-256。"""
    from workflow.data_io import sha256
    paths = [*HERE.glob("*.py"), HERE/"launch_s3a_dual_gpu.sh"]
    return {**old.sources(),**{str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}}


def common_controls(cfg):
    """分离阶段目标函数及四项执行设置，保留全部跨组公共配置。"""
    common = deepcopy(cfg)
    for stage in common["stages"]:
        for key in ("loss_type","hybrid_calibration","ws_config"):
            stage.pop(key,None)
    execution = {k:common["training"].pop(k) for k in EXECUTION}
    return common,execution


def main():
    """验证配置、数据、环境及损失实例，输出频率 Hz、速度 m/s、平滑网格数与指纹。"""
    from dispatch import inventory
    cards = inventory()
    torch = bind(UUIDS[0])
    from workflow.data_io import require,read_json,save_json,sha256,load_data
    from workflow.model_loss import resolve_ws_params,build_stage
    path = HERE/"controls.json"
    if path.exists():
        raise FileExistsError(path)
    ctrl = verify_old()
    report = read_json(PROBE)
    pair = choose(report["candidates"])
    env = environment()
    require(report["passed"] and report["selected"]==pair and report["uuid"]==UUIDS[0]
            and report["bundle"]==ctrl["bundle"] and report["environment"]["seed"]==SEED
            and report["environment"]["tf32"] is False and ctrl["environment"]["tf32"] is False
            and env["packages"]==ctrl["environment"]["packages"]==report["environment"]["packages"]
            and all(sha256(HERE/k)==v for k,v in report["sources"].items()),"探测或环境漂移")
    common,base_execution = common_controls(ctrl["common"])
    require(common["training"]["updates"]==sum(s["updates"] for s in common["stages"])==280
            and [s["updates"] for s in common["stages"]]==[80,60,60,80],"预算不符")
    configs,resolved,execution,previous = {},{},{},{}
    for name in ORDER:
        p = (HERE if name in NAMES else S3)/"configs"/(name+".yaml")
        if name in NAMES:
            cfg = config_for(name,pair)
            if not p.exists():
                with p.open("x") as stream:
                    json.dump(cfg,stream,indent=2)
                    stream.write("\n")
        else:
            cfg = old.config_for(name)
            previous[name] = sha256(S3/"runs"/name/"s3_eval.json")
        parsed = load_config(p,training=True)
        shared,execution[name] = common_controls(parsed)
        require(parsed==cfg and common==shared,"公共配置不一致 "+name)
        if name not in NAMES:
            require(execution[name]==base_execution,"历史执行设置漂移")
        configs[name],resolved[name] = sha256(p),resolve_stages(parsed)
        print(name,execution[name],[s["loss_type"] for s in resolved[name]],flush=True)
    f0,f2 = [resolved[n] for n in NAMES]
    require(execution[NAMES[0]]==execution[NAMES[1]] and f0[2:]==f2[2:] and
            all(s["loss_type"]=="l2_peak" and s["ws_config"] is None for s in f0) and
            all(s["loss_type"]=="ws_duot" and s["ws_config"]==old.SAFE for s in f2[:2])
            and f2[::3]==report["stages"],"目标函数或探测阶段不匹配")
    ws = resolve_ws_params(.001,5501,f2[0]["band_hz"],old.SAFE)
    np.testing.assert_allclose(ws["frequencies"],[4.4,6.4,8.0],rtol=0,atol=1e-10)
    np.testing.assert_allclose([ws["epsilon"],ws["rho"]],[.01320054,.33001358],rtol=0,atol=5.1e-9)
    require(ws["J"]==8 and ws["time_bin"]==69,"默认 WS 参数不符")
    print("WS",ws,flush=True)
    checks = []
    for key,hz in BANDS.items():
        b = load_data(config_for(NAMES[0],pair),stage=dict(file=key,band_hz=hz))
        require(b["ids"].tolist()==report["train_ids"] and (b["holdout_ids"]-1).tolist()==HOLD
                and b["obs"].shape==(48,5501,151) and b["mask"].all(),"训练与留出划分不符")
        for name in NAMES:
            for s in resolved[name]:
                if s["file"]!=key:
                    continue
                prop,net,loss = build_stage(config_for(name,pair),b,b["data"]["start"],"cuda:0",stage=s)
                require(loss.loss_type==s["loss_type"] and (loss.ws is None)==(s["ws_config"] is None),
                        "损失实例错误")
                checks.append([name,s["name"],loss.loss_type])
                del prop,net,loss
        del b
        torch.cuda.empty_cache()
    save_json(path,dict(passed=True,environment=env,inventory=cards,seed=SEED,tf32=False,selected=pair,
              common=common,execution=execution,configs=configs,resolved=resolved,ws_params=ws,
              build_stage_checks=checks,arms=NAMES,order=ORDER,uuids=UUIDS,sources=sources(),
              s3_controls_sha256=sha256(S3/"controls.json"),s3_eval_sha256=previous,
              probe_sha256=sha256(PROBE),bundle=ctrl["bundle"],train_ids=report["train_ids"],
              holdout_indices=HOLD,holdout_ws=old.SAFE))
    print("S3-A verified",pair,len(checks),"stage checks")


if __name__=="__main__":
    main()
