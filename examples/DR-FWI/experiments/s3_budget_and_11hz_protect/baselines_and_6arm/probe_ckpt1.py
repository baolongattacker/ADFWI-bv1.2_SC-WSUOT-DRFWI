"""固定 init_linear_fine，真实 48 炮冷、热各一次，不更新速度。"""
import time
import os
import numpy as np
from s3a_common import (HERE, PROBE, UUIDS, NAMES, PAIRS, HOLD, now, bind, environment,
                        config_for, resolve_stages, verify_old)


def measure(cfg,stage,b,entry,refs,baseline):
    """在同一阶段累计整批 dJ/dVp，记录耗时 s、显存字节、损失和沉积层相对误差。"""
    from workflow.model_loss import build_stage,objective
    from workflow.engine import _velocity
    from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot
    prop,net,loss = build_stage(cfg,b,b["data"]["start"],"cuda:0",stage=stage)
    obs = torch.as_tensor(b["obs"],device="cuda:0")
    _velocity(prop)
    tr = cfg["training"]
    for rep in ("cold","warm"):
        net.zero_grad(set_to_none=True)
        # 工作流钩子在平滑前采样物理梯度，保留工作流自身的平滑与水层处理。
        raw = torch.zeros_like(prop.model.vp)
        ws = loss.ws
        if ws is not None:
            hits,miss = ws.observation_cache_hits,ws.observation_cache_misses
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        value = objective(prop,loss,obs,tr,backward=True,network=net,gradient_vp=raw,
                          grad_sigma_zx=stage["grad_sigma_zx"],water_rows=b["water_rows"])
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        snap = cuda_memory_snapshot(torch.device("cuda:0"))
        grad = raw.cpu().numpy()[b["sediment"]].astype(np.float64)
        require(value>0 and np.isfinite(grad).all() and np.linalg.norm(grad)>0,"梯度或损失无效")
        key = (stage["name"],rep)
        if baseline:
            refs[key] = (value,grad,elapsed)
        v0,g0,t0 = refs[key]
        r = dict(step=rep,seconds=elapsed,shots_s=48/elapsed,speedup=t0/elapsed,loss=value,
                 grad_l2=float(np.linalg.norm(grad)),loss_rel_diff=abs(value-v0)/abs(v0),
                 grad_rel_l2_diff=float(np.linalg.norm(grad-g0)/np.linalg.norm(g0)),**snap)
        if ws is not None:
            r.update(cache_hits=ws.observation_cache_hits-hits,cache_misses=ws.observation_cache_misses-miss,
                     cache_max_entries=ws.cache_max_entries)
        entry["steps"].append(r)
        print(now(),stage["name"],rep,f'{elapsed:.3f}s {snap["peak_reserved_fraction"]:.3%}',r["loss_rel_diff"],
              r["grad_rel_l2_diff"],"hits",r.get("cache_hits"),flush=True)
        del raw
    for k in ("peak_reserved_fraction","peak_allocated_bytes","loss_rel_diff","grad_rel_l2_diff"):
        entry[k] = max(r[k] for r in entry["steps"])


def choose(rows):
    """按两阶段冷、热步最差误差和显存、热步总吞吐提速选型，返回每批炮数和分段数。"""
    if [r["pair"] for r in rows]!=PAIRS:
        raise ValueError("候选不完整")
    valid = []
    for row in rows:
        stages = row["stages"]
        if [s["name"] for s in stages]!=["stage_1a_low","stage_3_15hz"]:
            raise ValueError("阶段不完整")
        row["eligible"] = False
        if any(s["oom"] or len(s["steps"])!=2 for s in stages):
            if row is rows[0]:
                raise RuntimeError("参照测量不完整")
            continue
        t = sum(s["steps"][1]["seconds"] for s in stages)
        row["warm_total_s"] = t
        speed = rows[0]["warm_total_s"]/t
        gates = dict(memory=all(x["peak_reserved_fraction"]<=.82 for s in stages for x in s["steps"]),
                     equivalent=all(x["loss_rel_diff"]<=1e-5 and x["grad_rel_l2_diff"]<=1e-4
                                    for s in stages for x in s["steps"]),speed=speed>=1.05)
        row.update(speedup=speed,time_saved_fraction=1-1/speed,gates=gates,eligible=all(gates.values()))
        if row["eligible"]:
            valid.append(row)
    return min(valid,key=lambda r:r["warm_total_s"])["pair"] if valid else PAIRS[0]


def main():
    """在物理 GPU 0 顺序执行四组测量，单阶段 OOM 后清理缓存并保留其余阶段测试。"""
    from workflow.data_io import load_data,save_json,sha256
    from workflow.model_loss import resolve_ws_params
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache,cuda_memory_snapshot
    if PROBE.exists():
        raise FileExistsError(PROBE)
    ctrl = verify_old()
    cfg = config_for(NAMES[1],PAIRS[0])
    stages = resolve_stages(cfg)[::3]
    data = [load_data(cfg,stage=s) for s in stages]
    for b in data:
        require(b["obs"].shape==(48,5501,151) and (b["holdout_ids"]-1).tolist()==HOLD and
                b["mask"].all() and b["water_rows"]==37 and b["sediment"].sum()==184*601,"观测或沉积层异常")
    np.testing.assert_array_equal(data[0]["data"]["start"],data[1]["data"]["start"])
    s = stages[0]
    report = dict(passed=False,started=now(),pid=os.getpid(),uuid=UUIDS[0],bundle=ctrl["bundle"],
                  environment=environment(),train_ids=data[0]["ids"].tolist(),model="init_linear_fine",
                  gradient="raw dJ/dVp, sediment [184,601], fp64 relative L2 before smoothing",
                  speedup="reference sum of warm seconds / candidate sum of warm seconds",
                  limits=dict(peak=.82,loss=1e-5,grad=1e-4,speedup=1.05),stages=stages,
                  ws_params=resolve_ws_params(.001,5501,s["band_hz"],s["ws_config"]),candidates=[],
                  sources={p:sha256(HERE/p) for p in ("probe_ckpt1.py","s3a_common.py")})
    refs = {}
    for pair in PAIRS:
        print(now(),pair,flush=True)
        cfg = config_for(NAMES[1],pair)
        row = dict(pair=pair,stages=[])
        report["candidates"].append(row)
        for stage,b in zip(stages,data,strict=True):
            release_cuda_cache()
            entry = dict(name=stage["name"],steps=[],oom=False)
            row["stages"].append(entry)
            try:
                measure(cfg,stage,b,entry,refs,pair==PAIRS[0])
            except torch.cuda.OutOfMemoryError as exc:
                entry.update(oom=True,error=str(exc),oom_memory=cuda_memory_snapshot())
                print(now(),stage["name"],"OOM",exc,flush=True)
            save_json(PROBE,report)
    report.update(selected=choose(report["candidates"]),passed=True,finished=now())
    save_json(PROBE,report)
    print(now(),"selected",report["selected"])


if __name__=="__main__":
    from dispatch import inventory
    print(now(),inventory(),flush=True)
    torch = bind(UUIDS[0])
    from workflow.data_io import require
    main()
