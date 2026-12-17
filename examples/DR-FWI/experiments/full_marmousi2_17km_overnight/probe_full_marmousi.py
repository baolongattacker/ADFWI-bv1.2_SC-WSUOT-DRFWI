"""单 A10 固定 72 炮、固定模型，实测梯度、峰值和耗时。仅生成探测报告。"""
import os
import time
import numpy as np
from full_common import HERE, UUIDS, ARMS, bind, environment, now
from prepare_full_configs import PROBE, config, fingerprints
from workflow.config import resolve_stages
from workflow.data_io import load_data, save_json, require, sha256

PAIRS = [[(4,1),(3,1),(12,8),(12,16)],[(12,24),(8,16),(6,16),(4,16)]]
STEPS = [90,70,60,80]


def measure(cfg,s,b,row):
    """对同一初模测冷、热梯度及一次护栏代价，返回热步平滑后网格梯度。"""
    from workflow.model_loss import build_stage,objective
    from workflow.engine import _velocity
    from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot
    prop,network,loss = build_stage(cfg,b,b["data"]["start"],"cuda:0",stage=s)
    obs = torch.as_tensor(b["obs"],device="cuda:0")
    require(len(obs)==72 and 72%cfg["training"]["batch_size"]==0,"炮数异常")
    _velocity(prop)
    # 只测相同计算图的代价，不更新模型。Hybrid 两项均启用，正式权重在交接模型上标定。
    if s["loss_type"]=="hybrid":
        loss.hybrid_weight = 1.
        row["probe_hybrid_weight"] = 1.
    for rep in ("cold","hot","guard_forward"):
        network.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        value = objective(prop,loss,obs,cfg["training"],backward=rep!="guard_forward",
                          network=network,grad_sigma_zx=s["grad_sigma_zx"],water_rows=b["water_rows"])
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t
        snap = cuda_memory_snapshot(torch.device("cuda:0"))
        require(prop.last_run_info.step_ratio==1 and value>0,"CFL/目标异常")
        row[rep] = dict(seconds=elapsed,loss=value,**snap)
        if rep!="guard_forward":
            grad = torch.cat([p.grad.detach().flatten() for p in network.parameters() if p.requires_grad]).cpu().double().numpy()
            require(np.isfinite(grad).all() and np.linalg.norm(grad)>0,"梯度异常")
            row[rep]["gradient_l2"] = float(np.linalg.norm(grad))
        print(now(),s["name"],rep,round(elapsed,3),snap["peak_reserved_fraction"],flush=True)
    row.update(peak=max(row[k]["peak_reserved_fraction"] for k in ("cold","hot","guard_forward")),
               seconds=row["hot"]["seconds"]+row["guard_forward"]["seconds"])
    return grad


def probe(part,report):
    """按指定顺序逐项探测，OOM 记为不可用，粗网相对同一分段参考梯度比较。"""
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    cfg = config(ARMS[1],part,PAIRS[part][0],STEPS,probe=True)
    stages = resolve_stages(cfg)[:part+1]
    data = [load_data(cfg,stage=s) for s in stages]
    gradients = {}
    records = report["candidates"][part]
    for pair in PAIRS[part]:
        trial = dict(pair=pair,stages=[],eligible=False)
        records.append(trial)
        cfg = config(ARMS[1],part,pair,STEPS,probe=True)
        print(now(),pair,flush=True)
        for s,b in zip(stages,data,strict=True):
            release_cuda_cache()
            row = dict(name=s["name"])
            trial["stages"].append(row)
            try:
                grad = measure(cfg,s,b,row)
                if part==0:
                    gradients[pair] = grad
            except torch.cuda.OutOfMemoryError as exc:
                row["oom"] = str(exc)
                print(now(),"OOM",s["name"],flush=True)
            save_json(PROBE,report)
        release_cuda_cache()
    for trial in records:
        if any("oom" in s for s in trial["stages"]):
            continue
        trial["peak"] = max(s["peak"] for s in trial["stages"])
        trial["eligible"] = trial["peak"]<=.78
        if part==0:
            ref = gradients.get((12,16))
            if ref is None:
                trial["eligible"] = False
                continue
            rel = float(np.linalg.norm(gradients[trial["pair"]]-ref)/np.linalg.norm(ref))
            trial["gradient_relative_l2"] = rel
            trial["eligible"] &= rel<=1e-4
        trial["weighted_s"] = sum(s["seconds"]*n for s,n in zip(trial["stages"],[160] if not part else STEPS[2:],strict=True))
    save_json(PROBE,report)
    return min((r for r in records if r["eligible"]),key=lambda r:r["weighted_s"],default=None)


def lock(report,coarse,fine):
    """以热步及护栏耗时估计训练秒数，保留 1500 s 诊断预算和 3:4 细网分配。"""
    require(coarse is not None and fine is not None,"无满足梯度、显存门槛的双网格组合")
    times = [coarse["stages"][0]["seconds"]]*2+[s["seconds"] for s in fine["stages"]]
    report.update(selected=[coarse["pair"],fine["pair"]],stage_seconds=times,
                  stage1b_proxy="stage1a WS + guard",evaluation_s=1500,
                  default_s=float(np.dot(times,STEPS)+1500),
                  minimum_s=float(np.dot(times,[90,70,45,60])+1500))
    for n in range(20,14,-1):
        steps = [90,70,3*n,4*n]
        estimate = float(np.dot(times,steps)+1500)
        if (n==20 and estimate<=11.2*3600) or 10*3600<=estimate<=11*3600:
            report.update(passed=True,steps=steps,estimate_s=estimate)
            return
    raise RuntimeError("可授权步数内没有满足工期的计划")


def main():
    """实测全部候选，只有两套网格及预算同时通过才发布 passed。"""
    require(not PROBE.exists(),"保留原始探测记录")
    report = dict(passed=False,uuid=UUIDS[1],pid=os.getpid(),runtime=environment(),bundles=fingerprints(),
                  script_sha256=sha256(__file__),candidates=[[],[]],limit=.78,gradient_limit=1e-4)
    save_json(PROBE,report)
    try:
        coarse = probe(0,report)
        fine = probe(1,report)
        lock(report,coarse,fine)
    except BaseException as exc:
        report.update(error=repr(exc),passed=False)
        raise
    finally:
        report["finished"] = now()
        save_json(PROBE,report)
    print(now(),report["selected"],report["steps"],report["estimate_s"])


if __name__=="__main__":
    torch = bind(UUIDS[1])
    main()
