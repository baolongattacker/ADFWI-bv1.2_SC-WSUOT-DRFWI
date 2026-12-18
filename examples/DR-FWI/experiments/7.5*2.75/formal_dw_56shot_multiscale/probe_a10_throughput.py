"""A10 全 48 炮前向反传，热步复测不更新参数，以固定模型比较各候选。"""
import time
from formal_common import HERE, UUIDS, RESULTS, bind, verify_bundle, environment, now
from prepare_formal_configs import config_for, NAMES, CANDIDATES, choose, resolve_stages


def measure(cfg,stage,b,steps):
    """使用工作流真实失配与平滑，记录冷、热两次梯度的同步秒数与峰值字节。"""
    from workflow.engine import _gradients, _velocity
    from workflow.model_loss import build_stage,objective
    from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot
    prop,network,loss = build_stage(cfg,b,b["data"]["start"],"cuda:0",stage=stage)
    obs = torch.as_tensor(b["obs"],device="cuda:0")
    if len(obs)!=48:
        raise ValueError("必须为 48 训练炮")
    _velocity(prop)
    for rep in range(2):
        network.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        value = objective(prop,loss,obs,cfg["training"],backward=True,network=network,
                          grad_sigma_zx=stage["grad_sigma_zx"],water_rows=37)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        snap = cuda_memory_snapshot(torch.device("cuda:0"))
        gradients = _gradients(network)
        if not any(gradients.values()):
            raise ValueError("零梯度")
        steps.append(dict(seconds=elapsed,shots_s=48/elapsed,loss=value,gradient_l2=gradients,**snap))
        print(now(),stage["name"],rep+1,f'{elapsed:.3f}s {snap["peak_reserved_fraction"]:.3%}',flush=True)


def main():
    """顺序探测预定组合，OOM 单独记录，严格按两阶段热步选型。"""
    from workflow.data_io import load_data,save_json,sha256
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    path = RESULTS/"probe_report.json"
    if path.exists():
        raise FileExistsError(path)
    report = dict(passed=False,uuid=UUIDS[0],bundle=verify_bundle(),runtime=environment(),
                  definition="48-shot forward+backward, fixed vp_start, warm sum seconds, all peaks <= 0.8",
                  candidates=[],script_sha256=sha256(HERE/"probe_a10_throughput.py"))
    stages = resolve_stages(config_for(NAMES[3],*CANDIDATES[0]))[::3]
    data = [load_data(config_for(NAMES[3],*CANDIDATES[0]),stage=s) for s in stages]
    for pair in CANDIDATES:
        print(now(),pair,flush=True)
        cfg = config_for(NAMES[3],*pair)
        row = dict(pair=pair,stages=[])
        report["candidates"].append(row)
        for stage,b in zip(stages,data,strict=True):
            release_cuda_cache()
            entry = dict(name=stage["name"],steps=[])
            row["stages"].append(entry)
            try:
                measure(cfg,stage,b,entry["steps"])
            except torch.cuda.OutOfMemoryError as exc:
                entry["oom"] = str(exc)
                print("OOM",stage["name"],flush=True)
            save_json(path,report)
        release_cuda_cache()
    report.update(selected=choose(report["candidates"]),passed=True,finished=now())
    save_json(path,report)
    print(now(),"locked",report["selected"])


if __name__=="__main__":
    torch = bind(UUIDS[0])
    main()
