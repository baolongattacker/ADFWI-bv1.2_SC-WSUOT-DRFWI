"""用修正版 25 m/5 Hz 的冻结起点和九炮观测，实测双卡单轮吞吐。"""

import argparse
from contextlib import contextmanager
import gc
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

import run_marmousi_depth_taper_pilot as pilot
from prepare_marmousi_observations import read_json, sha256
from run_sc_wsuot_small import save_json, save_npz
from supervise_marmousi_formal import publish, require, run_child


inv = pilot.inversion
BAND = 5
BATCHES = (1, 2, 4, 5)
SEGMENTS = (64, 32, 16, 8)
LIMITS = dict(loss_rel=1.e-5, grad_rel_l2=5.e-4, update_rel_l2=1.e-3, sinkhorn_residual_s2=1.e-5,
              rank_velocity_diff_m_s=1.e-4)


@contextmanager
def sample_gpu(path, enabled):
    """按秒采集节点 GPU 计算与显存活动，只在计时区间记录。"""
    if not enabled:
        yield
        return
    with path.open("xb") as stream:
        process = subprocess.Popen(["nvidia-smi", "dmon", "-s", "um", "-d", "1"], stdout=stream,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()


def sampled_activity(path):
    """输出每张物理 GPU 的 SM 活动率中位数和最高样本。"""
    samples = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) > 2 and fields[0].isdigit() and fields[1].isdigit():
            samples.setdefault(fields[0], []).append(int(fields[1]))
    return {card: dict(samples=len(values), sm_median_pct=statistics.median(values), sm_max_pct=max(values))
            for card, values in samples.items()}


def gradient_error(parameters, path, *, baseline):
    """逐参数对照全局 CNN 梯度，按 FP64 累计 L2；基准保存原 FP32 梯度。"""
    gradients = [p.grad for p in parameters if p.grad is not None]
    require(bool(gradients), "CNN 梯度为空")
    count = sum(g.numel() for g in gradients)
    start = 0
    difference = energy = 0.
    if baseline:
        observed = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(count,))
    else:
        observed = np.load(path, mmap_mode="r")
        require(observed.shape == (count,), "基准 CNN 梯度长度不一致")
    for tensor in gradients:
        flat = tensor.detach().reshape(-1)
        for begin in range(0, len(flat), 2**20):
            values = flat[begin:begin + 2**20].cpu().numpy()
            require(np.isfinite(values).all(), "CNN 梯度含非有限值")
            stop = start + len(values)
            if baseline:
                observed[start:stop] = values
            reference = observed[start:stop].astype(np.float64)
            delta = values.astype(np.float64) - reference
            energy += float(np.dot(reference, reference))
            difference += float(np.dot(delta, delta))
            start = stop
    require(energy > 0., "基准 CNN 梯度为零")
    if baseline:
        observed.flush()
    return float(np.sqrt(difference / energy))


def warm_up(case, start, plan, world, device):
    """以真实网格及该微批形状预热传播和自动微分，训练仍从冻结状态重新构造。"""
    nt = 128
    tiny = dict(case, config=dict(case["config"], nt=nt), pulse=case["pulse"][:nt],
                obs=np.ascontiguousarray(case["obs"][:, :nt]), taper=case["taper"][:, :nt])
    fwi, opt, sch = pilot.make_fwi(tiny, BAND, "l2", start, plan, world, device)
    inv.update(fwi, dict(plan, checkpoint_segments=2), 0, device)
    del fwi, opt, sch
    gc.collect()
    torch.cuda.empty_cache()


def measure(path):
    """执行一次同起点、同炮集全梯度更新，保存可比的锁定口径与速度显存指标。"""
    cfg = read_json(path)
    out, source = Path(cfg["out"]), Path(cfg["source"])
    arm = cfg["arm"]
    recipe_path = source / "coarse" / arm / "band_5hz/recipe.json"
    start_path = source / "coarse" / arm / "band_3hz/final.npz"
    recipe = read_json(recipe_path)
    reference = Path(cfg["reference"])
    start_sha, recipe_sha = sha256(start_path), sha256(recipe_path)
    if reference != out:
        baseline_result = read_json(reference / "result.json")
        require((start_sha, recipe_sha) == (baseline_result["start_sha256"], baseline_result["source_recipe_sha256"]),
                "测速模型或频档方案与基准不同")
    root, manifest, digest, _, shots = pilot.frozen_inputs(Path(cfg["previous_pilot"]))
    require(digest == cfg["data_manifest_sha256"] == recipe["data_manifest_sha256"] and
            recipe["shots"] == shots.tolist(), "测速观测或炮号与冻结预演不符")
    spec = dict(recipe["recipe"], micro_batch=cfg["batch"], checkpoint_segments=cfg["segments"])
    with np.load(start_path) as archive:
        start = archive["vp"]
    torch.set_num_threads(2)
    rank, world, device = inv.coarse.init_distributed("cuda:0")
    try:
        require(world == 2, "测速要求双卡并行")
        local = shots[inv.coarse.shot_shard(len(shots), rank, world)]
        case = inv.load_band(root, manifest, BAND, local)
        warm_up(case, start, spec, world, device)
        torch.cuda.reset_peak_memory_stats(device)
        fwi, optimizer, scheduler = pilot.make_fwi(case, BAND, inv.ARMS[arm], start, spec, world, device)
        inv.synchronize(device)
        activity_log = out / "gpu_samples.log"
        with sample_gpu(activity_log, rank == 0):
            inv.coarse.dist_barrier()
            begin = time.perf_counter()
            vp, loss, residual = inv.update(fwi, spec, 0, device)
            inv.synchronize(device)
            inv.coarse.dist_barrier()
            elapsed = time.perf_counter() - begin
        card = dict(rank=rank, seconds=elapsed, peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
                    peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                    capacity_gib=torch.cuda.get_device_properties(device).total_memory / 2**30)
        ranks = [None] * world
        dist.all_gather_object(ranks, card)
        gathered = [torch.empty(vp.shape, dtype=torch.float32, device=device) for _ in range(world)]
        dist.all_gather(gathered, torch.as_tensor(vp, device=device))
        rank_diff = float((gathered[0] - gathered[1]).abs().max())
        if rank == 0:
            delta = vp - start
            baseline = reference == out
            g_error = gradient_error(fwi.model.parameters(), reference / "gradient.npy", baseline=baseline)
            if baseline:
                loss_error, update_error = 0., 0.
                save_npz(reference / "delta_vp.npz", delta_vp=delta)
            else:
                reference_loss = baseline_result["loss"]
                with np.load(reference / "delta_vp.npz") as archive:
                    reference_delta = archive["delta_vp"]
                loss_error = abs(loss - reference_loss) / max(abs(reference_loss), 1.e-30)
                update_error = inv.rms_fp64(delta - reference_delta) / max(inv.rms_fp64(reference_delta), 1.e-30)
            errors = dict(loss_rel=loss_error, grad_rel_l2=g_error, update_rel_l2=update_error,
                          sinkhorn_residual_s2=residual, rank_velocity_diff_m_s=rank_diff)
            passed = all(errors[name] < limit for name, limit in LIMITS.items())
            save_json(out / "result.json", dict(status="completed", passed=passed, arm=arm, band_hz=BAND,
                      micro_batch=cfg["batch"], checkpoint_segments=cfg["segments"], ranks=ranks,
                      wall_s=max(row["seconds"] for row in ranks), gpu_activity=sampled_activity(activity_log),
                      loss=loss, consistency=errors, update_rms_m_s=inv.rms_fp64(delta),
                      start_sha256=start_sha, source_recipe_sha256=recipe_sha,
                      train_shot_indices=shots.tolist()))
        inv.coarse.dist_barrier()
    except RuntimeError as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc):
            save_json(out / f"oom_rank{rank}.json", dict(rank=rank, error=str(exc)))
        raise
    finally:
        inv.coarse.cleanup_distributed()


def trial(out, metadata, arm, batch, segments):
    """隔离每次 GPU 测试，发生显存不足时按原计划转到可比较配置。"""
    tag = f"{arm}_mb{batch}_ck{segments}"
    folder = out / tag
    folder.mkdir()
    reference = out / f"{arm}_mb1_ck128"
    plan = folder / "plan.json"
    save_json(plan, dict(metadata, arm=arm, batch=batch, segments=segments, out=str(folder),
                         reference=str(reference)))
    argv = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
            str(Path(__file__).resolve()), "--worker", str(plan)]
    try:
        run_child(out, tag, argv, metadata["gpu"])
    except RuntimeError:
        if not list(folder.glob("oom_rank*.json")):
            raise
        result = dict(status="oom", passed=False, arm=arm, micro_batch=batch, checkpoint_segments=segments)
        save_json(folder / "result.json", result)
        return result
    return read_json(folder / "result.json")


def wait_for_pilot(source, out):
    """等待已有预演的 GPU 工作自然退出，不改动预演记录。"""
    previous = None
    while True:
        state = read_json(source / "run_status.json")
        if state["state"] in ("passed", "stopped_by_gate", "failed"):
            break
        pid = state["pid"]
        require(Path(f"/proc/{pid}/cmdline").is_file(), "原预演状态仍显示运行但后台进程已退出")
        if state["stage"] != previous:
            publish(out, "waiting_for_pilot", state["stage"], pilot=str(source), pilot_pid=pid)
            previous = state["stage"]
        time.sleep(30)


def memory_headroom(row):
    """保留至少 10% 实测显存容量，作为重复跑单轮的余量。"""
    return all(card["peak_reserved_gib"] <= .9 * card["capacity_gib"] for card in row.get("ranks", []))


def launch(source, out):
    """先锁定数值一致性，再以单轮墙钟选择微批及检查点分段。"""
    origin = read_json(source / "recipe.json")
    out.mkdir(parents=True)
    metadata = dict(source=str(source), previous_pilot=origin["pilot"], data_manifest_sha256=origin["data_manifest_sha256"],
                    gpu=origin["gpu"], limits=LIMITS, benchmark_sha256=sha256(Path(__file__)),
                    source_entry_sha256=sha256(Path(pilot.__file__)), wall_time_objective="lowest passing full-update wall_s",
                    batch_candidates=list(BATCHES), checkpoint_candidates=list(SEGMENTS), max_reserved_fraction=.90)
    index = out / "summary.json"
    save_json(out / "recipe.json", metadata)
    rows = []
    try:
        wait_for_pilot(source, out)

        def record(arm, batch, segments):
            row = trial(out, metadata, arm, batch, segments)
            rows.append(row)
            save_json(index, dict(trials=rows))
            return row

        reference = record("B", 1, 128)
        require(reference["passed"] and memory_headroom(reference), "WS-dUOT 基准未通过或显存余量不足")
        for batch in BATCHES[1:]:
            if record("B", batch, 128)["status"] == "oom":
                break
        best_batch = min((row for row in rows if row["passed"] and memory_headroom(row)),
                         key=lambda row: row["wall_s"])["micro_batch"]
        for segments in SEGMENTS:
            row = record("B", best_batch, segments)
            if row["status"] == "oom" or not memory_headroom(row):
                break
        best = min((row for row in rows if row["passed"] and memory_headroom(row)), key=lambda row: row["wall_s"])
        l2_reference = record("A", 1, 128)
        require(l2_reference["passed"], "L2 基准未通过")
        candidate = (best["micro_batch"], best["checkpoint_segments"])
        l2 = l2_reference if candidate == (1, 128) else record("A", *candidate)
        usable = l2["passed"] and memory_headroom(l2) and l2["wall_s"] <= l2_reference["wall_s"]
        selected = dict(micro_batch=candidate[0], checkpoint_segments=candidate[1]) if usable else None
        save_json(index, dict(trials=rows, selected_common=selected, best_ws_duot=best,
                  speedup_ws_duot=reference["wall_s"] / best["wall_s"],
                  speedup_l2=l2_reference["wall_s"] / l2["wall_s"] if l2["status"] == "completed" else None,
                  both_arms_numerically_passed=l2["passed"], validation_shots=9,
                  basis="one full 5 Hz update per isolated job at frozen 9-shot pilot starts"))
        publish(out, "completed", "throughput", result=str(index), selected=selected)
    except Exception as exc:
        publish(out, "failed", "throughput", reason=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        measure(args.worker)
    elif args.source and args.out:
        launch(args.source.resolve(), args.out.resolve())
    else:
        parser.error("需给出 --source 和 --out")


if __name__ == "__main__":
    main()
