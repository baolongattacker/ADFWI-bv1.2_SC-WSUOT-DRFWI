"""步骤四：在 mars GPU 1 上顺序运行 s0_ws_v2_strip -> s0_l2_strip，
每组完成后自动执行 12.5 m 同口径评测（8 区域 / 6 深度 / 左半区深度 / 6 DCT / band_8p5 & band_15 12 炮留出），
保存 handoff_stage0_to_12p5m.npy，两组全部完成后自动调用 summarize_stage0.py。
"""

from contextlib import redirect_stdout
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-7c07fa17-9c5f-fed3-2ecb-38e1991d3157"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from prepare_stage0_configs import (  # noqa: E402
    CONTROLS_PATH,
    PROBE_REPORT,
    build_config,
    bundle_fingerprints,
    source_fingerprints,
)
from stage0_common import (  # noqa: E402
    ARMS,
    CONFIGS,
    HERE,
    LEFT_HOLD,
    LOGS,
    OVERNIGHT_WS_DIR,
    RESULTS,
    RUNS,
    SEED,
    bind_gpu1,
    environment,
    now,
)
from stage0_metrics import (  # noqa: E402
    holdout_12p5m,
    inputs_12p5m,
    measure,
    measure_left_depth,
    refine,
)
from workflow.config import load_config  # noqa: E402
from workflow.data_io import read_checkpoint, read_json, require, save_json, sha256  # noqa: E402

STATE_PATH = RESULTS / "run_state.json"
INIT_HOLDOUT_PATH = RESULTS / "initial_holdout_12p5m.json"


def save_npy_atomic(dest, arr):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".npy.tmp")
    with tmp.open("wb") as stream:
        np.save(stream, np.asarray(arr, dtype=np.float32))
    tmp.replace(dest)
    np.testing.assert_array_equal(arr, np.load(dest, allow_pickle=False))


class AcceptedLog:
    """在引擎写入检查点后采集每步 12.5 m 细网同口径指标与首步验收记录，不干预训练。"""

    def __init__(self, arm_dir, run_dir, trajectory, previous, truth, start, bounds, gpu_uuid, soft_limit):
        self.arm_dir = arm_dir
        self.run_dir = run_dir
        self.trajectory = trajectory
        self.previous = previous
        self.truth = truth
        self.start = start
        self.bounds = bounds
        self.gpu_uuid = gpu_uuid
        self.soft_limit = float(soft_limit)
        self.stream = sys.stdout

    def write(self, text):
        n = self.stream.write(text)
        match = re.match(r"^(\d+)/(\d+) \[", text)
        if not match:
            return n
        step = int(match[1])
        total = int(match[2])
        saved = read_checkpoint(self.run_dir / "artifacts/checkpoint.pt")
        row = saved["history"][-1]
        require(
            row["update"] == step == saved["update"]
            and row["water_max_delta_m_s"] == 0
            and not row["memory_fallback"],
            f"步序、水层或分段异常 (step={step})",
        )
        vp_coarse = saved["vp"].numpy()
        vp = refine(vp_coarse, self.truth, self.bounds)
        metrics = measure(vp, self.truth, self.start)
        left_depth = measure_left_depth(vp, self.truth)
        prev = self.trajectory[-1]
        delta = vp[37:].astype(float) - self.previous[37:]
        cumulative = prev["path_rms"] + float(np.sqrt(np.mean(delta ** 2)))
        record = dict(
            update=len(self.trajectory),
            stage=row["stage"],
            path_rms=cumulative,
            left_depth=left_depth,
            **metrics,
        )
        self.trajectory.append(record)
        self.previous = vp.copy()
        with (self.arm_dir / "trajectory.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")

        mem = row["memory"]
        peak = float(mem["peak_memory_fraction"])
        sed_rmse = metrics["regions"]["sediment"]["rmse"]
        dl_rmse = metrics["regions"]["deep_left"]["rmse"]
        core_rmse = metrics["regions"]["core"]["rmse"]
        self.stream.write(
            f" | sed={sed_rmse:.2f} core={core_rmse:.2f} dl={dl_rmse:.2f} "
            f"sec={row['update_seconds']:.2f}s peak={peak:.2%} retries={row['retries']} {now()}"
        )
        self.stream.flush()

        if step in (1, 61):
            gate = read_json(self.run_dir / f"report/first_step_gate_{row['stage']}.json")
            ok = bool(gate["passed"] and peak < self.soft_limit and row["update_seconds"] > 0)
            payload = dict(
                pid=os.getpid(),
                session=os.getsid(0),
                uuid=self.gpu_uuid,
                time=now(),
                step=step,
                total_steps=total,
                stage=row["stage"],
                healthy=ok,
                gate_passed=bool(gate["passed"]),
                rms_m_s=float(row["rms_update_m_s"]),
                target_rms_m_s=float(gate["attempts"][-1]["target_rms_m_s"]),
                effective_lr=float(row["effective_lr"]),
                retries=int(row["retries"]),
                backoff=bool(row["retries"] > 0 or len(gate["attempts"]) > 1),
                gate_attempts=len(gate["attempts"]),
                seconds=float(row["update_seconds"]),
                peak=peak,
                peak_allocated_gb=float(mem["peak_allocated_bytes"]) / 1e9,
                peak_reserved_gb=float(mem["peak_reserved_bytes"]) / 1e9,
                soft_limit=self.soft_limit,
                memory_fallback=row.get("memory_fallback"),
                hybrid_lambda_base=row.get("hybrid_lambda_base"),
                hybrid_weight_effective=row.get("hybrid_weight_effective"),
                checkpoint_update=int(saved["update"]),
            )
            fname = "startup.json" if step == 1 else "startup_stage_0b.json"
            save_json(self.run_dir / fname, payload)
            require(ok, f"Stage 首步门禁或显存门槛失败: {payload}")
        return n

    def flush(self):
        self.stream.flush()


def verify_metric_parity(initial_metrics):
    """核对本实验 measure() 与昨晚 full_ws_v2_11hz/full_eval.json['initial'] 完全一致。"""
    ref = read_json(OVERNIGHT_WS_DIR / "full_eval.json")["initial"]
    for key, stat in ref["regions"].items():
        got = initial_metrics["regions"][key]
        require(got["n"] == stat["n"], f"区域 {key} 节点数不一致: {got['n']} vs {stat['n']}")
        require(abs(got["rmse"] - stat["rmse"]) < 1e-9, f"区域 {key} RMSE 不一致")
        require(abs(got["bias"] - stat["bias"]) < 1e-9, f"区域 {key} bias 不一致")
    for key, stat in ref["depth"].items():
        got = initial_metrics["depth"][key]
        require(got["n"] == stat["n"] and abs(got["rmse"] - stat["rmse"]) < 1e-9, f"深度 {key} 不一致")
    for key, val in ref["dct"].items():
        require(abs(initial_metrics["dct"][key] - val) < 1e-9, f"DCT {key} 不一致")
    print(f"{now()} Metric parity with overnight full_eval.json verified (<1e-9).", flush=True)


def run_arm(arm, ctrl, probe, gpu_info, runtime, truth, start, bounds, initial_metrics, initial_left, state):
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    from workflow import engine

    cfg_path = CONFIGS / f"{arm}.yaml"
    cfg = load_config(cfg_path, training=True)
    pair = tuple(int(v) for v in probe["selected_pair"])
    require(ctrl["configs"][cfg_path.name] == sha256(cfg_path), f"{cfg_path.name} 指纹漂移")
    require(cfg == build_config(arm, pair), f"{arm} 配置与锁定配方不一致")

    arm_dir = RUNS / arm
    run_dir = arm_dir / "stage0"
    require(not arm_dir.exists(), f"运行目录已存在，拒绝覆盖: {arm_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)

    init_record = dict(
        update=0,
        stage="initial",
        path_rms=0.0,
        left_depth=initial_left,
        **initial_metrics,
    )
    trajectory = [init_record]
    (arm_dir / "trajectory.jsonl").write_text(json.dumps(init_record, allow_nan=False) + "\n", encoding="utf-8")

    save_json(
        run_dir / "manifest.json",
        dict(
            arm=arm,
            git_sha=ctrl["runtime"]["git"],
            workflow_source_sha256=ctrl["sources"],
            seed=SEED,
            tf32=False,
            uuid=gpu_info["device_uuid"],
            device_name=gpu_info["device_name"],
            hostname=gpu_info["hostname"],
            controls_sha256=sha256(CONTROLS_PATH),
            config_sha256=sha256(cfg_path),
            probe_sha256=sha256(PROBE_REPORT),
        ),
    )

    state["status"] = f"running_{arm}"
    state["jobs"][arm].update(status="running", started=now())
    save_json(STATE_PATH, state)

    arm_log = LOGS / f"{arm}.log"
    print(f"\n==================== {now()} START {arm} (pair={pair}) ====================", flush=True)
    previous = refine(start[::2, ::2], truth, bounds)
    log_hook = AcceptedLog(
        arm_dir,
        run_dir,
        trajectory,
        previous,
        truth,
        start,
        bounds,
        gpu_info["device_uuid"],
        cfg["training"]["memory_soft_limit_fraction"],
    )
    # 同步镜像单臂日志到 logs/<arm>.log 便于独立查看
    class Tee:
        def __init__(self, primary, mirror):
            self.primary = primary
            self.mirror = mirror
        def write(self, text):
            self.mirror.write(text)
            self.mirror.flush()
            return self.primary.write(text)
        def flush(self):
            self.mirror.flush()
            self.primary.flush()

    with arm_log.open("w", encoding="utf-8") as mf:
        log_hook.stream = Tee(sys.stdout, mf)
        with redirect_stdout(log_hook):
            engine.run(cfg, SEED, run_dir, device="cuda:0")

    release_cuda_cache()

    # 校验两阶段门禁与连续性，并插值至 12.5 m
    models_fine = []
    entries = []
    stage_names = [s["name"] for s in cfg["stages"]]
    stage_steps = [int(s["updates"]) for s in cfg["stages"]]
    for idx, sname in enumerate(stage_names):
        p = run_dir / "artifacts/stage_models" / f"{sname}.npz"
        require(
            read_json(run_dir / f"report/first_step_gate_{sname}.json")["passed"]
            and read_json(run_dir / f"report/continuity_{sname}.json")["max_absolute_m_s"] == 0,
            f"{arm} 阶段 {sname} 门禁或交接异常",
        )
        raw = read_checkpoint(p)["vp"].numpy()
        vp_fine = refine(raw, truth, bounds)
        models_fine.append(vp_fine)
        t_idx = sum(stage_steps[: idx + 1])
        require(trajectory[t_idx]["stage"] == sname, f"{arm} 轨迹与阶段 {sname} 不匹配")
        entries.append(dict(trajectory[t_idx], model_sha256=sha256(p), holdout={}))

    final_npz = run_dir / "artifacts/final_model.npz"
    final_coarse = read_checkpoint(final_npz)["vp"].numpy()
    final_fine = refine(final_coarse, truth, bounds)
    np.testing.assert_array_equal(final_fine, models_fine[-1])
    require(len(trajectory) == 1 + sum(stage_steps), f"{arm} 轨迹长度异常: {len(trajectory)}")

    # 保存接力模型（第 60 步可选，第 120 步正式 handoff_stage0_to_12p5m.npy）
    handoff_0a = arm_dir / "handoff_stage0a_to_12p5m.npy"
    handoff_0b = arm_dir / "handoff_stage0_to_12p5m.npy"
    save_npy_atomic(handoff_0a, models_fine[0])
    save_npy_atomic(handoff_0b, final_fine)
    handoff_meta = dict(
        arm=arm,
        input_path=str(final_npz),
        input_sha256=sha256(final_npz),
        output_path=str(handoff_0b),
        output_sha256=sha256(handoff_0b),
        stage0a_output_sha256=sha256(handoff_0a),
        method="bilinear 25m->12.5m, clip [900, 4800], refreeze 37 water rows",
        shape_zx=list(final_fine.shape),
        dtype=str(final_fine.dtype),
        common_max_abs_m_s=float(np.abs(final_fine[::2, ::2] - final_coarse).max()),
        water_max_abs_m_s=float(np.abs(final_fine[:37] - truth[:37]).max()),
        coarse_sed_rmse_m_s=float(np.sqrt(np.mean((final_coarse[19:].astype(float) - truth[38::2, ::2]) ** 2))),
        fine_sed_rmse_m_s=measure(final_fine, truth, start)["regions"]["sediment"]["rmse"],
    )
    save_json(arm_dir / "handoff.json", handoff_meta)

    # 12.5 m band_8p5 & band_15 12 炮留出硬检
    state["status"] = f"evaluating_{arm}"
    state["jobs"][arm].update(status="evaluating_holdout", train_finished=now())
    save_json(STATE_PATH, state)

    eval_models = list(models_fine)
    eval_entries = list(entries)
    init_entry = dict(init_record, holdout={})
    if not INIT_HOLDOUT_PATH.is_file():
        eval_models.insert(0, start)
        eval_entries.insert(0, init_entry)
        ws_params = holdout_12p5m(eval_models, eval_entries, max_vel=bounds[1])
        save_json(INIT_HOLDOUT_PATH, dict(holdout=init_entry["holdout"], ws_params=ws_params, created=now()))
    else:
        cached = read_json(INIT_HOLDOUT_PATH)
        init_entry["holdout"] = cached["holdout"]
        ws_params = holdout_12p5m(eval_models, eval_entries, max_vel=bounds[1])

    eval_path = arm_dir / "stage0_eval.json"
    save_json(
        eval_path,
        dict(
            arm=arm,
            gpu=gpu_info,
            runtime=runtime,
            finished=now(),
            selected_pair=list(pair),
            steps=stage_steps,
            initial=init_entry,
            stages=entries,
            ws_params_12p5m_holdout=ws_params,
            ws_reduction="sum over valid traces, s^2",
            units="model errors in m/s, depth in km, wavelength in m",
            trajectory_sha256=sha256(arm_dir / "trajectory.jsonl"),
            handoff_sha256=handoff_meta["output_sha256"],
        ),
    )

    last = entries[-1]
    h8 = last["holdout"]["band_8p5"]
    h15 = last["holdout"]["band_15"]
    left8 = [s["relative_l2"] for s in h8["per_shot"] if s["index_0based"] in LEFT_HOLD]
    print(
        f"{now()} FINISHED {arm} @120: sed={last['regions']['sediment']['rmse']:.2f}, "
        f"core={last['regions']['core']['rmse']:.2f}, deep={last['regions']['deep']['rmse']:.2f}, "
        f"deep_left={last['regions']['deep_left']['rmse']:.2f}, >400m={last['long_rmse']:.2f}, "
        f"band_8p5_relL2={h8['relative_l2']:.4f} (left={[round(v, 4) for v in left8]}), "
        f"band_15_relL2={h15['relative_l2']:.4f}",
        flush=True,
    )
    state["jobs"][arm].update(
        status="completed",
        finished=now(),
        eval_json=str(eval_path),
        handoff_npy=str(handoff_0b),
        summary_120=dict(
            sediment_rmse=last["regions"]["sediment"]["rmse"],
            core_rmse=last["regions"]["core"]["rmse"],
            deep_rmse=last["regions"]["deep"]["rmse"],
            deep_left_rmse=last["regions"]["deep_left"]["rmse"],
            band_8p5_rel_l2=h8["relative_l2"],
            band_8p5_left_rel_l2=left8,
            band_15_rel_l2=h15["relative_l2"],
        ),
    )
    save_json(STATE_PATH, state)
    release_cuda_cache()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    require(not STATE_PATH.exists(), f"run_state.json 已存在，拒绝覆盖: {STATE_PATH}")

    torch, gpu_info = bind_gpu1()
    runtime = environment()
    ctrl = read_json(CONTROLS_PATH)
    probe = read_json(PROBE_REPORT)
    require(
        ctrl.get("passed") is True
        and probe.get("passed") is True
        and ctrl["probe_sha256"] == sha256(PROBE_REPORT)
        and ctrl["bundles"] == bundle_fingerprints()
        and ctrl["sources"] == source_fingerprints()
        and ctrl["runtime"]["packages"] == runtime["packages"],
        "控制锁、源码、环境或冻结输入发生漂移，拒绝启动",
    )

    truth, start, bounds = inputs_12p5m()
    initial_metrics = measure(start, truth, start)
    initial_left = measure_left_depth(start, truth)
    verify_metric_parity(initial_metrics)

    state = dict(
        status="starting",
        started=now(),
        pid=os.getpid(),
        session=os.getsid(0),
        gpu=gpu_info,
        selected_pair=probe["selected_pair"],
        estimate_total_seconds=probe.get("estimate_total_seconds"),
        estimate_total_minutes=probe.get("estimate_total_minutes"),
        master_log=str(LOGS / "stage0_verify.log"),
        jobs={
            arm: dict(
                status="pending",
                log=str(LOGS / f"{arm}.log"),
                startup=str(RUNS / arm / "stage0/startup.json"),
                startup_stage_0b=str(RUNS / arm / "stage0/startup_stage_0b.json"),
                handoff_npy=str(RUNS / arm / "handoff_stage0_to_12p5m.npy"),
            )
            for arm in ARMS
        },
    )
    save_json(STATE_PATH, state)

    try:
        for arm in ARMS:
            run_arm(arm, ctrl, probe, gpu_info, runtime, truth, start, bounds, initial_metrics, initial_left, state)

        state["status"] = "summarizing"
        save_json(STATE_PATH, state)
        summary_log = LOGS / "summary.log"
        print(f"\n{now()} Running summarize_stage0.py...", flush=True)
        with summary_log.open("w", encoding="utf-8") as slog:
            subprocess.run(
                [sys.executable, "-B", "-u", "summarize_stage0.py"],
                cwd=HERE,
                check=True,
                stdout=slog,
                stderr=subprocess.STDOUT,
            )
        state.update(
            status="completed",
            finished=now(),
            summary_log=str(summary_log),
            summary_csv=str(RESULTS / "stage0_summary.csv"),
            summary_json=str(RESULTS / "stage0_summary.json"),
        )
        print(f"{now()} ALL DONE! Summary and 3 figures written to {RESULTS}", flush=True)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), finished=now())
        print(f"{now()} FAILED: {exc!r}", flush=True)
        raise
    finally:
        save_json(STATE_PATH, state)


if __name__ == "__main__":
    main()
