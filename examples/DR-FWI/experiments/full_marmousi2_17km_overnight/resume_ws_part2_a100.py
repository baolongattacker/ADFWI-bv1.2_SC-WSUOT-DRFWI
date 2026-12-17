"""在 A100-80GB (mars GPU 1) 上无损接续 full_ws_v2_11hz 的 part2_12p5m，
完成后自动执行 3 频带 12 炮留出评估、生成 full_eval.json 并调用 summarize_full.py 输出全部对比图。

严格约束：
1. 不改动原冻结配置 configs/full_ws_v2_11hz_part2_12p5m.yaml、controls.json 与 A10 原始记录；
2. 校验 A100 专用配置相对原冻结配置仅修改 (batch_size, checkpoint_segments, memory_soft/hard_limit_fraction)；
3. 归档原 A10 失败的 0 步 part2_12p5m 目录，备份 part1 轨迹，再从 handoff_25m_to_12p5m.npy 完整续跑 133 步。
"""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from full_common import ARMS, HERE, PARTS, RESULTS, ROOT, SEED, environment, now  # noqa: E402
from full_metrics import holdout, inputs, measure, refine  # noqa: E402
from prepare_full_configs import PROBE, fingerprints, sources  # noqa: E402
from workflow.config import load_config  # noqa: E402
from workflow.data_io import read_checkpoint, read_json, require, save_json, sha256  # noqa: E402

ARM = "full_ws_v2_11hz"
ORIG_PART2_CFG = HERE / "configs/full_ws_v2_11hz_part2_12p5m.yaml"
A100_PART2_CFG = HERE / "configs/full_ws_v2_11hz_part2_12p5m_a100_b2_s1.yaml"
PROBE_A100 = RESULTS / "probe_a100_part2_report.json"
PROBE_ZREC = RESULTS / "probe_a100_part2_zero_recompute_report.json"
STATE_PATH = RESULTS / "a100_resume_state.json"


def bind_a100():
    """绑定单张 A100-80GB 并显式关闭两种 TF32。"""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(version("deepwave") == "0.1.0", f"Deepwave 版本异常: {version('deepwave')}")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            f"期望单卡可见 CUDA，当前 count={torch.cuda.device_count()}")
    dev_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    require("A100" in dev_name, f"期望 A100，当前设备: {dev_name}")
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
            "TF32 未彻底关闭")
    torch.manual_seed(SEED)
    return torch, dict(
        hostname=socket.gethostname(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        device_name=dev_name,
        device_uuid="GPU-" + str(props.uuid).removeprefix("GPU-"),
        total_memory_bytes=int(props.total_memory),
    )


def verify_configs_equivalent(orig_cfg, a100_cfg):
    """确认 A100 专用配置除 batch_size/checkpoint_segments/显存门禁外与原冻结配置完全一致。"""
    left = deepcopy(orig_cfg)
    right = deepcopy(a100_cfg)
    allowed = {
        "batch_size": 2,
        "checkpoint_segments": 1,
        "memory_soft_limit_fraction": 0.92,
        "memory_hard_limit_fraction": 0.95,
    }
    for key, expected in allowed.items():
        require(right["training"][key] == expected, f"A100 配置 {key}={right['training'][key]} 与预期 {expected} 不符")
        left["training"].pop(key, None)
        right["training"].pop(key, None)
    require(left == right, "A100 专用配置与原冻结配置存在非授权差异")


class AcceptedLog:
    """与 run_full_arm.py 完全一致的细网步进记录器，仅记录已接受更新，不干预训练。"""

    def __init__(self, out, trajectory, previous, truth, start, gpu_uuid, hard_limit):
        self.out = out
        self.trajectory = trajectory
        self.previous = previous
        self.truth = truth
        self.start = start
        self.gpu_uuid = gpu_uuid
        self.hard_limit = float(hard_limit)
        self.stream = sys.stdout

    def write(self, text):
        n = self.stream.write(text)
        match = re.match(r"^(\d+)/(\d+) \[", text)
        if not match:
            return n
        step = int(match[1])
        folder = self.out / PARTS[1]
        saved = read_checkpoint(folder / "artifacts/checkpoint.pt")
        row = saved["history"][-1]
        require(
            row["update"] == step == saved["update"]
            and row["water_max_delta_m_s"] == 0
            and not row["memory_fallback"],
            "步序、水层或分段异常",
        )
        vp = saved["vp"].numpy()
        metrics = measure(vp, self.truth, self.start)
        prev = self.trajectory[-1]
        delta = vp[37:].astype(float) - self.previous[37:]
        cumulative = prev["path_rms"] + float(np.sqrt(np.mean(delta ** 2)))
        record = dict(update=len(self.trajectory), stage=row["stage"], path_rms=cumulative, **metrics)
        self.trajectory.append(record)
        self.previous = vp.copy()
        with (self.out / "trajectory.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")
        peak = row["memory"]["peak_memory_fraction"]
        self.stream.write(
            f' seconds={row["update_seconds"]:.3f} peak={peak:.3%} retries={row["retries"]} {now()}'
        )
        if step == 1:
            gate = read_json(folder / f'report/first_step_gate_{row["stage"]}.json')
            ok = gate["passed"] and peak < self.hard_limit and row["update_seconds"] > 0
            save_json(
                folder / "startup.json",
                dict(
                    pid=os.getpid(),
                    uuid=self.gpu_uuid,
                    time=now(),
                    healthy=ok,
                    gate_passed=gate["passed"],
                    rms_m_s=row["rms_update_m_s"],
                    target=gate["attempts"][-1]["target_rms_m_s"],
                    retries=row["retries"],
                    backoff=row["retries"] > 0,
                    seconds=row["update_seconds"],
                    peak=peak,
                    hard_limit=self.hard_limit,
                    checkpoint_update=saved["update"],
                ),
            )
            require(ok, "首步或显存门槛失败")
        return n

    def flush(self):
        self.stream.flush()


def main():
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    from workflow import engine

    torch, gpu_info = bind_a100()
    ctrl = read_json(HERE / "controls.json")
    probe = read_json(PROBE)
    require(
        ctrl["passed"]
        and probe["passed"]
        and ctrl["probe_sha256"] == sha256(PROBE)
        and all(sha256(ROOT / rel) == digest for rel, digest in ctrl["sources"].items())
        and ctrl["bundles"] == fingerprints()
        and ctrl["runtime"]["packages"] == environment()["packages"],
        "控制锁、环境或冻结输入发生漂移",
    )
    require(
        ctrl["configs"][ORIG_PART2_CFG.name] == sha256(ORIG_PART2_CFG),
        "原始冻结 part2 配置文件指纹变化",
    )

    orig_cfg = load_config(ORIG_PART2_CFG, training=True)
    a100_cfg = load_config(A100_PART2_CFG, training=True)
    verify_configs_equivalent(orig_cfg, a100_cfg)

    truth, start, bounds = inputs()
    out = HERE / "runs" / ARM
    part1_dir = out / PARTS[0]
    part2_dir = out / PARTS[1]
    handoff_path = out / "handoff_25m_to_12p5m.npy"
    handoff_meta = read_json(out / "handoff.json")
    traj_path = out / "trajectory.jsonl"

    require(part1_dir.is_dir() and handoff_path.is_file() and traj_path.is_file(), "缺少 part1 成果或交接模型")
    require(sha256(handoff_path) == handoff_meta["output_sha256"], "交接模型 SHA-256 与 handoff.json 不符")
    require(not (out / "full_eval.json").exists(), "full_eval.json 已存在，拒绝覆盖")

    # 校验 part1 两阶段门禁、连续性与轨迹完整性
    steps = list(probe["steps"])
    require(steps == [90, 70, 57, 76], f"计划步数异常: {steps}")
    part1_stages = ["stage_1a_low", "stage_1b_low"]
    trajectory = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(trajectory) == 1 + steps[0] + steps[1], f"part1 轨迹长度异常: {len(trajectory)}")
    require(trajectory[steps[0]]["stage"] == "stage_1a_low" and trajectory[steps[0] + steps[1]]["stage"] == "stage_1b_low",
            "part1 轨迹阶段不匹配")

    models, entries = [], []
    for idx, sname in enumerate(part1_stages):
        p = part1_dir / "artifacts/stage_models" / f"{sname}.npz"
        require(
            read_json(part1_dir / f"report/first_step_gate_{sname}.json")["passed"]
            and read_json(part1_dir / f"report/continuity_{sname}.json")["max_absolute_m_s"] == 0,
            f"part1 阶段 {sname} 门禁或交接异常",
        )
        raw = read_checkpoint(p)["vp"].numpy()
        vp = refine(raw, truth, bounds)
        models.append(vp)
        t_index = sum(steps[: idx + 1])
        entries.append(dict(trajectory[t_index], model_sha256=sha256(p), holdout={}))

    handoff_vp = np.load(handoff_path, allow_pickle=False)
    np.testing.assert_array_equal(handoff_vp, models[-1])

    # 备份 part1 轨迹，归档 A10 失败的 0 步 part2_12p5m 目录
    backup_traj = out / "trajectory_part1_backup.jsonl"
    if not backup_traj.exists():
        shutil.copy2(traj_path, backup_traj)
    if part2_dir.exists():
        require(not (part2_dir / "artifacts/checkpoint.pt").exists(),
                "现有 part2_12p5m 包含检查点，拒绝自动归档，请人工核查")
        archived = out / "part2_12p5m_a10_failed_93p3pct"
        require(not archived.exists(), f"归档目录已存在: {archived}")
        part2_dir.rename(archived)
        print(f"{now()} Archived failed A10 part2 dir -> {archived.name}", flush=True)

    state = dict(
        status="running_part2",
        arm=ARM,
        started=now(),
        pid=os.getpid(),
        gpu=gpu_info,
        a100_config=str(A100_PART2_CFG),
        a100_config_sha256=sha256(A100_PART2_CFG),
        orig_config_sha256=sha256(ORIG_PART2_CFG),
        handoff_sha256=sha256(handoff_path),
        steps=steps,
    )
    save_json(STATE_PATH, state)

    try:
        save_json(
            part2_dir / "manifest.json",
            dict(
                git_sha=ctrl["runtime"]["git"],
                workflow_source_sha256=ctrl["sources"],
                seed=SEED,
                tf32=False,
                uuid=gpu_info["device_uuid"],
                device_name=gpu_info["device_name"],
                hostname=gpu_info["hostname"],
                controls_sha256=sha256(HERE / "controls.json"),
                a100_config=A100_PART2_CFG.name,
                a100_config_sha256=sha256(A100_PART2_CFG),
                probe_a100_sha256=sha256(PROBE_A100) if PROBE_A100.is_file() else None,
                probe_zero_recompute_sha256=sha256(PROBE_ZREC) if PROBE_ZREC.is_file() else None,
                handoff_sha256=sha256(handoff_path),
                resumed_from_part1=True,
            ),
        )

        print(f"{now()} {ARM} {PARTS[1]} (A100-80GB batch_size=2 checkpoint_segments=1)", flush=True)
        log = AcceptedLog(
            out,
            trajectory,
            handoff_vp.copy(),
            truth,
            start,
            gpu_info["device_uuid"],
            a100_cfg["training"]["memory_hard_limit_fraction"],
        )
        with redirect_stdout(log):
            engine.run(a100_cfg, SEED, part2_dir, device="cuda:0")

        for stage in a100_cfg["stages"]:
            sname = stage["name"]
            p = part2_dir / "artifacts/stage_models" / f"{sname}.npz"
            require(
                read_json(part2_dir / f"report/first_step_gate_{sname}.json")["passed"]
                and read_json(part2_dir / f"report/continuity_{sname}.json")["max_absolute_m_s"] == 0,
                f"part2 阶段 {sname} 门禁或交接异常",
            )
            vp = read_checkpoint(p)["vp"].numpy()
            models.append(vp)
            t_index = sum(steps[: len(models)])
            require(trajectory[t_index]["stage"] == sname, f"轨迹与阶段 {sname} 不一致")
            entries.append(dict(trajectory[t_index], model_sha256=sha256(p), holdout={}))

        np.testing.assert_array_equal(models[-1], read_checkpoint(part2_dir / "artifacts/final_model.npz")["vp"].numpy())
        require(len(trajectory) == 1 + sum(steps), f"总更新数异常: {len(trajectory)}")

        state.update(status="evaluating_holdout", part2_finished=now())
        save_json(STATE_PATH, state)
        release_cuda_cache()

        print(f"{now()} Running 3-band 12-shot holdout evaluation...", flush=True)
        params = holdout(a100_cfg, models, entries)
        save_json(
            out / "full_eval.json",
            dict(
                arm=ARM,
                uuid=gpu_info["device_uuid"],
                finished=now(),
                steps=steps,
                initial=trajectory[0],
                stages=entries,
                ws_params=params,
                ws_reduction="sum over valid traces, s^2",
                units="model errors in m/s, depth in km, wavelength in m",
                trajectory_sha256=sha256(traj_path),
                part2_a100_provenance=dict(
                    hostname=gpu_info["hostname"],
                    device_name=gpu_info["device_name"],
                    device_uuid=gpu_info["device_uuid"],
                    config=A100_PART2_CFG.name,
                    config_sha256=sha256(A100_PART2_CFG),
                    batch_size=2,
                    checkpoint_segments=1,
                    memory_hard_limit_fraction=0.95,
                    tf32=False,
                    probe_zero_recompute_sha256=sha256(PROBE_ZREC) if PROBE_ZREC.is_file() else None,
                ),
            ),
        )
        print(f"{now()} Saved {out / 'full_eval.json'}", flush=True)

        state.update(status="summarizing", holdout_finished=now())
        save_json(STATE_PATH, state)
        release_cuda_cache()

        print(f"{now()} Running summarize_full.py...", flush=True)
        summary_log = HERE / "logs/summary_a100.log"
        with summary_log.open("w", encoding="utf-8") as slog:
            subprocess.run(
                [sys.executable, "-B", "-u", "summarize_full.py"],
                cwd=HERE,
                check=True,
                stdout=slog,
                stderr=subprocess.STDOUT,
            )
        state.update(status="completed", finished=now(), summary_log=str(summary_log))
        print(f"{now()} ALL DONE! Summary CSV/JSON and 5 figures generated in {RESULTS}", flush=True)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), finished=now())
        raise
    finally:
        save_json(STATE_PATH, state)


if __name__ == "__main__":
    main()
