"""后台运行 P0-A、P0-B 并在停靠点 1 生成汇总。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
import socket
import subprocess
import sys
from pathlib import Path

from p0_common import BASELINE, REPAIR, ROOT, p, read_json, sha256


HERE = Path(__file__).resolve().parent


def run_child(root, name, entry, gpu, *args):
    """同步等待独立监督器的子任务，结果及标准输出均留在本次目录。"""
    out = root / name
    out.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-u", str(HERE / entry), "--out", str(out), *args]
    with (out / "run.log").open("a", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT) as process:
            p.save_json(out / "worker.json", dict(pid=process.pid, gpu_uuid=gpu, command=command))
            return process.wait()


def readiness(root, gpu):
    name = "diagnose_10hz_relay_readiness.py"
    smoke = run_child(root, "a_smoke", name, gpu, "--max-shots", "2")
    results = {"a_smoke": smoke}
    if smoke == 0:
        results["a_training"] = run_child(root, "a_training", name, gpu)
    return results


def cnn(root, gpu):
    name = "run_cnn_stability_check.py"
    results = {}
    for arm in ("l2", "ws_duot"):
        directory = f"b_{arm}"
        first = run_child(root, directory, name, gpu, "--arm", arm, "--n-epochs", "5")
        results[f"{directory}_05"] = first
        if first == 0:
            results[f"{directory}_10"] = run_child(root, directory, name, gpu, "--arm", arm,
                                                    "--n-epochs", "10", "--resume")
    return results


def summarize(root, exit_codes, errors):
    """读取已落盘验收，把执行状态、科学判定和后续授权分开。"""
    def optional(file):
        path = root / file
        return read_json(path) if path.exists() else None

    replay = optional("a_smoke/replay_start.json")
    readiness_report = optional("a_training/readiness_10hz_summary.json")
    a_status = optional("a_training/run_status.json") or optional("a_smoke/run_status.json")
    cnn_reports = {}
    for arm in ("l2", "ws_duot"):
        cnn_reports[arm] = dict(
            state=optional(f"b_{arm}/run_status.json"), five=optional(f"b_{arm}/summary_05.json"),
            ten=optional(f"b_{arm}/summary_10.json"), failure=optional(f"b_{arm}/failure.json"))
    all_finished = ("a_training" in exit_codes and
                    all(f"b_{arm}_10" in exit_codes for arm in ("l2", "ws_duot")) and
                    a_status is not None and a_status["state"] in ("passed", "stopped_by_gate") and
                    all(cfg["state"] is not None and cfg["state"]["state"] in ("passed", "stopped_by_gate")
                        for cfg in cnn_reports.values()))
    execution_status = "diagnostics_completed" if all_finished else "diagnostics_incomplete"
    decision = (readiness_report["decision"] if readiness_report
                and a_status["state"] in ("passed", "stopped_by_gate") else None)
    manifest = read_json(root / "job.json")
    p.save_json(root / "stop1_summary.json", dict(
        state="awaiting_confirmation", execution_status=execution_status, job=manifest,
        p0_a=dict(state=a_status, two_shot_replay=replay, readiness=readiness_report),
        p0_b=cnn_reports, exit_codes=exit_codes, supervisor_errors=errors,
        physics_next_step=decision, p1_started=False, continuation_6hz_started=False))

    lines = ["# Marmousi P0 停靠点 1", "", f"执行状态为 `{execution_status}`。等待用户确认。", ""]
    if replay:
        lines.extend(["## 10 Hz 初模重放", "", "| 炮号 | 原始压力相对差 | 加窗有效道相对差 | 通过 |",
                      "|---|---:|---:|---|"])
        for row in replay["shots"]:
            lines.append(f'| {row["shot_id"]} | {row["raw_relative_l2"]:.4g} | '
                         f'{row["masked_tapered_relative_l2"]:.4g} | {row["passed"]} |')
        lines.append("")
    if readiness_report:
        lines.extend(["## 10 Hz 训练炮与独立留出炮", "",
                      "| 模型 | 训练压力 L2 | 远偏移首波失败 | 晚到失败 | 留出压力 L2（仅评估） |",
                      "|---|---:|---:|---:|---:|"])
        for name, row in readiness_report["train_diagnostics"].items():
            first, late = (row["events"][key] for key in ("first_far", "late_all"))
            holdout = readiness_report["eval_only"][name]["holdout_pressure_relative_l2"]["all_shots"]
            lines.append(f'| {name} | {row["pressure_relative_l2"]:.2%} | {first["failed"]}/{first["total"]} | '
                         f'{late["failed"]}/{late["total"]} | {holdout:.2%} |')
        lines.extend(["", f'切频判断为 `{readiness_report["decision"]}`。', ""])
    lines.extend(["## 6 Hz CNN", "",
                  "| 损失 | 步数 | 第 2 步至终步 RMS 最小 / 中位 | LR 减半 | 首 / 末 LR | 净变化 / 累计步幅 | 通过 |",
                  "|---|---:|---:|---:|---:|---:|---|"])
    for arm, arm_report in cnn_reports.items():
        report = arm_report["ten"] or arm_report["five"]
        if report:
            lines.append(f'| {arm} | {report["updates"]} | {report["minimum_step_2_to_end_rms_m_s"]:.2f} / '
                         f'{report["median_step_2_to_end_rms_m_s"]:.2f} | {report["lr_halvings"]} | '
                         f'{report["first_accepted_lr"]:.4g} / {report["last_accepted_lr"]:.4g} | '
                         f'{report["net_vp_rms_m_s"]:.2f} / {report["cumulative_step_rms_m_s"]:.2f} | '
                         f'{report["stage_passed"] and report["updates"] == 10} |')
        else:
            state = arm_report["state"] or {}
            lines.append(f'| {arm} | {state.get("completed_updates", "—")} | — | — | — | — | False |')
    lines.extend(["", f"结果目录 `{root}`。详细判据、耗时、分区和失败试探见 `stop1_summary.json` 与各组日志。", ""])
    temporary = root / "stop1_report.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(root / "stop1_report.md")
    p.status(root, "stop1", "awaiting_confirmation", execution_status=execution_status, physics_next_step=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-a", required=True)
    parser.add_argument("--gpu-b", required=True)
    parser.add_argument("--cpu-test-log", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    if (not root.is_dir() or (root / "job.json").exists() or args.gpu_a == args.gpu_b
            or not args.cpu_test_log.is_file()):
        parser.error("须使用新目录、两张不同 GPU 和已保存的 CPU 单测日志")
    git_status = subprocess.check_output(["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, text=True)
    diff_stat = subprocess.check_output(["git", "diff", "--stat"], cwd=ROOT, text=True)
    sources = [*HERE.glob("*.py"), ROOT / "tests/test_marmousi_step_guard.py"]
    p.save_json(root / "job.json", dict(
        pid=os.getpid(), host=socket.gethostname(), started=datetime.now().astimezone().isoformat(),
        command=[sys.executable, *sys.argv], gpu_uuids=dict(p0_a=args.gpu_a, p0_b=args.gpu_b),
        training_baseline=str(BASELINE), historical_repair=str(REPAIR), cpu_test_log=str(args.cpu_test_log.resolve()),
        source_sha256={str(file.relative_to(ROOT)): sha256(file) for file in sorted(sources)},
        git_status=git_status, git_diff_stat=diff_stat,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))
    p.status(root, "p0", gpu_uuids=[args.gpu_a, args.gpu_b])
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        tasks = {"p0_a": executor.submit(readiness, root, args.gpu_a),
                 "p0_b": executor.submit(cnn, root, args.gpu_b)}
        for branch, future in tasks.items():
            try:
                results.update(future.result())
            except Exception as error:
                errors[branch] = f"{type(error).__name__}: {error}"
    summarize(root, results, errors)


if __name__ == "__main__":
    main()
