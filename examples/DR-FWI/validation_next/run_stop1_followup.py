"""两组 SmoothGrid 续跑及同设备 CNN 中心化对照的独立后台入口。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import sys

from diagnose_cnn_drift import STOP1
from p0_common import REPAIR, ROOT, p, read_json, sha256, training
from run_p0 import HERE, run_child


def centered_cnn(root, gpu):
    """沿用原两组所在 GPU 和五步验收，再从同一检查点续到十步。"""
    entry = "run_cnn_stability_check.py"
    exits = {}
    for arm in training.ARMS:
        name = f"cnn_center_{arm}"
        first = run_child(root, name, entry, gpu, "--arm", arm, "--n-epochs", "5", "--center-sediment")
        exits[f"{name}_05"] = first
        if first == 0:
            exits[f"{name}_10"] = run_child(root, name, entry, gpu, "--arm", arm, "--n-epochs", "10",
                                           "--resume", "--center-sediment")
    return exits


def optional(root, filename):
    path = root / filename
    return read_json(path) if path.exists() else None


def cnn_comparison(root, arm):
    """对照的配置仅允许中心化不同，逐步比较同一物理分区。"""
    target = root / f"cnn_center_{arm}"
    base = STOP1 / f"b_{arm}"
    result = dict(state=optional(target, "run_status.json"), failure=optional(target, "failure.json"),
                  center_step10=optional(target, "summary_10.json"), paired_steps=[])
    if not (target / "recipe.json").exists():
        return result
    before, after = (read_json(directory / "recipe.json") for directory in (base, target))
    differences = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
    p.require(differences == ["center_sediment"] and not before["center_sediment"] and after["center_sediment"],
              f"{arm} 中心化对照的配置差异为 {differences}")
    histories = []
    for directory in (base, target):
        path = directory / "cnn_step_diagnostics.jsonl"
        histories.append([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                         if path.exists() else [])
    for a, b in zip(*histories):
        p.require(a["update"] == b["update"], "CNN 对照迭代编号不同")
        result["paired_steps"].append(dict(update=a["update"], baseline=a["model_after_update"],
                                           centered=b["model_after_update"], step_rms_m_s=[a["rms_m_s"], b["rms_m_s"]]))
    result.update(recipe_differences=differences, baseline_step10=read_json(base / "summary_10.json"))
    return result


def report(root, exits, errors):
    data = dict(exit_codes=exits, errors=errors, grid={}, cnn={})
    lines = ["# SmoothGrid 续跑与 CNN 中心化对照", "", "本轮汇报后等待下一阶段确认。", "",
             "## 10 Hz 切频门槛", "",
             "| 损失 | 远偏移首波失败 20→40 | 晚到失败 20→40 | 训练压力 L2 20→40 | 切频 |",
             "|---|---:|---:|---:|---|"]
    for arm in training.ARMS:
        path = root / f"grid_{arm}"
        retest, history = optional(path, "retest_10hz.json"), optional(path, "history.json")
        archived = REPAIR / f"smooth_grid_{arm}"
        data["grid"][arm] = dict(retest=retest, step20=read_json(archived / "history.json")[-1],
                                 last_step=history[-1] if history else None, state=optional(path, "run_status.json"),
                                 holdout_6hz_step20=read_json(archived / "holdout_metrics.json")["pressure_relative_l2"],
                                 holdout_6hz_step40=optional(path, "holdout_metrics.json"))
        if not retest:
            lines.append(f"| {arm} | — | — | — | 待核查 |")
            continue
        a, b = (retest["train_diagnostics"][label] for label in ("step20", "step40"))
        fa, fb = (row["events"]["first_far"]["failed"] for row in (a, b))
        la, lb = (row["events"]["late_all"]["failed"] for row in (a, b))
        lines.append(f'| {arm} | {fa}→{fb} / 845 | {la}→{lb} / 3750 | '
                     f'{a["pressure_relative_l2"]:.2%}→{b["pressure_relative_l2"]:.2%} | {retest["ready"]} |')
    lines.extend(["", "### 失败首波的有符号时移", "",
                  "正值表示合成较晚，负值表示合成较早。未匹配单独计数。"
                  "这是走时方向诊断，验证 CenterSediment 的因果作用需要独立对照。", "",
                  "| 损失 / 阶段 | 偏移 | 失败 / 总数 | 正值数 / 均值 ms | 负值数 / 均值 ms | 未匹配 |",
                  "|---|---|---:|---:|---:|---:|"])
    for arm, result in data["grid"].items():
        if result["retest"]:
            for stage, groups in result["retest"]["signed_failed_first_arrivals"].items():
                for name, group in groups.items():
                    values = []
                    for sign in ("positive", "negative"):
                        column = group[sign]
                        mean = f'{column["mean_ms"]:+.1f}' if column["count"] else "—"
                        values.append(f'{column["count"]} / {mean}')
                    label = "5–6 km" if name == "5_to_6_km" else ">6 km"
                    lines.append(f'| {arm} / {stage} | {label} | {group["failures"]} / {group["total"]} | '
                                 f'{values[0]} | {values[1]} | {group["unmatched"]} |')
    lines.extend(["", "## CNN 有无中心化的同一步对照（m/s）", "",
                  "| 损失 / 步数 | 沉积层 Bias | 沉积层 RMSE | 中央深部 RMSE | 左翼深部 RMSE | 右翼深部 RMSE |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm in training.ARMS:
        try:
            data["cnn"][arm] = comparison = cnn_comparison(root, arm)
        except Exception as error:
            data["cnn"][arm] = dict(comparison_error=str(error))
            comparison = {}
        paired = comparison.get("paired_steps", [])
        if not paired:
            lines.append(f"| {arm} | — | — | — | — | — |")
            continue
        last = paired[-1]
        fields = [("sediment", "updated_bias_m_s")]
        fields.extend((key, "updated_rmse_m_s") for key in ("sediment", "center_deep", "left_deep", "right_deep"))
        formatted = [f'{last["baseline"][key][metric]:.2f}→{last["centered"][key][metric]:.2f}'
                     for key, metric in fields]
        lines.append(f'| {arm} / {last["update"]} | ' + " | ".join(formatted) + " |")
    data["physics_ready"] = all(row["retest"] and row["retest"]["ready"] for row in data["grid"].values())
    data["all_requested_outputs_completed"] = (all(row["retest"] for row in data["grid"].values())
                                                and all(row.get("center_step10") for row in data["cnn"].values()))
    lines.extend(["", "箭头依次为未中心化与中心化。逐步指标、分区 Bias 和配方差异见 followup_summary.json。"
                  "无中心化权重的逐层分解见 cnn_drift_attribution.json。", ""])
    p.save_json(root / "followup_summary.json", data)
    temporary = root / "followup_report.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(root / "followup_report.md")
    p.status(root, "followup", "awaiting_confirmation", completed=data["all_requested_outputs_completed"],
             ready_for_10hz=data["physics_ready"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-l2", required=True)
    parser.add_argument("--gpu-ws", required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    p.require(not (out / "job.json").exists() and (out / "cnn_drift_attribution.json").is_file()
              and args.gpu_l2 != args.gpu_ws, "需在新目录完成归因预检并指定原两张 GPU")
    for arm, gpu in (("l2", args.gpu_l2), ("ws_duot", args.gpu_ws)):
        p.require(gpu == read_json(REPAIR / f"smooth_grid_{arm}" / "recipe.json")["visible_gpu"]
                  and args.gpu_ws == read_json(STOP1 / f"b_{arm}" / "recipe.json")["gpu_uuid"],
                  f"{arm} GPU 分配与原实验不一致")
    sources = read_json(STOP1 / "job.json")["source_sha256"]
    p.require(all(sha256(ROOT / path) == digest for path, digest in sources.items()), "原 P0 源代码已变化")
    p.save_json(out / "job.json", dict(pid=os.getpid(), host=socket.gethostname(),
                                     gpu_uuids=dict(grid_l2=args.gpu_l2, grid_ws_duot=args.gpu_ws, cnn=args.gpu_ws),
                                     source_sha256={str(file.relative_to(ROOT)): sha256(file)
                                                    for file in sorted(HERE.glob("*.py"))},
                                     command=[sys.executable, *sys.argv]))
    p.status(out, "grid_parallel", cnn_gpu=args.gpu_ws)
    exits, errors = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        grid_l2 = pool.submit(run_child, out, "grid_l2", "continue_smoothgrid.py", args.gpu_l2, "--arm", "l2")
        grid_ws = pool.submit(run_child, out, "grid_ws_duot", "continue_smoothgrid.py", args.gpu_ws, "--arm", "ws_duot")
        for name, future in (("grid_ws_duot", grid_ws), ("grid_l2", grid_l2)):
            try:
                exits[name] = future.result()
            except Exception as error:
                errors[name] = str(error)
            if name == "grid_ws_duot":
                p.status(out, "cnn_centering", cnn_gpu=args.gpu_ws)
                try:
                    exits.update(centered_cnn(out, args.gpu_ws))
                except Exception as error:
                    errors["cnn"] = str(error)
    report(out, exits, errors)
