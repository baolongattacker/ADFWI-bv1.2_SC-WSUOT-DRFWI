"""核验 A10 显存回归和续跑来源，写入本轮独立运行清单。"""

import json
import sys
from pathlib import Path

from fix_checkpoint_metadata import CHECKPOINT_SOURCE_SHA256

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as c


def main():
    manifest, fingerprint, _ = c.validated_manifest()
    cfg_rel = str(c.CONFIG_PATH.relative_to(c.REPO))
    if c.sha(c.CONFIG_PATH) != manifest["execution"][cfg_rel]:
        raise ValueError("物理配置文件 SHA256 与历史冻结清单不一致")
    here = Path(__file__).resolve().parent
    smoke = c.ROOT / "results/memory_preflight_fixed"
    trials = {}
    histories = {}
    for segments, target in ((16, 73), (32, 73)):
        trial = smoke / f"l2_seg{segments}"
        status = c.read_json(trial / "status.json")
        memory = [json.loads(line) for line in (trial / "memory.jsonl").read_text().splitlines()]
        memory_stop = (segments == 16 and status["state"] == "failed"
                       and memory[-1]["peak_memory_fraction"] >= .75
                       and "峰值保留显存" in status.get("error", ""))
        if memory_stop:
            history = [json.loads(line) for line in (trial / "history.jsonl").read_text().splitlines()]
            if len(history) < 72:
                raise ValueError("16 段未在显存触发前完成最小续跑等价样本")
        else:
            summary = c.read_json(trial / "summary.json")
            history = summary["history"]
            if (summary["manifest_sha256"] != fingerprint or summary["completed_steps"] != target
                    or status["state"] != "partial" or len(history) != target):
                raise ValueError(f"{segments} 段续跑未完成既定接受步")
        if [row["step"] for row in history] != list(range(1, len(history) + 1)):
            raise ValueError(f"{segments} 段接受步序列有缺口")
        profile = [row for row in history if row["step"] > 70]
        if any(row["water_update_max_abs_m_s"] != 0 or row["peak_memory_fraction"] >= .75
               for row in profile):
            raise ValueError(f"{segments} 段续跑水层或接受步显存门禁失败")
        retained = [row["allocated_bytes"] for row in memory if row["phase"] == "training"]
        if max(retained) - min(retained) > 2 * 2**20:
            raise ValueError(f"{segments} 段仍有跨步活动 GPU 分配累积")
        histories[segments] = history
        trials[str(segments)] = dict(
            checkpoint_at_start=str(c.ROOT / "results/l2_to_multiscale_l2/checkpoints/step_0070.pt"),
            accepted_steps=[row["step"] for row in profile], memory_stop=memory_stop,
            live_allocated_bytes_after_training=retained,
            max_peak_allocated_bytes=max(row["peak_allocated_bytes"] for row in memory),
            max_peak_reserved_bytes=max(row["peak_reserved_bytes"] for row in memory),
            max_peak_memory_fraction=max(row["peak_memory_fraction"] for row in memory),
            water_max_abs_m_s=0.0,
            executed_segments=sorted({row["checkpoint_segments"] for row in profile}),
            history_sha256=c.sha(trial / "history.jsonl"), memory_sha256=c.sha(trial / "memory.jsonl"),
        )
    errors = []
    for i in range(70, min(len(histories[16]), len(histories[32]))):
        left, right = histories[16][i], histories[32][i]
        tv = (abs(left["post_loss"] - right["post_loss"]) / abs(left["post_loss"]))
        errors.append(tv)
    if len(errors) < 2 or not all(np.isfinite(err) and err < 1e-5 for err in errors):
        raise ValueError("16/32 段实测续跑目标误差超过 1e-5")
    original_profile = c.ROOT / "results/memory_preflight/l2_seg16/history.jsonl"
    old = [json.loads(line) for line in original_profile.read_text().splitlines()]
    unpatched_diffs = []
    for i, actual in enumerate(histories[16][70:], start=70):
        expected = old[i]
        rel = abs(actual["post_loss"] - expected["post_loss"]) / abs(expected["post_loss"])
        unpatched_diffs.append(rel)
    if not all(np.isfinite(err) and err < 1e-5 for err in unpatched_diffs):
        raise ValueError("释放冗余指纹后，16 段的接受步目标偏离未修补版本")
    for arm in ("l2_to_multiscale_l2", "hybrid_to_multiscale_l2"):
        run = c.ROOT / "results" / arm
        if not (run / "checkpoints/step_0070.pt").is_file():
            raise FileNotFoundError(run / "checkpoints/step_0070.pt")
    baseline = c.read_json(c.BACKEND / "reports/eval_report.json")
    reference = next(row for row in baseline["stages"]["DW-S5"]["candidates"]
                     if (row["width"], row["batch_size"], row["checkpoint_segments"], row["storage_mode"])
                     == (20, 12, 32, "device"))
    if reference["eligible"] is not True:
        raise ValueError("32 段基准未通过 DW-S5")
    selected = 32 if (trials["16"]["max_peak_memory_fraction"] >= .70
                      or trials["16"]["executed_segments"] != [16]) else 16
    archives = {}
    for arm in ("l2_to_multiscale_l2", "hybrid_to_multiscale_l2"):
        run = c.ROOT / "results" / arm
        archives[arm] = {name: c.sha(run / name) for name in ("checkpoints/step_0070.pt", "history.jsonl")}
    target = Path(sys.argv[1])
    if not target.is_absolute() or not target.is_relative_to(c.ROOT / "logs") or target.exists():
        raise ValueError("独立日志目录中的修复清单必须是新文件")
    c.save_json(target, dict(
        frozen_manifest_sha256=fingerprint, frozen_qc_report_sha256=c.sha(c.FROZEN / "qc_report.json"),
        config_sha256=c.sha(c.CONFIG_PATH), frozen_artifact_sha256=manifest["artifacts"],
        original_archives_sha256=archives, original_runner_sha256=c.sha(c.ROOT / "run_v4_dw.py"),
        recovery_sha256=c.file_hashes([*here.glob("*.py"), *here.glob("*.sh")]),
        batch_size=12, initial_checkpoint_segments=selected, fallback_threshold=.70, hard_memory_gate=.75,
        preflight=trials, relative_loss_diff_16_vs_32=errors,
        relative_loss_diff_patched_vs_unpatched_16=unpatched_diffs,
        deepwave_checkpoint_source_sha256=CHECKPOINT_SOURCE_SHA256,
        changes=["strip wavefield tensors from checkpoint segmentation metadata inside each process",
                 "clear CUDA allocator cache at frequency boundaries and around holdout",
                 "release temporary gradients and operators, sample allocated and reserved each step",
                 "rebase inherited diagnostic paths into new output directories"],
        diagnosis="each training gradient left eight active full-grid CPML buffers (about 62.3 MiB); "
                  "the first-segment AuxiliaryState was retained by the checkpoint fingerprint. "
                  "Unused reserved cache also accumulated across training and holdout layouts.",
        prepatch_probe_log="logs/memory_allocator_probe.log",
        patched_probe_log="logs/memory_allocator_metadata_probe.log",
        prepatch_regression_log="logs/memory_preflight_16.log",
    ))
    print(selected)


if __name__ == "__main__":
    main()
