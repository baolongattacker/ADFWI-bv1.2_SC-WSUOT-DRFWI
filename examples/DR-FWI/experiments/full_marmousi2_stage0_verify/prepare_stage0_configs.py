"""步骤三：生成并校验 Stage 0 两组受控实验配置 (s0_ws_v2_strip & s0_l2_strip)。"""

from copy import deepcopy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage0_common import (  # noqa: E402
    ARMS,
    BAND_HZ,
    CONFIGS,
    DR,
    FROZEN_12P5M,
    FROZEN_25M,
    GPU_UUID,
    RESULTS,
    ROOT,
    SEED,
    WS_V2_4P5,
    base_25m,
    environment,
    now,
)
from workflow.config import load_config, resolve_stages  # noqa: E402
from workflow.data_io import load_data, read_json, require, save_json, sha256  # noqa: E402

PROBE_REPORT = RESULTS / "probe_stage0_report.json"
CONTROLS_PATH = HERE / "controls.json"


def build_config(arm, pair):
    """按臂名与 (batch_size, checkpoint_segments) 构造完整 2 阶段 120 步 Stage 0 配置。"""
    require(arm in ARMS, f"未知实验臂: {arm}")
    stage_0a = dict(
        name="stage_0a_off6km",
        file="band_4p5_off6km",
        band_hz=list(BAND_HZ),
        updates=60,
        grad_sigma_zx=[3.0, 6.0],
        first_step_rms_targets_m_s=[10.0, 8.0, 6.0, 4.0, 2.0],
        eta_min_fraction=0.30,
    )
    stage_0b = dict(
        name="stage_0b_off11km",
        file="band_4p5_off11km",
        band_hz=list(BAND_HZ),
        updates=60,
        grad_sigma_zx=[2.0, 4.0],
        first_step_rms_targets_m_s=[8.0, 6.0, 4.0, 2.0, 1.0],
        eta_min_fraction=0.25,
    )
    if arm == "s0_ws_v2_strip":
        stage_0a.update(loss_type="ws_duot", ws_config=deepcopy(WS_V2_4P5))
        stage_0b.update(
            loss_type="hybrid",
            ws_config=deepcopy(WS_V2_4P5),
            hybrid_calibration=dict(mode="grad_norm_ratio", target_ratio=0.25, schedule=[0.0, 2.0]),
        )
    else:
        stage_0a.update(loss_type="l2_peak")
        stage_0b.update(loss_type="l2_peak")

    training = dict(
        loss_type="l2_peak",
        parameterization="grid",
        center_sediment=False,
        updates=120,
        batch_size=int(pair[0]),
        checkpoint_segments=int(pair[1]),
        allow_segment_fallback=False,
        lr=2.0,
        adam_eps=1e-8,
        betas=[0.9, 0.95],
        scheduler_type="cosine",
        decay_every=1,
        decay=1.0,
        subsequent_guard=True,
        guard_config=dict(
            max_rms=35.0,
            max_p99=100.0,
            max_clip=0.05,
            max_retries=5,
            backoff=0.5,
            max_loss_multiple=1.25,
        ),
        memory_soft_limit_fraction=0.82,
        memory_hard_limit_fraction=0.90,
    )
    cfg = base_25m(max_vel=4800.0)
    cfg["stages"] = [stage_0a, stage_0b]
    cfg["training"] = training
    cfg["diagnostics"] = dict(every=10, save_waveforms=False, gradient_step=1)
    return cfg


def bundle_fingerprints():
    """核对 Stage 0 25 m 与上游 12.5 m 冻结归档 QC 及 SHA-256。"""
    result = {}
    for folder in (FROZEN_25M, FROZEN_12P5M):
        qc = read_json(folder / "qc_report.json")
        m_sha = sha256(folder / "manifest.json")
        require(qc.get("passed") is True and qc.get("manifest_sha256") == m_sha, f"冻结归档 QC 未通过: {folder}")
        result[folder.name] = dict(manifest_sha256=m_sha, qc_sha256=sha256(folder / "qc_report.json"))
    return result


def source_fingerprints():
    """返回本实验脚本与共享工作流/传播算子/WS-dUOT 源码 SHA-256。"""
    files = [
        *HERE.glob("*.py"),
        *HERE.glob("*.sh"),
        *(DR / "workflow").glob("*.py"),
        ROOT / "ADFWI/propagator/acoustic_deepwave.py",
        ROOT / "ADFWI/fwi/misfit/ws_duot.py",
    ]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(files)) if p.is_file()}


def main():
    from workflow.model_loss import resolve_ws_params

    CONFIGS.mkdir(parents=True, exist_ok=True)
    report = read_json(PROBE_REPORT)
    bundles = bundle_fingerprints()
    require(report.get("passed") is True, "探测报告未通过，禁止生成锁定配置")
    require(
        report["bundle_manifest_sha256"] == bundles[FROZEN_25M.name]["manifest_sha256"],
        "探测使用的冻结归档与当前不一致",
    )
    pair = tuple(int(v) for v in report["selected_pair"])
    require(72 % pair[0] == 0 and pair[1] >= 1, f"非法锁定组合: {pair}")

    ctrl = dict(
        created=now(),
        gpu_uuid=GPU_UUID,
        seed=SEED,
        allow_tf32=False,
        selected_pair=list(pair),
        steps=[60, 60],
        probe_sha256=sha256(PROBE_REPORT),
        bundles=bundles,
        runtime=environment(),
        configs={},
        ws_resolved={},
        sources=source_fingerprints(),
        passed=False,
    )

    shared_views = []
    for arm in ARMS:
        cfg = build_config(arm, pair)
        path = CONFIGS / f"{arm}.yaml"
        tmp = path.with_suffix(".yaml.tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(cfg, stream, indent=2)
            stream.write("\n")
        tmp.replace(path)

        parsed = load_config(path, training=True)
        require(parsed == cfg, f"{path.name} 复读后与原配置不一致")
        resolved = resolve_stages(parsed)
        require(len(resolved) == 2 and sum(s["updates"] for s in resolved) == 120, f"{path.name} 阶段数异常")

        # 确认每个阶段均可正常通过 load_data（含后端指纹与 SHA-256 校验）
        for s in resolved:
            b = load_data(parsed, stage=s)
            expected_max_off = 6000.0 if s["file"] == "band_4p5_off6km" else 11000.0
            require(b["offsets"][b["mask"]].max() <= expected_max_off, f"{s['name']} 掩码偏移距超限")
            require(len(b["ids"]) == 72 and len(b["holdout_ids"]) == 12, f"{s['name']} 炮数异常")
            if s["ws_config"]:
                ctrl["ws_resolved"][f"{arm}/{s['name']}"] = resolve_ws_params(
                    0.002, 4501, s["band_hz"], s["ws_config"]
                )
            del b

        ctrl["configs"][path.name] = sha256(path)
        view = deepcopy(parsed)
        for st in view["stages"]:
            for k in ("loss_type", "ws_config", "hybrid_calibration"):
                st.pop(k, None)
        shared_views.append(view)

    require(shared_views[0] == shared_views[1], "两组受控实验的非损失控制量不一致！")
    ctrl["passed"] = True
    save_json(CONTROLS_PATH, ctrl)
    print(f"{now()} Configs validated OK: pair={pair}, arms={ARMS}", flush=True)
    for name, digest in ctrl["configs"].items():
        print(f"  {name}: {digest}", flush=True)


if __name__ == "__main__":
    main()
