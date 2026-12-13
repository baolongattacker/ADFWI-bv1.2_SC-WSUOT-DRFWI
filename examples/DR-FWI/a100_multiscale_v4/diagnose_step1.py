"""用冻结数据测固定 FP32 Adam 首步的下降区间，速度更新 RMS 单位为 m/s。"""

import argparse
from time import perf_counter

import numpy as np
import torch

import common as c

TARGETS = (.25, .5, 1, 2, 3, 4, 6)
HYBRID = "hybrid_to_multiscale_l2"
CASES = [(HYBRID, stage["name"]) for stage in c.STAGES]
CASES += [(arm, c.STAGES[0]["name"]) for arm in c.ARMS if arm != HYBRID]
WORK = c.ROOT / "logs/step1_line_search"
OUTPUT = c.FROZEN / "step1_line_search.json"


def frozen_input():
    """逐文件核验历史运行，兼容本次已查明的清单单一末尾换行差异。"""
    import hashlib
    path = c.FROZEN / "manifest.json"
    manifest = c.read_json(path)
    qc = c.read_json(c.FROZEN / "qc_report.json")
    probe = c.read_json(c.FROZEN / "benchmark_probe.json")
    raw = path.read_bytes()
    original = qc["manifest_sha256"]
    without_final_lf = raw[:-1] if raw.endswith(b"\n") else raw
    if (not qc["passed"] or not probe["passed"] or probe["manifest_sha256"] != original
            or original not in [hashlib.sha256(raw).hexdigest(), hashlib.sha256(without_final_lf).hexdigest()]):
        raise ValueError("历史数值门禁与冻结清单无法绑定")
    if any(c.sha(c.REPO / key) != digest for key, digest in manifest["execution"].items()):
        raise ValueError("原始诊断算子或配置已变化")
    for key, digest in manifest["artifacts"].items():
        if c.sha(c.FROZEN / key) != digest:
            raise ValueError(f"冻结波场发生变化: {key}")
    selected = probe["selected"]
    if (selected["batch_size"], selected["checkpoint_segments"]) != (4, 64):
        raise ValueError("历史吞吐配置不是 4 炮 / 64 段")
    return original


def case_path(arm, name):
    return WORK / f"{arm}.{name}.json"


def diagnose(arm, name, fingerprint):
    device, runtime = c.init_device()
    begin = perf_counter()
    model = c.read_npz(c.FROZEN / "models_and_geometry.npz")
    stage = next(s for s in c.STAGES if s["name"] == name)
    band = c.load_band(stage)
    op = c.make_operator(model, model[arm], band["wavelet"], c.PML["inversion_cells"],
                         device, trainable=True)
    obs, direct, taper = (torch.as_tensor(field, device=device)
                          for field in (band["obs"], band["direct"], c.record_taper()[None, :, None]))
    peak = c.observation_peak(obs)
    indices = np.arange(len(model["source_x_train"]))
    guard = c.make_guard(c.regional_masks(model), device)
    truth = torch.as_tensor(model["vp_true"], device=device)
    water = torch.as_tensor(model["water"], device=device)
    vp = op.model.vp
    initial = vp.detach().clone()

    def evaluate(backward=False):
        return c.training_loss(op, obs, direct, peak, taper, indices, 4, 64, backward=backward)

    before = evaluate(backward=True)
    raw_gradient = vp.grad.detach().clone()
    vp.grad = c.smooth_gradient(vp.grad, int(model["water"][:, 0].sum()), stage["sigma_zx"])
    fixed_gradient = vp.grad.detach().clone()
    result = dict(state="running", arm=arm, stage=name, frequency_hz=stage["band_hz"],
                  objective_before=before, gpu_uuid=runtime["gpu_uuid"], rows=[],
                  original_manifest_sha256=fingerprint, gradient_seconds=perf_counter()-begin)
    for target in TARGETS:
        with torch.no_grad():
            calibration = c.calibrate(vp, truth, water, guard, target)
            adam = c.make_adam(vp, calibration["lr"], calibration["eps"])
            adam.step()
            c.project(vp, truth, water)
            delta = vp - initial
            physical = guard.inspect(initial, vp)
            slope = float((raw_gradient.double() * delta.double()).sum())
            water_delta = float(delta[water].abs().max())
        try:
            candidate = evaluate()
        finally:
            with torch.no_grad():
                vp.copy_(initial)
        if not torch.equal(vp.grad, fixed_gradient):
            raise RuntimeError("候选正演修改了固定梯度")
        row = dict(target_rms_m_s=target, actual_rms_m_s=physical["rms_m_s"],
                   objective_candidate=candidate, ratio=candidate/before, lr=calibration["lr"],
                   raw_gradient_dot_actual_update=slope, water_update_max_m_s=water_delta,
                   physical_guard_reasons=physical["reasons"], strict_descent=candidate < before)
        result["rows"].append(row)
        print(arm, name, row, flush=True)
        if target == TARGETS[0] and candidate >= before:
            result.update(state="small_step_failed", elapsed_s=perf_counter()-begin)
            c.save_json(case_path(arm, name), result)
            return False
        c.save_json(case_path(arm, name), result)
    best = min(result["rows"], key=lambda row: row["objective_candidate"])
    result.update(state="completed", sampled_minimum_rms_m_s=best["target_rms_m_s"],
                  elapsed_s=perf_counter()-begin)
    c.save_json(case_path(arm, name), result)
    return True


def merge():
    rows = [c.read_json(case_path(*case)) for case in CASES if case_path(*case).is_file()]
    finished = len(rows) == len(CASES) and all(row["state"] == "completed" for row in rows)
    c.save_json(OUTPUT, dict(passed=finished, target_rms_m_s=list(TARGETS), cases=rows,
                            batch_size=4, checkpoint_segments=64))
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", type=int)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        raise SystemExit(0 if merge() else 1)
    WORK.mkdir(parents=True, exist_ok=True)
    fingerprint = frozen_input()
    for idx in args.cases:
        if any(c.read_json(path).get("state") == "small_step_failed" for path in WORK.glob("*.json")):
            raise SystemExit(1)
        case = CASES[idx]
        if case_path(*case).exists():
            raise FileExistsError(case_path(*case))
        if not diagnose(*case, fingerprint):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
