"""S0 GPU checkpoint resume equivalence check (2+1 steps vs continuous 3 steps on same GPU)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[5]
DRFWI = REPO / "examples/DR-FWI"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(DRFWI))

from workflow.config import load_config
from workflow.data_io import read_checkpoint, save_json, sha256
from workflow.engine import run


def _tensor_dict_diff(d1, d2):
    diffs = {}
    for k in d1:
        v1, v2 = d1[k], d2[k]
        if isinstance(v1, torch.Tensor):
            diffs[str(k)] = float((v1.float() - v2.float()).abs().max())
        elif isinstance(v1, dict):
            diffs[str(k)] = _tensor_dict_diff(v1, v2)
        else:
            diffs[str(k)] = (v1 == v2)
    return diffs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--continuous-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    cfg = load_config(args.config, training=True)
    out = args.out_dir.resolve()
    prefix_dir = out / "prefix_2"
    resumed_dir = out / "resumed_3"

    # 1. Run first 2 steps of the 3-step schedule
    run(cfg, args.seed, prefix_dir, device="cuda:0", max_updates=2)
    # 2. Resume to step 3 using the saved checkpoint
    run(cfg, args.seed, resumed_dir, device="cuda:0", resume=prefix_dir / "artifacts/checkpoint.pt")

    c_cont = read_checkpoint(args.continuous_dir / "artifacts/checkpoint.pt")
    c_res = read_checkpoint(resumed_dir / "artifacts/checkpoint.pt")

    vp_diff = float((c_cont["vp"] - c_res["vp"]).abs().max())
    vp_rel = float((c_cont["vp"] - c_res["vp"]).norm() / c_cont["vp"].norm())
    net_diffs = _tensor_dict_diff(c_cont["network"], c_res["network"])
    net_max = max(v for v in net_diffs.values() if isinstance(v, float))

    opt_state_diffs = _tensor_dict_diff(c_cont["optimizer"]["state"], c_res["optimizer"]["state"])
    opt_pg_equal = (c_cont["optimizer"]["param_groups"] == c_res["optimizer"]["param_groups"])
    sch_equal = (c_cont["scheduler"] == c_res["scheduler"])
    hyb_equal = (c_cont.get("hybrid_lambda_bases") == c_res.get("hybrid_lambda_bases"))

    # Flatten optimizer tensor max diff
    def max_float(obj):
        if isinstance(obj, float):
            return obj
        if isinstance(obj, dict):
            vals = [max_float(v) for v in obj.values()]
            return max(vals) if vals else 0.0
        return 0.0

    opt_max_tensor_diff = max_float(opt_state_diffs)
    # Check max lr diff in param_groups if floating point diff exists
    lr_diffs = [
        abs(g1["lr"] - g2["lr"])
        for g1, g2 in zip(c_cont["optimizer"]["param_groups"], c_res["optimizer"]["param_groups"])
    ]
    sch_last_epoch_equal = (c_cont["scheduler"]["last_epoch"] == c_res["scheduler"]["last_epoch"])
    sch_base_lr_diff = max(abs(a - b) for a, b in zip(c_cont["scheduler"]["base_lrs"], c_res["scheduler"]["base_lrs"]))
    sch_last_lr_diff = max(abs(a - b) for a, b in zip(c_cont["scheduler"]["_last_lr"], c_res["scheduler"]["_last_lr"]))

    step3_cont = c_cont["history"][2]
    step3_res = c_res["history"][2]
    obj_before_diff = abs(step3_cont["objective_before_update"] - step3_res["objective_before_update"])
    obj_after_diff = abs(step3_cont.get("objective_after_update", 0.0) - step3_res.get("objective_after_update", 0.0))
    rms_diff = abs(step3_cont["rms_update_m_s"] - step3_res["rms_update_m_s"])

    # Check gradient snapshot restoration
    snap_cont = args.continuous_dir / "artifacts/gradient_snapshot.npz"
    snap_res = resumed_dir / "artifacts/gradient_snapshot.npz"
    snap_exists = snap_res.is_file()
    snap_sha_match = (sha256(snap_cont) == sha256(snap_res)) if (snap_cont.is_file() and snap_exists) else False
    if snap_cont.is_file() and snap_exists:
        with np.load(snap_cont) as s1, np.load(snap_res) as s2:
            snap_grad_max_diff = float(np.max(np.abs(s1["gradient_vp"] - s2["gradient_vp"])))
    else:
        snap_grad_max_diff = None

    # Check diagnostic_history restored + appended step 3
    diag_res = [json.loads(l) for l in (resumed_dir / "report/diagnostic_history.jsonl").read_text().splitlines()]
    diag_steps = [r["update"] for r in diag_res]

    passed = (
        vp_diff <= 1e-4
        and net_max <= 1e-5
        and opt_max_tensor_diff <= 1e-4
        and max(lr_diffs) <= 1e-10
        and sch_last_epoch_equal
        and sch_base_lr_diff <= 1e-10
        and sch_last_lr_diff <= 1e-10
        and obj_before_diff <= 1e-3
        and obj_after_diff <= 1e-3
        and rms_diff <= 1e-4
        and snap_exists
        and diag_steps == [0, 1, 2, 3]
    )
    report = dict(
        passed=passed,
        config=str(args.config),
        continuous_dir=str(args.continuous_dir),
        resumed_dir=str(resumed_dir),
        vp_max_abs_diff_m_s=vp_diff,
        vp_rel_l2_diff=vp_rel,
        network_max_abs_diff=net_max,
        optimizer_max_tensor_diff=opt_max_tensor_diff,
        optimizer_param_groups_exact_equal=opt_pg_equal,
        optimizer_lr_max_diff=max(lr_diffs),
        scheduler_exact_equal=sch_equal,
        scheduler_last_epoch_equal=sch_last_epoch_equal,
        scheduler_base_lr_diff=sch_base_lr_diff,
        scheduler_last_lr_diff=sch_last_lr_diff,
        hybrid_lambda_bases_exact_equal=hyb_equal,
        hybrid_lambda_cont=c_cont.get("hybrid_lambda_bases"),
        hybrid_lambda_res=c_res.get("hybrid_lambda_bases"),
        step3_obj_before_cont=step3_cont["objective_before_update"],
        step3_obj_before_res=step3_res["objective_before_update"],
        step3_obj_before_diff=obj_before_diff,
        step3_obj_after_cont=step3_cont.get("objective_after_update"),
        step3_obj_after_res=step3_res.get("objective_after_update"),
        step3_obj_after_diff=obj_after_diff,
        step3_rms_cont=step3_cont["rms_update_m_s"],
        step3_rms_res=step3_res["rms_update_m_s"],
        step3_rms_diff=rms_diff,
        gradient_snapshot_restored=snap_exists,
        gradient_snapshot_sha_match=snap_sha_match,
        gradient_snapshot_grad_max_diff=snap_grad_max_diff,
        diagnostic_history_steps=diag_steps,
    )
    save_json(out / "resume_comparison.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
