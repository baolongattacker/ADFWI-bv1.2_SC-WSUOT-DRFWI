"""Compare continuous vs resumed checkpoints (network, adam, scheduler, vp, hybrid, snapshots)."""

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

from workflow.data_io import read_checkpoint, save_json, sha256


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


def _max_float(obj):
    if isinstance(obj, float):
        return obj
    if isinstance(obj, dict):
        vals = [_max_float(v) for v in obj.values()]
        return max(vals) if vals else 0.0
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuous-dir", type=Path, required=True)
    parser.add_argument("--resumed-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    c_cont = read_checkpoint(args.continuous_dir / "artifacts/checkpoint.pt")
    c_res = read_checkpoint(args.resumed_dir / "artifacts/checkpoint.pt")

    vp_diff = float((c_cont["vp"] - c_res["vp"]).abs().max())
    vp_rel = float((c_cont["vp"] - c_res["vp"]).norm() / c_cont["vp"].norm())
    net_diffs = _tensor_dict_diff(c_cont["network"], c_res["network"])
    net_max = _max_float(net_diffs)

    opt_state_diffs = _tensor_dict_diff(c_cont["adam"]["state"], c_res["adam"]["state"])
    opt_max_tensor_diff = _max_float(opt_state_diffs)
    opt_pg_equal = (c_cont["adam"]["param_groups"] == c_res["adam"]["param_groups"])
    lr_diffs = [
        abs(g1["lr"] - g2["lr"])
        for g1, g2 in zip(c_cont["adam"]["param_groups"], c_res["adam"]["param_groups"])
    ]
    sch_equal = (c_cont["scheduler"] == c_res["scheduler"])
    sch_last_epoch_equal = (c_cont["scheduler"]["last_epoch"] == c_res["scheduler"]["last_epoch"])
    sch_base_lr_diff = max(abs(a - b) for a, b in zip(c_cont["scheduler"]["base_lrs"], c_res["scheduler"]["base_lrs"]))
    sch_last_lr_diff = max(abs(a - b) for a, b in zip(c_cont["scheduler"]["_last_lr"], c_res["scheduler"]["_last_lr"]))

    hyb_cont = c_cont.get("hybrid_lambda_bases", {})
    hyb_res = c_res.get("hybrid_lambda_bases", {})
    hyb_diff = max((abs(hyb_cont[k] - hyb_res[k]) for k in hyb_cont), default=0.0)

    step_idx = len(c_cont["history"]) - 1
    s_cont = c_cont["history"][step_idx]
    s_res = c_res["history"][step_idx]
    obj_before_diff = abs(s_cont["objective_before_update"] - s_res["objective_before_update"])
    obj_after_diff = abs(s_cont.get("objective_after_update", 0.0) - s_res.get("objective_after_update", 0.0))
    rms_diff = abs(s_cont["rms_update_m_s"] - s_res["rms_update_m_s"])

    snap_cont = args.continuous_dir / "artifacts/gradient_snapshot.npz"
    snap_res = args.resumed_dir / "artifacts/gradient_snapshot.npz"
    snap_exists = snap_res.is_file()
    snap_sha_match = (sha256(snap_cont) == sha256(snap_res)) if (snap_cont.is_file() and snap_exists) else False
    snap_grad_max_diff = None
    if snap_cont.is_file() and snap_exists:
        with np.load(snap_cont) as s1, np.load(snap_res) as s2:
            snap_grad_max_diff = float(np.max(np.abs(s1["gradient_vp"] - s2["gradient_vp"])))

    diag_res = [json.loads(l) for l in (args.resumed_dir / "report/diagnostic_history.jsonl").read_text().splitlines()]
    diag_steps = [r["update"] for r in diag_res]

    passed = (
        vp_diff <= 1e-3
        and vp_rel <= 1e-6
        and opt_max_tensor_diff <= 1e-3
        and max(lr_diffs) <= 1e-8
        and sch_last_epoch_equal
        and sch_base_lr_diff <= 1e-8
        and sch_last_lr_diff <= 1e-8
        and hyb_diff <= 1e-6
        and obj_before_diff <= 1e-2
        and obj_after_diff <= 1e-2
        and rms_diff <= 1e-3
        and snap_exists
        and diag_steps == list(range(len(c_cont["history"]) + 1))
    )
    report = dict(
        passed=passed,
        continuous_dir=str(args.continuous_dir),
        resumed_dir=str(args.resumed_dir),
        updates=c_res["update"],
        vp_max_abs_diff_m_s=vp_diff,
        vp_rel_l2_diff=vp_rel,
        network_max_abs_diff=net_max,
        adam_max_tensor_diff=opt_max_tensor_diff,
        adam_param_groups_exact_equal=opt_pg_equal,
        adam_lr_max_diff=max(lr_diffs),
        scheduler_exact_equal=sch_equal,
        scheduler_last_epoch=c_res["scheduler"]["last_epoch"],
        scheduler_base_lr_diff=sch_base_lr_diff,
        scheduler_last_lr_diff=sch_last_lr_diff,
        hybrid_lambda_max_diff=hyb_diff,
        hybrid_lambda_cont=hyb_cont,
        hybrid_lambda_res=hyb_res,
        last_step_obj_before_cont=s_cont["objective_before_update"],
        last_step_obj_before_res=s_res["objective_before_update"],
        last_step_obj_before_diff=obj_before_diff,
        last_step_obj_after_cont=s_cont.get("objective_after_update"),
        last_step_obj_after_res=s_res.get("objective_after_update"),
        last_step_obj_after_diff=obj_after_diff,
        last_step_rms_cont=s_cont["rms_update_m_s"],
        last_step_rms_res=s_res["rms_update_m_s"],
        last_step_rms_diff=rms_diff,
        gradient_snapshot_restored=snap_exists,
        gradient_snapshot_sha_match=snap_sha_match,
        gradient_snapshot_grad_max_diff=snap_grad_max_diff,
        diagnostic_history_steps=diag_steps,
    )
    save_json(args.out_json, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
