"""只读检查 S2.4 单步 GPU 产物，并用冻结 S0 梯度复核 S2.3c 的 1 m/s 方向。"""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import torch

D = Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
from workflow.data_io import read_checkpoint, read_json, sha256
from workflow.model_loss import make_network


def check(name):
    """从单步目录读取真实物理步和检查点，返回 m/s、字节和秒为单位的验收记录。"""
    arm = D/"smoke"/name
    rep,art = arm/"report",arm/"artifacts"
    assert read_json(rep/"run_status.json")=={"state":"completed","updates":1}
    assert read_json(rep/"continuity.json")["max_absolute_m_s"]==0
    assert read_json(rep/"first_step_gate.json")["passed"]
    audit = read_json(D/"alignment.json")
    recipe = read_json(art/"recipe.json")["recipe"]
    assert read_json(rep/"ws_params_stage_1.json")==audit["ws"]
    for k in ("fingerprints","training_shots","holdout_shots","seed","preprocessing","backend_fingerprint","band_hz"):
        assert recipe[k]==audit["baseline"][k],k
    tr=recipe["training"]
    assert [json.loads(x)["update"] for x in (rep/"diagnostic_history.jsonl").read_text().splitlines()]==[0,1]
    assert sha256(rep/"holdout_prediction.npz")==read_json(rep/"holdout_metrics.json")["prediction_sha256"]
    row=json.loads((rep/"metrics.jsonl").read_text())
    assert abs(row["objective_before_update"]-146.978)<0.001
    assert abs(row["rms_update_m_s"]/2-1)<=.02 and row["water_max_delta_m_s"]==0
    assert row["retries"]==0 and row["memory"]["peak_memory_fraction"]<.70
    assert not row["memory_fallback"] and not (rep/"rejected_step.json").exists()
    assert sha256(art/"gradient_snapshot.npz")==row["gradient_snapshot_sha256"]
    state=read_checkpoint(art/"checkpoint.pt")
    assert state["update"]==1 and len(state["adam"]["state"])==1
    cnn=tr["parameterization"]=="deep_cnn"
    net=make_network(tr["parameterization"],"cpu",center_sediment=False,grid_sigma=tr.get("grid_sigma",4),
                     **{k:v for k,v in tr.items() if k.startswith("cnn_")})
    answer={k:row[k] for k in ("objective_before_update","objective_after_update","rms_update_m_s",
        "water_max_delta_m_s","effective_lr","update_seconds","direction_cosine","retries","memory")}
    offline=read_json(D.parent/"s2_cnn_diag/s23c_split.json")
    if cnn:
        model=offline["models"]["CNN_2blk"]
        reference=model["steps"]["B"]["Adam"]["WS"]
        conv={k:v for k,v in net.named_parameters() if not v.requires_grad}
        assert sum(v.numel() for v in conv.values())==41216
        assert list(row["gradient_l2"])==["network.backbone.FNN_in.0.weight"]
        assert hashlib.sha256(b"".join(v.detach().numpy().tobytes() for v in conv.values())).hexdigest()==model["info"]["conv_sha256"]
        for k,v in conv.items():
            assert torch.equal(v.detach().view(torch.uint8),state["network"][k].view(torch.uint8))
        answer["frozen_conv_max_abs_delta"]=max((v-state["network"][k]).abs().max().item() for k,v in conv.items())
    else:
        reference=offline["references"]["SmoothGrid"]["steps"]["Adam"]["WS"]
        assert net.network.sigma==4 and "grad_sigma_zx" not in tr
    with np.load(art/"gradient_snapshot.npz") as snap:
        before=torch.from_numpy(snap["vp_before"])
        delta=torch.from_numpy(snap["vp_after"])-before
        assert torch.equal(state["vp"],before+delta)
        assert delta[:37].count_nonzero()==0
        g=torch.from_numpy(snap["gradient_vp"])[37:].double()
    with np.load(art/"final_model.npz") as f:
        assert np.array_equal(f["vp"],state["vp"].numpy())
    path=D.parent/"s0_gpu_acceptance_20261214/ablation_3step/runs/d_cnn_ws/artifacts/gradient_snapshot.npz"
    assert sha256(path)==offline["inputs"][str(path.relative_to(D.parents[3]))]
    with np.load(path) as snap:
        assert np.array_equal(before.numpy(),snap["vp_before"])
        g0=torch.from_numpy(snap["gradient_vp"])[37:]
    answer["relative_gradient_error_vs_S0"]=float((g-g0).norm()/g0.double().norm())
    # 固定一份 S0 速度梯度做纯 CPU 映射，与真实 2 m/s GPU 更新比较方向。
    adam=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=reference["eta"],
                          betas=tuple(tr["betas"]),eps=tr["adam_eps"])
    net()[37:].backward(g0.float())
    adam.step()
    with torch.no_grad():
        ref=(before+net()-before)[37:].double().flatten()
        answer["replayed_reference_rms_m_s"]=float(ref.square().mean().sqrt())
        assert abs(answer["replayed_reference_rms_m_s"]-reference["finite"]["rms_m_s"])<1.e-5
        answer["cosine_vs_s23c_1m"]=float(torch.cosine_similarity(ref,delta[37:].double().flatten(),dim=0))
    print(name,json.dumps(answer,indent=2),flush=True)
    return answer


if __name__=="__main__":
    torch.set_num_threads(2)
    qc={name:check(name) for name in ("cnn_2blk_fnn_only_ws_1","smooth_grid_ws_1")}
    with (D/"smoke_qc.json").open("x") as f:
        json.dump(qc,f,indent=2,allow_nan=False)
