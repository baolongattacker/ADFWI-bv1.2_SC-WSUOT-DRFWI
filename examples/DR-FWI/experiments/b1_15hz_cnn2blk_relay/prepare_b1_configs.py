"""B1 只读复用 S3 的训练配方、冻结炮集、S2.4 参数化及 S3-A 显存探测。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
S3 = HERE.parent/"s3_budget_and_11hz_protect"
GRID = S3/"runs/s3_f5_11hz_protect"
S24 = HERE.parent/"s24_cnn2blk_20step"
CNN = S24/"cnn_2blk_fnn_only_ws_20.yaml"
LOCAL = HERE.parent/"s2_cnn_diag/s23c_split.json"
PROBE = S3/"baselines_and_6arm/results/probe_ckpt1_report.json"
START = GRID/"artifacts/stage_models/stage_2_11hz.npz"
END = GRID/"artifacts/stage_models/stage_3_15hz.npz"
VP = HERE/"inputs/stage_2_11hz_vp.npy"
NAMES = ["b1_cnn2blk_b_15hz","b1_smooth_grid_15hz"]
sys.path.append(str(S3))
import prepare_s3_configs as old
from formal_common import ROOT, FROZEN, UUIDS, BANDS, HOLD, SEED, bind, environment, verify_bundle, now
from workflow.config import load_config, resolve_stages


def fingerprints():
    """记录 B1 源码、核心实现、历史模型与评测文件的仓库相对路径和 SHA-256。"""
    from workflow.data_io import sha256
    paths = [*HERE.glob("*.py"), HERE/"launch_b1_dual_gpu.sh", ROOT/"ADFWI/dip/model/CNN.py",
             CNN, LOCAL, S24/"smoke_qc.json", START, END, GRID/"config.yaml", GRID/"s3_eval.json",
             GRID/"report/metrics.jsonl", GRID/"report/diagnostic_history.jsonl", S3/"controls.json"]
    if PROBE.exists():
        paths.extend([PROBE, S3/"baselines_and_6arm/controls.json"])
    return {**old.sources(), **{str(p.relative_to(ROOT)):sha256(p) for p in paths}}


def execution(bundle):
    """输入冻结文件指纹，按已通过的门禁返回每批炮数、检查点分段数和显存比例。"""
    from workflow.data_io import read_json, require
    report = read_json(PROBE) if PROBE.exists() else {}
    valid = [r for r in report.get("candidates",[]) if r["pair"]==report.get("selected")
             and r.get("eligible") and all(r["gates"][k] for k in ("speed","memory","equivalent"))]
    if not report.get("passed") or not valid:
        return dict(batch_size=12,checkpoint_segments=16,memory_soft_limit_fraction=.75,
                    memory_hard_limit_fraction=.85)
    ctrl = read_json(S3/"baselines_and_6arm/controls.json")
    options = ctrl["execution"]["s3_f0_l2_peak"]
    require(report["bundle"]==bundle and ctrl["passed"] and
            report["selected"]==ctrl["selected"]==[options["batch_size"],options["checkpoint_segments"]],
            "S3-A 探测与实际运行设置不一致")
    return options


def prepare():
    """提取第 200 步 FP32 Vp [z,x] 并构建两种零增量模型，仅做连续性和冻结权重检查。"""
    from dispatch import inventory
    dest = HERE/"controls.json"
    if dest.exists():
        raise FileExistsError(dest)
    cards = inventory()
    torch = bind(UUIDS[0])
    from workflow.data_io import load_data, require, read_json, sha256, save_json
    from workflow.model_loss import build_stage
    from workflow.engine import _velocity
    bundle = verify_bundle()
    ctrl, ev = read_json(S3/"controls.json"), read_json(GRID/"s3_eval.json")
    base = load_config(GRID/"config.yaml",training=True)
    env = environment()
    require(ctrl["passed"] and bundle==ctrl["bundle"] and old.sources()==ctrl["sources"]
            and base==old.config_for(GRID.name) and sha256(GRID/"config.yaml")==ctrl["configs"][GRID.name]
            and env["packages"]==ctrl["environment"]["packages"] and ctrl["holdout_ws"]==old.SAFE
            and read_json(GRID/"state.json")["state"]=="completed"
            and ev["controls_sha256"]==sha256(S3/"controls.json") and ev["updates"]==280
            and sha256(GRID/"report/metrics.jsonl")==ev["metrics_sha256"]
            and sha256(GRID/"report/diagnostic_history.jsonl")==ev["diagnostics_sha256"],"S3 来源变化")
    for path,entry,step in zip([START,END],ev["stages"][-2:],[200,280],strict=True):
        require(sha256(path)==entry["model_sha256"] and entry["update"]==step,"Grid 终模变化")
    opts = execution(bundle)
    print("SHA-256 OK",bundle,opts,flush=True)
    meta = read_json(FROZEN/"manifest.json")
    require(meta["dx_m"]==meta["dz_m"]==12.5 and meta["water_rows"]==37 and
            meta["bands"]["band_15"]["file"]=="bands/band_15.npz","网格或频带不符")
    with np.load(START) as s, np.load(FROZEN/"models_and_geometry.npz") as f:
        vp = s["vp"]
        require(vp.shape==(221,601) and vp.dtype==np.float32 and np.isfinite(vp).all()
                and np.array_equal(s["rho"],f["rho"]) and np.array_equal(vp[:37],f["vp_true"][:37]),
                "第 200 步模型或水层异常")
    if not VP.exists():
        with VP.open("xb") as stream:
            np.save(stream,vp,allow_pickle=False)
    saved = np.load(VP,allow_pickle=False)
    require(saved.dtype==vp.dtype and saved.shape==vp.shape and saved.tobytes()==vp.tobytes(),"初模比特不同")
    s24 = load_config(CNN,training=True)["training"]
    require(sha256(CNN)==read_json(S24/"alignment.json")[CNN.name]["sha256"] and
            read_json(S24/"smoke_qc.json")["cnn_2blk_fnn_only_ws_1"]["frozen_conv_max_abs_delta"]==0
            and s24["parameterization"]=="deep_cnn" and not s24["center_sediment"] and
            s24["cnn_freeze_conv"],"S2.4 B 配方不符")
    response = read_json(LOCAL)["models"]["CNN_2blk"]
    width = response["local"]["B"]["probes"]["core_pixel"]["peak_width"]
    # 核心单点 JJᵀ 半高半宽取横、垂算术平均。两次高斯卷积的等效宽度按给定公式换算。
    half = (width["x"]["hwhm_m"]+width["z"]["hwhm_m"])/2
    sigma = round(half/(1.665*meta["dx_m"]),2)
    matching = dict(source=str(LOCAL.relative_to(ROOT)),probe="CNN_2blk/B/core_pixel",width=width,
                    halfwidth_m=half,formula="round(mean(x,z) / (1.665 * 12.5), 2)",grid_sigma=sigma)
    print("HWHM",half,"m, sigma",sigma,flush=True)
    stage = base.pop("stages")[-1]
    original = stage.pop("grad_sigma_zx")
    base.update(stages=[stage],initial_vp=str(VP.relative_to(ROOT)))
    base["training"].update(updates=80,**opts)
    configs, checks = {}, {}
    for i,name in enumerate(NAMES):
        cfg = deepcopy(base)
        tr = cfg["training"]
        if i==0:
            tr.update({k:v for k,v in s24.items() if k.startswith("cnn_") or k in
                       ("parameterization","lr","center_sediment")})
            tr.update(cnn_unit=1000.,cnn_random_state_num=100)
        else:
            tr.update(parameterization="smooth_grid",grid_sigma=sigma,center_sediment=False,lr=2.)
        path = HERE/"configs"/(name+".yaml")
        if not path.exists():
            with path.open("x") as file:
                file.write(json.dumps(cfg,indent=2)+"\n")
        parsed = load_config(path,training=True)
        resolved, = resolve_stages(parsed)
        require(parsed==cfg and resolved["grad_sigma_zx"] is None and resolved["band_hz"]==[2.5,15.]
                and resolved["file"]=="band_15" and resolved["updates"]==80,"阶段解析异常")
        b = load_data(parsed,stage=resolved)
        require(b["obs"].shape==(48,5501,151) and b["mask"].all() and (b["holdout_ids"]-1).tolist()==HOLD
                and b["water_rows"]==37 and np.array_equal(b["data"]["start"],vp),"起点或炮集异常")
        prop,net,loss = build_stage(parsed,b,b["data"]["start"],"cuda:0",stage=resolved)
        difference = float(np.max(np.abs(_velocity(prop).cpu().numpy()-vp)))
        active = {k:p.numel() for k,p in net.named_parameters() if p.requires_grad}
        require(difference==0. and loss.loss_type=="l2_peak","干跑不连续或损失不符")
        if i==0:
            weight = net.network.backbone.FNN_in[0].weight
            conv = b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters() if not p.requires_grad)
            require(active=={"network.backbone.FNN_in.0.weight":54476800} and
                    hashlib.sha256(weight.detach().cpu().numpy().tobytes()).hexdigest()==response["info"]["W_sha256"]
                    and hashlib.sha256(conv).hexdigest()==response["info"]["conv_sha256"],"初始化或卷积冻结不符")
        configs[name] = sha256(path)
        checks[name] = dict(max_absolute_m_s=difference,trainable=active,stage=resolved,training=tr)
        print(name,"build_stage OK",difference,active,flush=True)
        del prop,net,loss,b
        torch.cuda.empty_cache()
    save_json(dest,dict(passed=True,environment=env,seed=SEED,tf32=False,inventory=cards,arms=NAMES,uuids=UUIDS,
              selected=[opts["batch_size"],opts["checkpoint_segments"]],execution=opts,checks=checks,
              grid_sigma=sigma,matching=matching,cnn_activation="LeakyReLU(0.1)",cnn_dropout=0.,
              inputs=dict(sha256=sha256(VP),max_abs_diff=float(np.max(abs(saved-vp))),water_rows_equal=37),
              bundle=bundle,holdout_indices=HOLD,holdout_ws=old.SAFE,configs=configs,sources=fingerprints(),
              differences=dict(grid_grad_sigma_zx=original,b1_grad_sigma_zx=None,grid_execution=[12,16],
                               note="Grid uses gradient smoothing. B1 matches a local initial JJ^T width only.")))
    print("B1 preflight passed",now())


if __name__=="__main__":
    prepare()
