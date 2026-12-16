"""S1b-2 单阶段受控配置、冻结输入与双 A10 预检。"""
from copy import deepcopy
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import json
import os
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DR = HERE.parents[1]
ROOT = DR.parents[1]
FROZEN = HERE.parent/"a100_multiscale_v4_dw/frozen"
sys.path[:0] = [str(ROOT), str(DR)]
from workflow.config import load_config, resolve_stages

SEED = 1234
STEPS = [0,5,10,15,20]
SHOTS = [25,26,27,28]
BANDS = ["band_8p5","band_15"]
DCT = [">800","400–800","200–400","100–200","50–100","<50"]
REGIONS = ["sediment","core","deep","deep_left","deep_right","deep_corners"]
UUIDS = ["GPU-a73531db-f258-696a-7e8f-042e6a0da27f","GPU-98dd48d0-b95d-0ccc-d1a7-f5ee5cbefecb"]
SAFE = dict(tolerance=1e-5, relative_tolerance=True, cache_observed=True, chunk_size=1024, symmetric_self=True)
LOW = dict(SAFE, frequencies=[3.,5.,7.5], rho_ref=.04)
PER = dict(LOW, per_band_matched=True, rho_ref=.035)
ARMS = {
    "a0_l2_peak": ("l2_peak", None, None),
    "a1_ws_l2": ("ws_l2", SAFE, None),
    "a2_ws_base": ("ws_duot", SAFE, None),
    "a3_ws_lowfreq": ("ws_duot", LOW, None),
    "a4_ws_perband": ("ws_duot", PER, None),
    "a5_hybrid_base": ("hybrid", SAFE, [.5,2.5]),
    "a6_hybrid_perband_delayed": ("hybrid", PER, [0.,2.5]),
}
NAMES = list(ARMS)
QUEUES = [NAMES[::2],NAMES[1::2]]
MANIFEST = "b8fd9f0e2684ece1de3ac09477c084d7a2dbf87571a4962924077d0f40f39c3d"
QC = "361075a099c641f974fa1ee16a3d8a5a025987e994b5ac84587afbbe7caa790f"


def timestamp():
    """返回带时区的运行时间。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def inventory():
    """按物理编号核对 A10 UUID、空闲显存 MiB、利用率及计算进程。"""
    fields = "index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu"
    rows = subprocess.check_output(["nvidia-smi","--query-gpu="+fields,"--format=csv,noheader,nounits"],text=True)
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    info = [dict(zip(fields.split(","),map(str.strip,r.split(",")),strict=True)) for r in rows.splitlines()]
    for i,u in enumerate(UUIDS):
        g = info[i]
        if (g["uuid"]!=u or g["name"]!="NVIDIA A10" or g["index"]!=str(i) or u in apps
                or int(g["memory.used"]) or int(g["utilization.gpu"]) or
                int(g["memory.free"])<.75*int(g["memory.total"])):
            raise RuntimeError(f"GPU 不空闲或设备不匹配 {g} {apps}")
    return info


def frozen_hashes():
    """校验 QC、清单及其全部六个归档文件 SHA-256，返回实测指纹。"""
    from workflow.data_io import read_json, sha256, require
    expected = {"manifest.json":MANIFEST,"qc_report.json":QC}
    require(sha256(FROZEN/"manifest.json")==MANIFEST, "冻结清单已变")
    expected.update(read_json(FROZEN/"manifest.json")["artifacts"])
    actual = {k:sha256(FROZEN/k) for k in expected}
    qc = read_json(FROZEN/"qc_report.json")
    require(actual==expected and qc["passed"] and qc["manifest_sha256"]==MANIFEST, "冻结输入 SHA-256 或 QC 异常")
    return actual


def config_for(name):
    """给定组名，生成物理单位为 m、s、Hz 的单阶段配置。"""
    kind,ws,schedule = ARMS[name]
    tr = dict(parameterization="grid",center_sediment=False,updates=20,batch_size=12,
              checkpoint_segments=16,lr=2.,adam_eps=1e-8,betas=[.9,.95],scheduler_type="cosine",
              eta_min_fraction=.5,decay_every=1,decay=1.,first_step_rms_targets_m_s=[2.,1.,.5,.25],
              subsequent_guard=True,guard_config=dict(max_rms=35.,max_p99=100.,max_clip=.05,max_retries=5,backoff=.5),
              grad_sigma_zx=[1.6,2.4],memory_soft_limit_fraction=.70,memory_hard_limit_fraction=.75,
              allow_segment_fallback=False,loss_type=kind)
    if ws:
        tr["ws_config"] = deepcopy(ws)
    if schedule:
        tr["hybrid_calibration"] = dict(mode="grad_norm_ratio",target_ratio=.25,schedule=schedule)
    return dict(dataset="custom_acoustic",backend="deepwave",observations=str(FROZEN.relative_to(ROOT)),
                band_hz=[2.5,8.5],pml=dict(type="deepwave_cpml",cells=20,max_vel_m_s=4800.,pml_freq_hz=10.,
                                           accuracy=4,strict_step_ratio_one=True,free_surface=False),
                preprocessing=dict(subtract_direct=True,record_taper_s=.25),training=tr,
                diagnostics=dict(every=5,save_waveforms=True,gradient_step=1))


def sources():
    """返回本次调度、工作流、目标与传播相关的源码指纹。"""
    from workflow.data_io import sha256
    paths = [HERE/n for n in ("prepare_configs.py","run_arm.py","summarize_s1b2.py","dispatch.py","launch_dual_gpu.sh")]
    paths += list((DR/"workflow").glob("*.py"))+[DR/"marmousi_working_window_common.py"]
    paths += [ROOT/"ADFWI"/n for n in ("fwi/misfit/ws_duot.py","model/acoustic_model.py",
                                       "propagator/acoustic_propagator.py","propagator/acoustic_deepwave.py")]
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}


def bind(uuid):
    """在 CUDA 初始化前限定物理卡，关闭两类 TF32 并核验设备。"""
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if (version("deepwave")!="0.1.0" or torch.cuda.device_count()!=1 or
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")!=uuid[4:] or
            torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise RuntimeError("Deepwave 版本、单卡绑定或 TF32 状态错误")
    return torch


def main():
    """生成并复读七份 YAML，检查不变量，在 a6 的 GPU 上只构造阶段。"""
    if (HERE/"controls.json").exists():
        raise FileExistsError("已有 controls.json，保留已冻结配置")
    cards = inventory()
    torch = bind(UUIDS[0])
    import numpy as np
    from workflow.data_io import save_json, sha256, require, load_data
    from workflow.model_loss import build_stage, hybrid_multiplier, PhysicalGrid, resolve_ws_params
    hashes = frozen_hashes()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    (HERE/"configs").mkdir(exist_ok=True)
    base,configs,params = None,{},{}
    for name in NAMES:
        path = HERE/"configs"/(name+".yaml")
        expected = config_for(name)
        if not path.exists():
            with path.open("x") as f:
                json.dump(expected,f,indent=2)
                f.write("\n")
        cfg = load_config(path,training=True)
        require(cfg==expected, name+" 配置偏离任务书")
        common = deepcopy(cfg)
        for k in ("loss_type","ws_config","hybrid_calibration"):
            common["training"].pop(k,None)
        if base is None:
            base = common
        require(common==base,"组间控制变量不一致")
        configs[name] = sha256(path)
        if "ws_config" in cfg["training"]:
            params[name] = resolve_ws_params(.001,5501,cfg["band_hz"],cfg["training"]["ws_config"])
    require(params[NAMES[4]]==params[NAMES[6]] and params[NAMES[6]]["bands"][0]["rho"]<=.56,"分频尺度异常")
    require(params[NAMES[1]]==params[NAMES[2]]==params[NAMES[5]],"默认 WS 参数不一致")
    for high in (15.,8.5):
        b = load_data(dict(cfg,band_hz=[2.5,high]))
        require(b["ids"].tolist()==list(range(1,25)) and b["holdout_ids"].tolist()==SHOTS and
                b["water_rows"]==37 and b["bounds"]==(1400.,4800.) and b["obs_preprocessed"] and
                b["case"]["dx_m"]==b["case"]["dz_m"]==12.5 and b["dt_s"]==.001 and
                b["obs"].shape==(24,5501,151) and b["holdout_obs"].shape==(4,5501,151), "冻结几何或输入不符")
    with np.load(FROZEN/"models_and_geometry.npz") as m:
        np.testing.assert_array_equal(b["data"]["start"],m["init_linear_fine"])
    stage, = resolve_stages(cfg)
    prop,net,loss = build_stage(cfg,b,b["data"]["start"],"cuda:0",stage=stage)
    require(isinstance(net,PhysicalGrid) and loss.loss_type=="hybrid" and len(loss.ws.bands)==3
            and hybrid_multiplier(stage,1)==0 and hybrid_multiplier(stage,20)==2.5, "a6 构造异常")
    np.testing.assert_array_equal(net.vp.detach().cpu().numpy(),b["data"]["start"])
    audit = dict(created=timestamp(),host=platform.node(),seed=SEED,configs=configs,common=base,
                 frozen_sha256=hashes,initial="init_linear_fine",train=b["ids"].tolist(),holdout=SHOTS,
                 water_rows=37,bounds_m_s=b["bounds"],resolved_ws=params,uuids=UUIDS,queues=QUEUES,
                 inventory=cards,tf32=dict(matmul=False,cudnn=False),a6_build_stage="passed",
                 git_sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                 source_sha256=sources(),python=sys.executable,python_version=platform.python_version(),
                 packages={p:version(p) for p in ("torch","numpy","scipy","matplotlib","deepwave")},
                 cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    save_json(HERE/"controls.json",audit)
    print("PASS",len(configs),"YAML, identical controls,",len(hashes),"hashes, a6 build_stage, TF32 off",cards)


if __name__=="__main__":
    main()
