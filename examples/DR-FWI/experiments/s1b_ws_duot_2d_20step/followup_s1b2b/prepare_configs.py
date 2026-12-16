"""S1b-2b 复用父实验校验和单组程序，独立限定两项 WS-L2 对照。"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version

HERE = Path(__file__).resolve().parent
OLD = HERE.parent
spec = importlib.util.spec_from_file_location("original_controls", OLD/"prepare_configs.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
FROZEN, SEED, STEPS, SHOTS = base.FROZEN, base.SEED, base.STEPS, base.SHOTS
UUIDS, DCT, BANDS = base.UUIDS, base.DCT, base.BANDS
bind, frozen_hashes, timestamp, load_config = base.bind, base.frozen_hashes, base.timestamp, base.load_config
NAMES = ["a3_ws_l2_lowfreq", "a4_ws_l2_perband"]
QUEUES = [[name] for name in NAMES]
PAIRS = dict(zip(NAMES, base.NAMES[3:5]))


def config_for(name):
    """读取对应原组的完整配置，仅更换失配类型，保留 s、m、Hz 单位。"""
    cfg = load_config(OLD/"configs"/(PAIRS[name]+".yaml"), training=True)
    if cfg != base.config_for(PAIRS[name]):
        raise ValueError("对照源配置漂移")
    cfg["training"]["loss_type"] = "ws_l2"
    return cfg


def sources():
    """返回训练和汇总所依赖的原始与新增源码 SHA-256。"""
    from workflow.data_io import sha256
    return {**base.sources(), **{str(p.relative_to(base.ROOT)):sha256(p)
            for p in (HERE/"prepare_configs.py", HERE/"launch.sh", HERE/"summarize.py")}}


def prepare():
    """核对冻结归档与分频尺度，检验 FP64 波形方向导数，保存两组配置。"""
    import numpy as np
    from workflow.data_io import read_json, save_json, sha256, require
    from workflow.model_loss import StageLoss, resolve_ws_params
    parent = read_json(OLD/"controls.json")
    require(parent["source_sha256"] == base.sources() and parent["frozen_sha256"] == frozen_hashes()
            and all(version(k)==v for k,v in parent["packages"].items()), "源实验文件或环境变化")
    cards = base.inventory()
    torch = bind(UUIDS[0])
    torch.manual_seed(SEED)
    configs, params = {}, {}
    for name, original in PAIRS.items():
        cfg = config_for(name)
        path = HERE/"configs"/(name+".yaml")
        if not path.exists():
            path.write_text(json.dumps(cfg, indent=2)+"\n")
        require(load_config(path, training=True)==cfg, "对照配置不匹配")
        configs[name] = sha256(path)
        opts = cfg["training"]["ws_config"]
        resolved = resolve_ws_params(.001,5501,cfg["band_hz"],opts)
        require(json.loads(json.dumps(resolved))==parent["resolved_ws"][original], "原组 WS 尺度不匹配")
        params[name] = resolved
    # 用真实时轴、三个频带和两道验证原生分频 WS-L2，并检查质量平方差的等带权平均。
    loss = StageLoss("ws_l2", dt_s=.001, nt=5501, band=cfg["band_hz"], taper=np.ones(5501),
                     mask=np.ones((1,2),bool),device="cpu",ws_config=opts)
    syn, obs, direction = torch.randn(3,1,5501,2,dtype=torch.float64)
    syn.requires_grad_()
    value = loss.forward(syn,obs,[0])
    g, = torch.autograd.grad(value,syn)
    with torch.no_grad():
        expected = torch.stack([b.trace_l2_losses(syn,obs,[0]) for b in loss.ws.bands]).mean(0).sum()
        torch.testing.assert_close(value,expected)
        h = 1e-5
        fd = (loss.forward(syn+h*direction,obs,[0])-loss.forward(syn-h*direction,obs,[0]))/(2*h)
        ad = (g*direction).sum()
        torch.testing.assert_close(fd,ad,rtol=1e-6,atol=1e-12)
    audit = dict(parent, created=timestamp(), parent_sha256=sha256(OLD/"controls.json"),
                 configs=configs,resolved_ws=params,queues=QUEUES,source_sha256=sources(),
                 inventory=cards,git_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 python=sys.executable,fp64=dict(fd=float(fd),ad=float(ad),relative_error=float(abs(fd/ad-1))),
                 ws_l2="native mean of squared bin mass losses, no division by bin_dt")
    audit.pop("a6_build_stage")
    save_json(HERE/"controls.json",audit)
    print("PASS",audit["fp64"],flush=True)


def dispatch():
    """按物理 UUID 独立派发两组，等待子进程退出后自动汇总，拒绝重复提交。"""
    import fcntl
    with (HERE/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from workflow.data_io import save_json,read_json
        status = HERE/"results/run_state.json"
        if status.exists():
            raise FileExistsError(status)
        ctrl = read_json(HERE/"controls.json")
        if sources()!=ctrl["source_sha256"] or ctrl["queues"]!=QUEUES:
            raise RuntimeError("预检后代码或队列变化")
        state = dict(started=timestamp(),pid=os.getpid(),sid=os.getsid(0),cards=base.inventory(),
                     state="running",jobs={})
        jobs = {}
        try:
            for i,name in enumerate(NAMES):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=UUIDS[i], MPLCONFIGDIR=str(HERE/f".mpl{i}"))
                with (HERE/"logs"/(name+".log")).open("x") as log:
                    child = subprocess.Popen([sys.executable,"-Bu",__file__,name],cwd=HERE,env=env,
                                             stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                jobs[name] = child
                state["jobs"][name] = dict(gpu=i,uuid=UUIDS[i],pid=child.pid)
                save_json(status,state)
            for name,child in jobs.items():
                state["jobs"][name]["exit_code"] = child.wait()
            if any(child.returncode for child in jobs.values()):
                raise RuntimeError("至少一组失败，跳过汇总")
            state["state"] = "summarizing"
            save_json(status,state)
            subprocess.run([sys.executable,"-Bu","summarize.py"],cwd=HERE,check=True)
            state["state"] = "completed"
        except BaseException as error:
            state.update(state="failed",error=repr(error))
            raise
        finally:
            state["ended"] = timestamp()
            save_json(status,state)


if __name__=="__main__":
    action, = sys.argv[1:]
    if action=="prepare":
        prepare()
    elif action=="dispatch":
        dispatch()
    elif action in NAMES:
        # runpy 在独立工作进程里使用本目录配置，父实验 run_arm.py 仅作只读入口。
        import runpy
        sys.modules["prepare_configs"] = sys.modules[__name__]
        sys.argv = [str(OLD/"run_arm.py"), action, UUIDS[NAMES.index(action)]]
        runpy.run_path(sys.argv[0],run_name="__main__")
    else:
        raise ValueError(action)
