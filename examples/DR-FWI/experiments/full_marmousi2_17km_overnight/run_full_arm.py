"""独立执行一个对照臂，严格按归档和探测锁执行，阶段间使用物理速度交接。"""
from contextlib import redirect_stdout
import json
import os
import re
import signal
import sys
import time
import numpy as np
from full_common import HERE, ARMS, PARTS, UUIDS, SEED, bind, now, environment
from prepare_full_configs import PROBE, config, sources, fingerprints
from workflow.config import load_config
from workflow.data_io import read_json, save_json, require, read_checkpoint, sha256
from full_metrics import inputs, refine, measure, holdout


class AcceptedLog:
    """只在引擎已写检查点和指标后，采集本步细网指标，不干预训练。"""
    def __init__(self,out,part,trajectory):
        self.out,self.part,self.trajectory = out,part,trajectory
        self.stream = sys.stdout

    def write(self,text):
        """从引擎输出识别已接受更新，读取本步检查点并核对水层与峰值。"""
        n = self.stream.write(text)
        match = re.match(r"^(\d+)/(\d+) \[",text)
        if not match:
            return n
        step = int(match[1])
        folder = self.out/PARTS[self.part]
        saved = read_checkpoint(folder/"artifacts/checkpoint.pt")
        row = saved["history"][-1]
        require(row["update"]==step==saved["update"] and row["water_max_delta_m_s"]==0 and
                not row["memory_fallback"],"步序、水层或分段异常")
        vp = saved["vp"].numpy()
        if not self.part:
            vp = refine(vp,truth,bounds)
        metrics = measure(vp,truth,start)
        prev = self.trajectory[-1]
        delta = vp[37:].astype(float)-self.previous[37:]
        cumulative = prev["path_rms"]+float(np.sqrt(np.mean(delta**2)))
        record = dict(update=len(self.trajectory),stage=row["stage"],path_rms=cumulative,**metrics)
        self.trajectory.append(record)
        self.previous = vp.copy()
        with (self.out/"trajectory.jsonl").open("a") as file:
            file.write(json.dumps(record,allow_nan=False)+"\n")
        peak = row["memory"]["peak_memory_fraction"]
        self.stream.write(f' seconds={row["update_seconds"]:.3f} peak={peak:.3%} retries={row["retries"]} {now()}')
        if step==1:
            gate = read_json(folder/f'report/first_step_gate_{row["stage"]}.json')
            ok = gate["passed"] and peak<.82 and row["update_seconds"]>0
            save_json(folder/"startup.json",dict(pid=os.getpid(),uuid=uuid,time=now(),healthy=ok,
                gate_passed=gate["passed"],rms_m_s=row["rms_update_m_s"],target=gate["attempts"][-1]["target_rms_m_s"],
                retries=row["retries"],backoff=row["retries"]>0,seconds=row["update_seconds"],peak=peak,
                checkpoint_update=saved["update"]))
            require(ok,"首步或显存门槛失败")
        return n

    def flush(self):
        """独立日志即时刷新。"""
        self.stream.flush()


def handoff(out):
    """将粗网终模交给细网，记录共有节点差值及各自真值下的沉积层 RMSE。"""
    path = out/PARTS[0]/"artifacts/final_model.npz"
    before = read_checkpoint(path)["vp"].numpy()
    after = refine(before,truth,bounds)
    dest = out/"handoff_25m_to_12p5m.npy"
    with dest.with_suffix(".tmp").open("xb") as file:
        np.save(file,after)
    dest.with_suffix(".tmp").replace(dest)
    np.testing.assert_array_equal(after,np.load(dest))
    save_json(out/"handoff.json",dict(input_sha256=sha256(path),output_sha256=sha256(dest),
        method="bilinear, clip, refreeze water",common_max_m_s=float(abs(after[::2,::2]-before).max()),
        water_max_m_s=float(abs(after[:37]-truth[:37]).max()),
        coarse_rmse_m_s=float(np.sqrt(np.mean((before[19:].astype(float)-truth[38::2,::2])**2))),
        fine_rmse_m_s=measure(after,truth,start)["regions"]["sediment"]["rmse"]))
    return after


def run(arm):
    """输入锁定臂名，产出两部分原始工作流结果和四阶段统一细网评测。"""
    from workflow import engine
    ctrl,report = read_json(HERE/"controls.json"),read_json(PROBE)
    require(ctrl["passed"] and report["passed"] and ctrl["probe_sha256"]==sha256(PROBE)
            and ctrl["sources"]==sources() and ctrl["bundles"]==fingerprints()
            and ctrl["runtime"]["packages"]==environment()["packages"],"配置、环境或输入漂移")
    out = HERE/"runs"/arm
    out.mkdir()
    models,entries = [],[]
    trajectory = [dict(update=0,stage="initial",path_rms=0.,**measure(start,truth,start))]
    (out/"trajectory.jsonl").write_text(json.dumps(trajectory[0])+"\n")
    previous = refine(start[::2,::2],truth,bounds)
    for part,suffix in enumerate(PARTS):
        path = HERE/"configs"/f"{arm}_{suffix}.yaml"
        cfg = load_config(path,training=True)
        require(ctrl["configs"][path.name]==sha256(path) and
                cfg==config(arm,part,report["selected"][part],report["steps"]),"配置漂移")
        folder = out/suffix
        save_json(folder/"manifest.json",dict(git_sha=ctrl["runtime"]["git"],workflow_source_sha256=ctrl["sources"],
            seed=SEED,tf32=False,uuid=uuid,controls_sha256=sha256(HERE/"controls.json")))
        print(now(),arm,suffix,flush=True)
        log = AcceptedLog(out,part,trajectory)
        log.previous = previous
        with redirect_stdout(log):
            engine.run(cfg,SEED,folder,device="cuda:0")
        for stage in cfg["stages"]:
            name = stage["name"]
            p = folder/"artifacts/stage_models"/(name+".npz")
            require(read_json(folder/f"report/first_step_gate_{name}.json")["passed"] and
                    read_json(folder/f"report/continuity_{name}.json")["max_absolute_m_s"]==0,"交接异常")
            raw = read_checkpoint(p)["vp"].numpy()
            vp = raw if part else refine(raw,truth,bounds)
            models.append(vp)
            index = sum(report["steps"][:len(models)])
            require(trajectory[index]["stage"]==name,"轨迹与阶段不一致")
            entries.append(dict(trajectory[index],model_sha256=sha256(p),holdout={}))
        np.testing.assert_array_equal(raw,read_checkpoint(folder/"artifacts/final_model.npz")["vp"].numpy())
        if not part:
            previous = handoff(out)
            np.testing.assert_array_equal(previous,models[-1])
    require(len(trajectory)==1+sum(report["steps"]),"更新数异常")
    params = holdout(cfg,models,entries)
    save_json(out/"full_eval.json",dict(arm=arm,uuid=uuid,finished=now(),steps=report["steps"],
        initial=trajectory[0],stages=entries,ws_params=params,ws_reduction="sum over valid traces, s^2",
        units="model errors in m/s, depth in km, wavelength in m",trajectory_sha256=sha256(out/"trajectory.jsonl")))


def expired(signum,frame):
    """仅对本次新进程设置墙钟上限，保留上个完整检查点。"""
    raise TimeoutError("12 h wall time budget exhausted")


if __name__=="__main__":
    arm = sys.argv[1]
    uuid = UUIDS[ARMS.index(arm)]
    signal.signal(signal.SIGALRM,expired)
    remaining = float(os.environ["FULL_DEADLINE"])-time.time()
    require(remaining>0,"工期已过")
    signal.setitimer(signal.ITIMER_REAL,remaining)
    bind(uuid)
    truth,start,bounds = inputs()
    run(arm)
