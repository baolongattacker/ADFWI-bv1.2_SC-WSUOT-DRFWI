"""独立双进程调度，任一臂失败均不发布完整比较。"""
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
from full_common import HERE, UUIDS, ARMS, PARTS, now, RESULTS
from prepare_full_configs import PROBE, fingerprints, sources
from workflow.data_io import read_json, save_json, require, sha256


def dispatch():
    """核对卡号、空闲和锁定配置，阻塞等待子任务退出后执行汇总，不轮询。"""
    path = RESULTS/"run_state.json"
    ctrl,probe = read_json(HERE/"controls.json"),read_json(PROBE)
    require(ctrl["passed"] and probe["passed"] and ctrl["probe_sha256"]==sha256(PROBE) and
            ctrl["bundles"]==fingerprints() and ctrl["sources"]==sources() and
            all(sha256(HERE/"configs"/k)==v for k,v in ctrl["configs"].items()),"冻结输入变化")
    require(not path.exists() and not any((HERE/"runs"/a).exists() for a in ARMS),"保留已有运行")
    cards = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name","--format=csv,noheader"],text=True)
    require(cards.splitlines()==[f"{i}, {u}, NVIDIA A10" for i,u in enumerate(UUIDS)],"物理卡顺序变化")
    busy = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True)
    require(not any(u in busy for u in UUIDS),"A10 已有计算任务，停止派发")
    deadline = time.time()+12*3600-60
    state = dict(status="starting",started=now(),pid=os.getpid(),session=os.getsid(0),
        estimate_s=probe["estimate_s"],steps=probe["steps"],jobs={},
        deadline=datetime.fromtimestamp(deadline).astimezone().isoformat(timespec="seconds"))
    save_json(path,state)
    workers = {}
    try:
        for name,uuid in zip(ARMS,UUIDS,strict=True):
            log = HERE/"logs"/(name+".log")
            with log.open("x") as stream:
                p = subprocess.Popen([sys.executable,"-B","-u","run_full_arm.py",name],cwd=HERE,
                       stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,FULL_DEADLINE=str(deadline)))
            workers[name] = p
            state["jobs"][name] = dict(pid=p.pid,uuid=uuid,log=str(log),startup=str(HERE/"runs"/name/PARTS[0]/"startup.json"))
            save_json(path,state)
        state.update(status="running")
        save_json(path,state)
        for name,p in workers.items():
            state["jobs"][name].update(returncode=p.wait(),collected=now())
            save_json(path,state)
        require(all(job["returncode"]==0 for job in state["jobs"].values()),"子任务失败，未汇总")
        state.update(status="summarizing")
        save_json(path,state)
        with (HERE/"logs/summary.log").open("x") as log:
            subprocess.run([sys.executable,"-B","-u","summarize_full.py"],check=True,
                           timeout=max(0.,deadline-time.time()),stdout=log,stderr=subprocess.STDOUT)
        state.update(status="completed",finished=now())
    except BaseException as exc:
        state.update(status="failed",error=repr(exc),finished=now())
        raise
    finally:
        save_json(path,state)


if __name__=="__main__":
    dispatch()
