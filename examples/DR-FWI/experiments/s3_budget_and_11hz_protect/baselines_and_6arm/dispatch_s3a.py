"""单一独立会话派发两臂，阻塞等待子进程退出，两组成功后汇总。"""
import fcntl
import json
import os
import subprocess
import sys
from s3a_common import HERE, RESULTS, UUIDS, NAMES, now
from dispatch import inventory,publish

PYTHON = [sys.executable,"-B","-u"]


def supervise():
    """按 UUID 分派一臂一卡，原子记录 PID、状态和退出码，不做自动重启。"""
    path = RESULTS/"run_state.json"
    if path.exists():
        raise FileExistsError(path)
    state = dict(pid=os.getpid(),sid=os.getsid(0),started=now(),state="starting",jobs={})
    try:
        ctrl = json.loads((HERE/"controls.json").read_text())
        if not ctrl["passed"] or ctrl["arms"]!=NAMES or ctrl["uuids"]!=UUIDS or state["pid"]!=state["sid"]:
            raise RuntimeError("独立会话、预检或分配不符")
        state.update(inventory=inventory(),selected=ctrl["selected"])
        children = {}
        for i,name in enumerate(NAMES):
            uuid = UUIDS[i]
            log = HERE/"logs"/(name+".log")
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,MPLCONFIGDIR=str(HERE/f".mpl{i}"))
            with log.open("a") as stream:
                worker = subprocess.Popen(PYTHON+["run_s3a_arm.py",name,uuid],cwd=HERE,env=env,
                                          stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            children[worker.pid] = worker,name
            state["jobs"][name] = dict(pid=worker.pid,gpu=i,uuid=uuid,log=str(log),started=now(),state="running")
        state.update(state="running")
        publish(path,state)
        print(now(),state,flush=True)
        while children:
            pid,status = os.wait()
            worker,name = children.pop(pid)
            worker.returncode = os.waitstatus_to_exitcode(status)
            ok = worker.returncode==0 and (HERE/"runs"/name/"s3_eval.json").is_file()
            state["jobs"][name].update(state="completed" if ok else "failed",ended=now(),exit_code=worker.returncode)
            publish(path,state)
        if any(r["state"]!="completed" for r in state["jobs"].values()):
            state.update(state="incomplete",summary="skipped_incomplete")
            return 1
        state.update(state="summarizing")
        publish(path,state)
        with (HERE/"logs/summary.log").open("a") as stream:
            subprocess.run(PYTHON+["summarize_s3_6arm.py"],cwd=HERE,stdout=stream,stderr=subprocess.STDOUT,check=True)
        state.update(state="completed",summary="results/s3_6arm_summary.csv",tables="results/s3_6arm_summary.json",
                     figures="results/figures")
        return 0
    except BaseException as error:
        state.update(state="failed",error=repr(error))
        raise
    finally:
        state["ended"] = now()
        publish(path,state)
        print(now(),state["state"],flush=True)


if __name__=="__main__":
    with (HERE/".dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(supervise())
