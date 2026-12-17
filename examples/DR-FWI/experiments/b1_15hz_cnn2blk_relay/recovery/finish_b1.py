"""单次恢复已退出的 CNN 并等待原调度器释放锁，随后发布合并状态和汇总。"""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
REC = Path(__file__).resolve().parent
sys.path.insert(0,str(REC.parent))
from prepare_b1_configs import HERE, RESULTS, UUIDS, NAMES, now
from dispatch import publish
import json


def main():
    """只派发一次 GPU 0 续跑。原调度器持锁期间只写单独状态，不干预 GPU 1。"""
    path = RESULTS/"run_state.json"
    live = RESULTS/"recovery_state.json"
    state = json.loads(path.read_text())
    cnn,smooth = NAMES
    if live.exists() or state["jobs"][cnn]["state"]!="failed" or os.getsid(0)!=os.getpid():
        raise RuntimeError("恢复状态不符")
    gpu = UUIDS[0]
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True)
    if gpu in apps:
        raise RuntimeError("GPU 0 已占用")
    state.update(original_pid=state["pid"],pid=os.getpid(),sid=os.getsid(0),recovery_started=now(),
                 initial_failure=state["jobs"][cnn].copy())
    py = [sys.executable,"-B","-u"]
    log = HERE/"logs/b1_cnn2blk_b_15hz_resume.log"
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTORCH_ALLOC_CONF="max_split_size_mb:4096",
               MPLCONFIGDIR=str(HERE/".mpl0"))
    with log.open("x") as stream:
        child = subprocess.Popen(py+[str(REC/"resume_cnn.py"),cnn,gpu],cwd=HERE,env=env,
                                 stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    arm = dict(pid=child.pid,state="running",gpu=0,uuid=gpu,log=str(log),resume_step=1,started=now(),
               allocator=env["PYTORCH_ALLOC_CONF"])
    state["jobs"][cnn] = arm
    publish(live,state)
    print(now(),state,flush=True)
    code = child.wait()
    ok = code==0 and (HERE/"runs"/cnn/"b1_eval.json").exists()
    arm.update(state="completed" if ok else "failed",exit_code=code,ended=now())
    state.update(state="waiting_for_original_dispatch" if ok else "failed")
    publish(live,state)
    if not ok:
        return 1
    # 阻塞等待旧主控退出，备份旧状态，避免任何并发覆盖。
    with (HERE/".dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        original = json.loads(path.read_text())
        publish(REC/"original_run_state.json",original)
        state["jobs"][smooth] = original["jobs"][smooth]
        try:
            if state["jobs"][smooth]["state"]!="completed":
                state.update(state="incomplete",summary="skipped_incomplete")
                return 1
            state.update(state="summarizing")
            publish(live,state)
            publish(path,state)
            with (HERE/"logs/summary.log").open("a") as stream:
                subprocess.run(py+["summarize_b1.py"],cwd=HERE,stdout=stream,stderr=subprocess.STDOUT,check=True)
            state.update(state="completed",summary="results/b1_summary.csv",tables="results/b1_summary.json",
                         figures="results/figures")
            return 0
        except BaseException as error:
            state.update(state="failed",error=repr(error))
            raise
        finally:
            state.update(ended=now())
            publish(live,state)
            publish(path,state)


if __name__=="__main__":
    sys.exit(main())
