"""独立总控和两条顺序队列。只等待子进程退出，单组失败后继续其余组。"""
import fcntl
import json
import os
import subprocess
import sys
import traceback
from formal_common import HERE, UUIDS, now as timestamp
from prepare_formal_configs import NAMES, QUEUES


def inventory():
    """核对两张物理 A10 的编号、UUID 及 GPU 进程占用。"""
    rows = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.free,memory.total",
                                    "--format=csv,noheader,nounits"],text=True).splitlines()
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    for i,u in enumerate(UUIDS):
        idx,uuid,name,free,total = [k.strip() for k in rows[i].split(",")]
        if (idx,uuid,name)!=(str(i),u,"NVIDIA A10") or u in apps or int(free)<.92*int(total):
            raise RuntimeError(f"物理卡不匹配或已占用 {rows[i]} {apps}")
    return rows


RESULTS = HERE/"results"
PYTHON = [sys.executable,"-B","-u"]


def publish(path,data):
    """同目录原子写入进程与状态信息，便于只读查询。"""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def queue(index):
    """给定物理 GPU 编号，串行运行指定组并独立记录退出码和日志。"""
    uuid = UUIDS[index]
    status = dict(pid=os.getpid(),uuid=uuid,order=QUEUES[index],jobs={},started=timestamp())
    path = RESULTS/f"queue{index}.json"
    for name in QUEUES[index]:
        log = HERE/"logs"/(name+".log")
        row = dict(started=timestamp(),log=str(log),state="starting")
        status["jobs"][name] = row
        try:
            with log.open("a") as stream:
                print("\n",timestamp(),"dispatch",name,uuid,file=stream,flush=True)
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,MPLCONFIGDIR=str(HERE/f".mpl{index}"))
                child = subprocess.Popen(PYTHON+["run_formal_arm.py",name,uuid],cwd=HERE,env=env,
                                         stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                row.update(state="running",pid=child.pid)
                publish(path,status)
                code = child.wait()
            ok = code==0 and (HERE/"runs"/name/"formal_eval.json").is_file()
            row.update(exit_code=code,state="completed" if ok else "failed")
        except Exception as error:
            row.update(state="failed",error=repr(error))
            traceback.print_exc()
        row["ended"] = timestamp()
        publish(path,status)
        print(timestamp(),name,row,flush=True)
    status["ended"] = timestamp()
    publish(path,status)
    return int(any(r["state"]!="completed" for r in status["jobs"].values()))


def supervise():
    """在两卡均空闲时派发，双队列收尾后一次性核验并汇总。"""
    path = RESULTS/"run_state.json"
    status = dict(pid=os.getpid(),sid=os.getsid(0),started=timestamp(),state="starting",queues=[])
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("state")=="completed":
            raise RuntimeError("全部已完成，拒绝重复调度")
        for p in [path,*RESULTS.glob("queue*.json")]:
            if p.is_file():
                os.link(p,RESULTS/f"{p.stem}.{os.getpid()}.json")
    try:
        ctrl = json.loads((HERE/"controls.json").read_text())
        if ctrl["queues"]!=QUEUES or ctrl["uuids"]!=UUIDS or not ctrl["passed"]:
            raise RuntimeError("预检与队列不匹配")
        from hashlib import sha256
        if sha256((RESULTS/"probe_report.json").read_bytes()).hexdigest()!=ctrl["probe_sha256"]:
            raise RuntimeError("探测清单已变化")
        status["inventory"] = inventory()
        children = []
        for i,u in enumerate(UUIDS):
            child = subprocess.Popen(PYTHON+["dispatch.py",str(i)],cwd=HERE,stdin=subprocess.DEVNULL)
            children.append(child)
            status["queues"].append(dict(pid=child.pid,uuid=u,order=QUEUES[i],status_file=f"results/queue{i}.json"))
        status["state"] = "running"
        publish(path,status)
        print(status,flush=True)
        for q,child in zip(status["queues"],children):
            q["exit_code"] = child.wait()
        jobs = {}
        for i,q in enumerate(status["queues"]):
            p = RESULTS/f"queue{i}.json"
            data = json.loads(p.read_text()) if p.exists() else {}
            if data.get("pid")==q["pid"]:
                jobs.update(data["jobs"])
        status["jobs"] = jobs
        status["failed"] = [n for n in NAMES if jobs.get(n,{}).get("state")!="completed"]
        if status["failed"] or any(q["exit_code"] for q in status["queues"]):
            status.update(state="incomplete",summary="skipped_incomplete")
        else:
            status.update(state="summarizing")
            publish(path,status)
            with (HERE/"logs/summary.log").open("a") as log:
                subprocess.run(PYTHON+["summarize_formal.py"],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
            status.update(state="completed",summary="results/formal_summary.csv",tables="results/formal_summary.json",
                          figures="results/figures")
    except BaseException as error:
        status.update(state="failed",error=repr(error))
        raise
    finally:
        status["ended"] = timestamp()
        publish(path,status)
        print(timestamp(),status["state"],flush=True)
    return int(status["state"]!="completed")


if __name__=="__main__":
    if len(sys.argv)==2:
        sys.exit(queue(int(sys.argv[1])))
    with (HERE/".dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(supervise())
