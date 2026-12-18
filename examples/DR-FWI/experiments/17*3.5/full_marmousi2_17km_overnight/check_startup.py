"""一次性启动验收。用文件事件等待两个首步记录，核实独立会话和物理卡，不跟踪后续训练。"""
import ctypes
import json
import os
import select
import subprocess
import time
from full_common import RESULTS,HERE,ARMS,UUIDS,PARTS,now


def read(path):
    """读取已原子发布的本地 JSON。"""
    return json.loads(path.read_text())


def check():
    """阻塞等待启动结果或退出事件，输出两臂首步及实时 GPU UUID 证据。"""
    state = read(RESULTS/"run_state.json")
    parent = state["pid"]
    assert state["session"]==parent==os.getsid(parent) and state["status"]=="running"
    lib = ctypes.CDLL(None,use_errno=True)
    notify = lib.inotify_init1(0)
    assert notify>=0
    paths = {}
    fds = [notify]
    for name,uuid in zip(ARMS,UUIDS,strict=True):
        job = state["jobs"][name]
        pid = job["pid"]
        assert job["uuid"]==uuid and os.getsid(pid)==parent
        fd = lib.syscall(434,pid,0)
        assert fd>=0
        fds.append(fd)
        folder = HERE/"runs"/name/PARTS[0]
        paths[name] = folder/"startup.json"
        assert lib.inotify_add_watch(notify,os.fsencode(folder),128)>=0
    deadline = time.monotonic()+600
    # IN_MOVED_TO 由原子写入产生。任务提前退出时 pidfd 同步唤醒。
    while not all(p.exists() for p in paths.values()):
        ready = select.select(fds,[],[],max(0,deadline-time.monotonic()))[0]
        if ready!=[notify]:
            raise RuntimeError("子任务提前退出或启动验收超时")
        os.read(notify,4096)
    output = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_memory",
                                      "--format=csv,noheader"],text=True)
    print(now(),parent,"session",os.getsid(parent),output)
    for name,path in paths.items():
        data = read(path)
        pid = state["jobs"][name]["pid"]
        assert data["healthy"] and data["pid"]==pid and f'{pid}, {data["uuid"]},' in output
        assert (path.parent/"artifacts/checkpoint.pt").stat().st_size>0
        assert (path.parent/"report/metrics.jsonl").stat().st_size>0
        assert (HERE/"logs"/(name+".log")).stat().st_size>0
        print(name,data)


if __name__=="__main__":
    check()
