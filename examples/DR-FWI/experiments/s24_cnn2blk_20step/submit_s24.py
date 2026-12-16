"""仅派发 S2.4 两组独立 20 步任务。请在 deepwave01 环境中运行，不等待训练结束。"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

OUT=Path(__file__).resolve().parent
DR=OUT.parents[1]
ROOT=DR.parents[1]
jobs=[("smooth_grid_ws_20","GPU-a73531db-f258-696a-7e8f-042e6a0da27f"),
      ("cnn_2blk_fnn_only_ws_20","GPU-98dd48d0-b95d-0ccc-d1a7-f5ee5cbefecb")]


def submit():
    """检查烟测、配置、工作流指纹及两卡排他条件，单独创建会话并记录启动 PID。"""
    audit=json.loads((OUT/"alignment.json").read_text())
    qc=json.loads((OUT/"smoke_qc.json").read_text())
    for name,uuid in jobs:
        config=OUT/(name+".yaml")
        smoke=name.removesuffix("_20")+"_1"
        if hashlib.sha256(config.read_bytes()).hexdigest()!=audit[config.name]["sha256"]:
            raise ValueError(config)
        if smoke not in qc or (OUT/"runs"/name).exists():
            raise RuntimeError(name)
        manifest=json.loads((OUT/"smoke"/smoke/"manifest.json").read_text())
        for path,digest in manifest["workflow_source_sha256"].items():
            if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:
                raise ValueError(path)
    lines=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"],text=True).splitlines()
    inventory=[[v.strip() for v in row.split(",")] for row in lines]
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    if apps.strip() or inventory!=[[str(i),u,"NVIDIA A10","0","0"] for i,(_,u) in enumerate(jobs)]:
        raise RuntimeError((inventory,apps))
    with (OUT/"submission.jsonl").open("x") as journal:
        for index,(name,uuid) in enumerate(jobs):
            target=OUT/"runs"/name
            command=["nohup",sys.executable,"-B","-u",str(DR/"cli/launch_experiment.py"),
                     "--config",str(OUT/(name+".yaml")),"--out",str(target),
                     "--seed","1234","--","examples/DR-FWI/cli/run_stage.py"]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid, NVIDIA_TF32_OVERRIDE="0",
                     PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                     OPENBLAS_NUM_THREADS="1",MPLBACKEND="Agg")
            with (OUT/"logs"/(name+".log")).open("xb") as log:
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                         stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            record=dict(name=name,launcher_pid=process.pid,gpu=index,uuid=uuid,
                        started=datetime.now().astimezone().isoformat(),out=str(target),
                        command=command,tf32_override=env["NVIDIA_TF32_OVERRIDE"])
            print(json.dumps(record),file=journal,flush=True)
            print(name,process.pid,uuid,flush=True)


if __name__=="__main__":
    submit()
