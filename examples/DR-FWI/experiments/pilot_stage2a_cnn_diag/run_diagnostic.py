"""在指定 A10 上执行隔离的 CNN 参数化对照，复用 workflow 护栏与诊断。"""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

OUT = Path(__file__).resolve().parent
HERE = OUT.parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from workflow.config import load_config
from workflow.data_io import read_json, save_json, sha256

names = ("grid_ws_20", "cnn_ws_centered_20", "cnn_ws_nocenter_20")
lanes = ((names[0],), (names[1], names[2]))
steps = (0, 1, 5, 10, 15, 20)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def worker(name):
    import torch
    from workflow.engine import run
    from workflow.model_loss import make_network

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA A10":
        raise RuntimeError("诊断进程须绑定一张 A10")
    cfg = load_config(OUT / "configs" / (name + ".yaml"), training=True)
    if name != names[0]:
        torch.manual_seed(1234)
        net = make_network("deep_cnn", "cpu", center_sediment=cfg["training"]["center_sediment"])
        with torch.no_grad():
            structure = dict(wrapper=type(net).__name__, zero_start="f(theta) - f(theta_0)",
                             architecture=str(net), parameters=sum(p.numel() for p in net.parameters()),
                             frozen_reference_output_rms_m_s=float(net.network.initial_output.square().mean().sqrt()),
                             zero_start_max_abs_m_s=float(net().abs().max()),
                             output_kernel_rms=float(net.network.backbone.CNN_out[0].weight.square().mean().sqrt()))
        print(json.dumps(structure, ensure_ascii=False, indent=2), flush=True)
        save_json(OUT / (name + "_structure.json"), structure)
        del net
    run(cfg, 1234, OUT / name, device="cuda:0", diagnostic_every=1)
    gate = read_json(OUT / name / "report/first_step_gate.json")
    print("首步标定", json.dumps(gate["attempts"][-1], ensure_ascii=False), flush=True)


def summarize():
    summary = {}
    for name in names:
        report = OUT / name / "report"
        diag = [json.loads(line) for line in (report / "diagnostic_history.jsonl").read_text().splitlines()]
        if [r["update"] for r in diag] != list(range(21)):
            raise RuntimeError(f"{name} 缺少诊断样点")
        diag[0]["objective_after_update"] = diag[1]["objective_before_update"]
        rows = []
        for entry in diag:
            regions = entry["model_error"]["regions"]
            rows.append(dict(step=entry["update"], train_loss=entry["objective_after_update"],
                             holdout_relative_l2=entry["holdout_relative_l2"],
                             update_rms_m_s=entry.get("rms_update_m_s"), direction_cosine=entry.get("direction_cosine"),
                             lr=entry.get("effective_lr"), retries=entry.get("retries"),
                             water_max_delta_m_s=entry.get("water_max_delta_m_s"), memory=entry.get("memory"),
                             mean_sediment_change_m_s=regions["sediment"]["bias_m_s"] -
                             diag[0]["model_error"]["regions"]["sediment"]["bias_m_s"],
                             rmse_m_s={region: regions[region]["rmse_m_s"]
                                       for region in ("sediment", "core", "deep", "deep_corners")}))
        summary[name] = dict(selected_rows=[rows[i] for i in steps], all_rows=rows,
                             first_step=read_json(report / "first_step_gate.json")["attempts"][-1])
    save_json(OUT / "diagnostic_summary.json", summary)


def supervise():
    from concurrent.futures import ThreadPoolExecutor

    gpu_lines = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                                         "--format=csv,noheader,nounits"], text=True).splitlines()
    inventory = [tuple(value.strip() for value in line.split(",")) for line in gpu_lines]
    if len(inventory) != 2 or any(name != "NVIDIA A10" or int(mem) or int(util)
                                  for _, _, name, mem, util in inventory):
        raise RuntimeError(f"两张 A10 须空闲 {inventory}")
    original = OUT.parent / "pilot_stage2a/configs"
    for name, template, centered, target in zip(names, ("grid_ws_duot", "deep_cnn_ws_duot", "deep_cnn_ws_duot"),
                                                (False, True, False), (2.0, 1.0, 1.0)):
        cfg = load_config(original / (template + ".yaml"), training=True)
        cfg["training"].update(center_sediment=centered, updates=20, first_step_rms_targets_m_s=[target])
        save_json(OUT / "configs" / (name + ".yaml"), cfg)
    sources = [*HERE.joinpath("workflow").glob("*.py"), REPO / "ADFWI/dip/model/CNN.py", Path(__file__)]
    save_json(OUT / "manifest.json", dict(created=now(), seed=1234, lanes=lanes, gpu=inventory,
              git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
              inputs={str(f.relative_to(REPO)): sha256(f) for f in [*sources, *OUT.joinpath("configs").glob("*.yaml")]}))
    started = now()
    reports = []
    save_json(OUT / "status.json", dict(state="running", pid=os.getpid(), started_at=started, lanes=lanes, gpu=inventory))

    def lane(gpu, jobs):
        for name in jobs:
            journal = OUT / "logs" / (name + ".json")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu[1])
            with (OUT / "logs" / (name + ".log")).open("xb") as log:
                proc = subprocess.Popen([sys.executable, "-B", "-u", __file__, name], env=env, cwd=REPO,
                                        stdout=log, stderr=subprocess.STDOUT)
                job = dict(name=name, pid=proc.pid, gpu=gpu[0], started_at=now(), state="running")
                save_json(journal, job)
                code = proc.wait()
                job.update(state="completed" if code == 0 else "failed", ended_at=now(), exit_code=code)
                save_json(journal, job)
                reports.append(job)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane, gpu, jobs) for gpu, jobs in zip(inventory, lanes)]
        for future in futures:
            future.result()
    state = "completed" if all(job["exit_code"] == 0 for job in reports) else "failed"
    if state == "completed":
        summarize()
    save_json(OUT / "status.json", dict(state=state, pid=os.getpid(), started_at=started, ended_at=now(), jobs=reports))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        supervise()
    else:
        worker(sys.argv[1])
