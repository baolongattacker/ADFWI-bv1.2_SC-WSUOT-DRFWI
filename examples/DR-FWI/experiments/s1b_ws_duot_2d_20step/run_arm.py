"""按 UUID 运行一组，复用工作流反演和两频带留出评测，全程只写本实验目录。"""
from contextlib import redirect_stdout
from importlib.metadata import version
import json
import os
import re
import shutil
import sys

from prepare_configs import (HERE, FROZEN, NAMES, QUEUES, UUIDS, STEPS, SHOTS, SEED, BANDS, DCT,
                             bind, config_for, frozen_hashes, sources, timestamp, load_config)


class StepLog:
    """转发工作流进度，在接受步日志到达时保留原子发布的检查点，避免轮询。"""
    def __init__(self,out):
        self.stream = sys.stdout
        self.out = out

    def write(self,text):
        """锁定第 5/10/15 步的只读核验副本，返回写入字符数。"""
        count = self.stream.write(text)
        m = re.match(r"^(\d+)/20 \[stage_1 ",text)
        if m:
            step = int(m.group(1))
            art = self.out/"artifacts"
            if step in STEPS[1:-1]:
                # 引擎通过 replace 发布后续 checkpoint，新步不会改写此 inode。
                os.link(art/"checkpoint.pt",art/f"step_{step:02d}.pt")
            line = (self.out/"report/metrics.jsonl").read_text().splitlines()[-1]
            row = json.loads(line)
            self.stream.write(f"  peak={row['memory']['peak_memory_fraction']:.2%} retries={row['retries']}")
        return count

    def flush(self):
        self.stream.flush()


def evaluate_arm(out,cfg,name,uuid):
    """用 [z,x] 模型重放四炮双频带，计算无量纲相对 L2 与分域 RMSE (m/s)。"""
    import numpy as np
    from workflow.data_io import (load_data,checked_vp,read_checkpoint,require,save_json,
                                  save_npz,sha256,read_json)
    from workflow.evaluate import paper_model_metrics, holdout_fields
    from marmousi_working_window_common import rel_l2_fp64

    art,report = out/"artifacts",out/"report"
    rows = [json.loads(s) for s in (report/"metrics.jsonl").read_text().splitlines()]
    require([r["update"] for r in rows]==list(range(1,21)) and read_json(report/"first_step_gate.json")["passed"],
            "缺少已接受更新")
    require(all(r["water_max_delta_m_s"]==0 and r["memory"]["effective_checkpoint_segments"]==16
                and r["memory"]["peak_memory_fraction"]<.75 for r in rows),"物理或显存检查失败")
    require(sha256(art/"gradient_snapshot.npz")==rows[0]["gradient_snapshot_sha256"],"首步梯度指纹异常")
    diagnostics = {r["update"]:r for r in map(json.loads,(report/"diagnostic_history.jsonl").read_text().splitlines())}
    b = load_data(cfg)
    x,z,_ = b["coords"]
    initial = b["data"]["start"]
    models = {0:initial}
    for step in STEPS[1:]:
        path = art/(f"step_{step:02d}.pt" if step<20 else "checkpoint.pt")
        state = read_checkpoint(path)
        require(state["update"]==step,"诊断检查点步数异常")
        models[step] = checked_vp(state,b).copy()
    final = art/"final_model.npz"
    np.testing.assert_array_equal(models[20],checked_vp(read_checkpoint(final),b))
    trajectory = []
    for step,vp in models.items():
        err = paper_model_metrics(vp,b["data"]["truth"],x,z,b["sediment"])
        # 正交 DCT 合并长波时先加能量，再开方。
        long_rmse = float(np.linalg.norm([err["wavelength_rmse_m_s"][k] for k in DCT[:3]]))
        trajectory.append(dict(update=step,model_error=err,long_gt200_rmse_m_s=long_rmse,holdout={}))
    for band,hi in zip(BANDS,[8.5,15.]):
        test = dict(cfg,band_hz=[2.5,hi])
        bundle = b if hi==8.5 else load_data(test)
        require(bundle["holdout_ids"].tolist()==SHOTS,"留出炮号变化")
        ref,predict = holdout_fields(test,bundle,"cuda:0")
        for entry in trajectory:
            k = entry["update"]
            vp = models[k]
            if k==20 and hi==8.5:
                # engine.run 已对终模执行同口径四炮评测并保存压力，直接复用。
                path = report/"holdout_prediction.npz"
                require(sha256(path)==read_json(report/"holdout_metrics.json")["prediction_sha256"],"终模压力指纹异常")
                with np.load(path) as f:
                    np.testing.assert_array_equal(f["shot_ids"],SHOTS)
                    np.testing.assert_array_equal(f["vp"],vp)
                    np.testing.assert_array_equal(f["band_hz"],test["band_hz"])
                    pred = f["prediction"]
            else:
                pred = predict(vp)
                if k==20:
                    save_npz(report/"holdout_prediction_15.npz",vp=vp,prediction=pred,shot_ids=SHOTS,
                             band_hz=test["band_hz"],time_s=bundle["coords"][2])
            total = rel_l2_fp64(pred,ref)
            per = {str(s):rel_l2_fp64(a,r) for s,a,r in zip(SHOTS,pred,ref,strict=True)}
            if hi==8.5 and k in diagnostics:
                np.testing.assert_allclose(total,diagnostics[k]["holdout_relative_l2"],rtol=1e-6,atol=1e-8)
            entry["holdout"][band] = dict(relative_l2=total,per_shot=per,shot_27=per["27"])
    stats = dict(first_rms_m_s=rows[0]["rms_update_m_s"],peak_fraction=max(r["memory"]["peak_memory_fraction"] for r in rows),
                 retries=sum(r["retries"] for r in rows),update_seconds=sum(r["update_seconds"] for r in rows),
                 lambda0=rows[0].get("hybrid_lambda_base"),weight_first=rows[0].get("hybrid_weight_effective"),
                 weight_final=rows[-1].get("hybrid_weight_effective"))
    if cfg["training"]["loss_type"]=="hybrid":
        schedule = cfg["training"]["hybrid_calibration"]["schedule"]
        np.testing.assert_allclose([r["hybrid_weight_effective"] for r in rows],
                                   np.linspace(*schedule,20)*stats["lambda0"],rtol=1e-10)
    save_json(out/"s1b_eval.json",dict(name=name,uuid=uuid,completed=timestamp(),steps=20,stats=stats,
              final_sha256=sha256(final),control_sha256=sha256(HERE/"controls.json"),shot_ids=SHOTS,
              final=trajectory[-1],trajectory=trajectory))


def run(name,uuid,out):
    """校验单卡、配置和代码，首次训练或从同配方完整检查点续跑。"""
    torch = bind(uuid)
    from workflow import engine
    from workflow.data_io import (require,save_json,read_json,read_checkpoint,sha256,checked_vp,save_npz,load_data)
    from workflow.evaluate import evaluate
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    ctrl = read_json(HERE/"controls.json")
    path = HERE/"configs"/(name+".yaml")
    cfg = load_config(path,training=True)
    require(name in QUEUES[UUIDS.index(uuid)] and cfg==config_for(name) and sha256(path)==ctrl["configs"][name],
            "组别、GPU 或配置不符")
    require(frozen_hashes()==ctrl["frozen_sha256"] and sources()==ctrl["source_sha256"]
            and all(version(k)==v for k,v in ctrl["packages"].items()),"冻结输入、源码或依赖漂移")
    manifest = dict(git_sha=ctrl["git_sha"],workflow_source_sha256=ctrl["source_sha256"],
                    control_sha256=sha256(HERE/"controls.json"),uuid=uuid,seed=SEED,tf32=False)
    if (out/"manifest.json").exists():
        require(read_json(out/"manifest.json")==manifest,"断点来源不同")
    else:
        save_json(out/"manifest.json",manifest)
    if (out/"config.yaml").exists():
        require(sha256(out/"config.yaml")==ctrl["configs"][name],"运行配置变化")
    else:
        shutil.copyfile(path,out/"config.yaml")
    if (out/"s1b_eval.json").exists():
        done = read_json(out/"s1b_eval.json")
        require(done["steps"]==20 and done["final_sha256"]==sha256(out/"artifacts/final_model.npz"),"已有结果损坏")
        print(name,"已完成，跳过")
        return
    print(timestamp(),name,os.getpid(),uuid,torch.cuda.get_device_name(0),"TF32 off",flush=True)
    ckpt = out/"artifacts/checkpoint.pt"
    resume = None
    step = 0
    if ckpt.exists():
        # 引擎恢复时会复制首步梯度。用独立副本作源以免复制到自身。
        backup = out/"recovery"/f"{os.getpid()}_{timestamp().replace(':','-')}"
        backup.mkdir(parents=True)
        for key in ("artifacts","report"):
            shutil.copytree(out/key,backup/key)
        resume = backup/"artifacts/checkpoint.pt"
        state = read_checkpoint(resume)
        step = state["update"]
        require(1<=step<=20,"检查点步数异常")
        if step in STEPS[1:-1] and not (ckpt.parent/f"step_{step:02d}.pt").exists():
            os.link(ckpt,ckpt.parent/f"step_{step:02d}.pt")
        print("resume",step,resume,flush=True)
    if step<20:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with redirect_stdout(StepLog(out)):
            engine.run(cfg,SEED,out,resume=resume,device="cuda:0")
    else:
        # 第 20 步后中断时只补缺失的归档与评测，不再做一次更新。
        b = load_data(cfg)
        require(state["recipe"]==engine._recipe(cfg,b,SEED,out),"终步检查点配方异常")
        vp = checked_vp(state,b)
        engine._write_metrics(out/"report/metrics.jsonl",state["history"])
        if not (ckpt.parent/"final_model.npz").exists():
            save_npz(ckpt.parent/"final_model.npz",vp=vp,rho=b["data"]["rho"],x=b["coords"][0],z=b["coords"][1])
        if not (out/"report/evaluation.json").exists():
            evaluate(cfg,b,out/"report",vp,"cuda:0",initial=b["data"]["start"])
    release_cuda_cache()
    print(timestamp(),"双频带逐炮评测",flush=True)
    evaluate_arm(out,cfg,name,uuid)


if __name__=="__main__":
    import fcntl
    arm,device = sys.argv[1:]
    if arm not in NAMES or device not in UUIDS:
        raise ValueError("未授权的组名或 GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    target = HERE/"runs"/arm
    target.mkdir(parents=True,exist_ok=True)
    with (target/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from workflow.data_io import save_json
        status = dict(arm=arm,pid=os.getpid(),uuid=device,started=timestamp(),state="running")
        save_json(target/"state.json",status)
        try:
            run(arm,device,target)
        except BaseException as error:
            save_json(target/"state.json",dict(status,state="failed",ended=timestamp(),error=repr(error)))
            raise
        save_json(target/"state.json",dict(status,state="completed",ended=timestamp()))
        print(timestamp(),arm,"completed")
