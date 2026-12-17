"""独立运行一组，检查已接受步并对四个阶段终模作统一留出评测。"""
from contextlib import redirect_stdout
from importlib.metadata import version
import fcntl
import json
import os
import re
import shutil
import sys
import numpy as np
from s3a_common import (HERE, UUIDS, SEED, HOLD, BANDS, now, bind, verify_bundle, NAMES,
                        config_for, resolve_stages, load_config, PROBE)
from prepare_s3_configs import DCT, SAFE
from prepare_s3a_configs import sources
from s3_metrics import measure


class StepLog:
    """转发工作流打印，每次检查点发布后记录耗时、峰值和重试次数。"""
    def __init__(self,out,training):
        self.training = training
        self.out = out
        self.stream = sys.stdout

    def write(self,text):
        """接受步触发遥测，第二步生成一次性启动验收记录。"""
        n = self.stream.write(text)
        match = re.match(r"^(\d+)/280 \[",text)
        if match:
            report = self.out/"report"
            rows = (report/"metrics.jsonl").read_text().splitlines()
            row = json.loads(rows[-1])
            step = int(match.group(1))
            require(row["update"]==step,"日志与已接受步不同步")
            peak = row["memory"]["peak_memory_fraction"]
            self.stream.write(f' seconds={row["update_seconds"]:.3f} peak={peak:.3%} retries={row["retries"]} {now()}')
            if step==2:
                gate = read_json(report/"first_step_gate_stage_1a_low.json")
                first = json.loads(rows[0])
                healthy = gate["passed"] and all(r["memory"]["peak_memory_fraction"]<self.training["memory_soft_limit_fraction"]
                            and r["memory"]["effective_checkpoint_segments"]==self.training["checkpoint_segments"]
                            and not r["memory_fallback"] and
                            r["water_max_delta_m_s"]==0 and r["update_seconds"]>0 for r in (first,row))
                save_json(self.out/"startup.json",dict(pid=os.getpid(),time=now(),healthy=healthy,
                          first_rms_m_s=first["rms_update_m_s"],gate_passed=gate["passed"],
                          target_rms_m_s=gate["attempts"][-1]["target_rms_m_s"],
                          retries=first["retries"],backoff=first["retries"]>0,
                          seconds=[r["update_seconds"] for r in (first,row)],
                          peak=[r["memory"]["peak_memory_fraction"] for r in (first,row)]))
        return n

    def flush(self):
        """立即刷新独立日志。"""
        self.stream.flush()


def assess(out,cfg,uuid):
    """读取四个阶段 Vp [z,x]，计算区域、波长误差 m/s 及三频带逐炮检验。"""
    from workflow.evaluate import paper_model_metrics, holdout_fields
    from workflow.model_loss import _build_ws_misfit,resolve_ws_params
    from marmousi_working_window_common import rel_l2_fp64
    art,report = out/"artifacts",out/"report"
    rows = [json.loads(s) for s in (report/"metrics.jsonl").read_text().splitlines()]
    require([r["update"] for r in rows]==list(range(1,281)) and
            all(r["water_max_delta_m_s"]==0 and not r["memory_fallback"] and
                r["memory"]["effective_checkpoint_segments"]==cfg["training"]["checkpoint_segments"]
                for r in rows),"接受步、水层或分段异常")
    require(sha256(art/"gradient_snapshot.npz")==rows[0]["gradient_snapshot_sha256"],"首步梯度指纹异常")
    stages = resolve_stages(cfg)
    b = load_data(cfg,stage=stages[0])
    x,z,_ = b["coords"]
    models,entries = [],[]
    step = 0
    for s in stages:
        name = s["name"]
        local = rows[step:step+s["updates"]]
        step += len(local)
        require(all(r["stage"]==name and r["stage_step"]==i for i,r in enumerate(local,1)) and
                read_json(report/f"first_step_gate_{name}.json")["passed"] and
                read_json(report/f"continuity_{name}.json")["max_absolute_m_s"]==0,"阶段交接或标定异常")
        path = art/"stage_models"/f"{name}.npz"
        vp = checked_vp(read_checkpoint(path),b)
        models.append(vp)
        err = paper_model_metrics(vp,b["data"]["truth"],x,z,b["sediment"])
        w = err["wavelength_rmse_m_s"]
        # 正交基按能量合并，保留原始六个互斥频段。
        combined = {k:float(np.linalg.norm([w[q] for q in DCT[:n]])) for k,n in ((">200",3),(">400",2))}
        entries.append(dict(stage=name,update=step,model_sha256=sha256(path),model_error=err,
                            **measure(vp,b["data"]["start"],b["data"]["truth"],x,z,local[-1]),
                            combined_rmse_m_s=combined,holdout={},first_rms_m_s=local[0]["rms_update_m_s"]))
    final = art/"final_model.npz"
    np.testing.assert_array_equal(models[-1],checked_vp(read_checkpoint(final),b))
    del b
    ws_params = {}
    for key,hz in BANDS.items():
        print(now(),"holdout",key,flush=True)
        stage = dict(file=key,band_hz=hz)
        b = load_data(cfg,stage=stage)
        require((b["holdout_ids"]-1).tolist()==HOLD,"留出炮变化")
        ref,predict = holdout_fields(cfg,b,"cuda:0",stage=stage)
        ref_t = torch.as_tensor(ref,device="cuda:0")
        # 同一频带所有组共用默认 WS 标定，输入已经扣直达、加窗，禁止重复处理。
        ws_params[key] = resolve_ws_params(.001,5501,hz,SAFE)
        ws = _build_ws_misfit(.001,5501,hz,torch.ones((8,151),dtype=torch.bool,device="cuda:0"),SAFE)
        for j,(entry,vp) in enumerate(zip(entries,models,strict=True)):
            if j==3 and key=="band_15":
                path = report/"holdout_prediction.npz"
                require(sha256(path)==read_json(report/"holdout_metrics.json")["prediction_sha256"],"留出压力指纹异常")
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["vp"],vp)
                    np.testing.assert_array_equal(saved["shot_ids"],b["holdout_ids"])
                    np.testing.assert_array_equal(saved["band_hz"],hz)
                    pred = saved["prediction"]
            else:
                pred = predict(vp)
                if j==3:
                    save_npz(report/f"holdout_prediction_{key}.npz",prediction=pred,vp=vp,
                             shot_ids=b["holdout_ids"],band_hz=hz,time_s=b["coords"][2])
            with torch.no_grad():
                scores = ws.trace_losses(torch.as_tensor(pred,device="cuda:0"),ref_t,
                                         shot_index=np.arange(8)).double().sum(dim=1).cpu().numpy()
            require(scores.shape==(8,) and np.isfinite(scores).all(),"WS 留出失配异常")
            shots = [dict(index_0based=s,shot_id=s+1,x_m=float(b["holdout"]["source_x"][i]*12.5),
                          relative_l2=rel_l2_fp64(pred[i],ref[i]),ws_duot=float(scores[i])) for i,s in enumerate(HOLD)]
            entry["holdout"][key] = dict(relative_l2=rel_l2_fp64(pred,ref),ws_duot=float(scores.sum()),per_shot=shots)
        del ws,ref_t,predict,b
    save_json(out/"s3_eval.json",dict(arm=out.name,uuid=uuid,completed=now(),updates=280,
              controls_sha256=sha256(HERE/"controls.json"),final_sha256=sha256(final),stages=entries,
              metrics_sha256=sha256(report/"metrics.jsonl"),
              diagnostics_sha256=sha256(report/"diagnostic_history.jsonl"),
              ws_params=ws_params,ws_reduction="sum of 8 x 151 trace losses, channel mean, s^2",
              peak_fraction=max(r["memory"]["peak_memory_fraction"] for r in rows),
              seconds=sum(r["update_seconds"] for r in rows),retries=sum(r["retries"] for r in rows)))


def run(out,name,uuid):
    """锁定配置和源码，存在完整断点时恢复，终步断点仅补评估。"""
    from workflow import engine
    from workflow.evaluate import evaluate
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    ctrl = read_json(HERE/"controls.json")
    path = HERE/"configs"/(name+".yaml")
    cfg = load_config(path,training=True)
    require(ctrl["passed"] and sha256(path)==ctrl["configs"][name] and cfg==config_for(name,ctrl["selected"])
            and ctrl["probe_sha256"]==sha256(PROBE)
            and ctrl["sources"]==sources() and ctrl["bundle"]==verify_bundle() and ctrl["seed"]==SEED
            and all(version(k)==v for k,v in ctrl["environment"]["packages"].items()),"输入、配置、依赖或源码漂移")
    manifest = dict(git_sha=ctrl["environment"]["git"],workflow_source_sha256=ctrl["sources"],
                    controls_sha256=sha256(HERE/"controls.json"),uuid=uuid,seed=SEED,tf32=False)
    if (out/"manifest.json").exists():
        require(read_json(out/"manifest.json")==manifest,"断点来源不同")
    else:
        save_json(out/"manifest.json",manifest)
    if not (out/"config.yaml").exists():
        shutil.copyfile(path,out/"config.yaml")
    require(sha256(out/"config.yaml")==sha256(path),"运行配置漂移")
    art = out/"artifacts"
    if (out/"s3_eval.json").exists():
        done = read_json(out/"s3_eval.json")
        require(done["updates"]==280 and done["final_sha256"]==sha256(art/"final_model.npz"),"终模变化")
        return
    resume,step = None,0
    if (art/"checkpoint.pt").exists():
        backup = out/"recovery"/f"{os.getpid()}_{now().replace(':','-')}"
        for key in ("artifacts","report"):
            shutil.copytree(out/key,backup/key)
        resume = backup/"artifacts/checkpoint.pt"
        state = read_checkpoint(resume)
        step = state["update"]
        stages = resolve_stages(cfg)
        b = load_data(cfg,stage=stages[0])
        require(1<=step<=280 and state["recipe"]==engine._recipe(cfg,b,SEED,out),"断点异常")
        vp = checked_vp(state,b)
        s = stages[state["stage_index"]]
        if state["stage_completed"]==s["updates"]:
            # 检查点先于阶段文件原子发布，处理二者之间中断。
            stage_path = art/"stage_models"/(s["name"]+".npz")
            if not stage_path.exists():
                save_npz(stage_path,vp=vp,rho=b["data"]["rho"],x=b["coords"][0],z=b["coords"][1])
        print(now(),"resume",step,resume,flush=True)
    if step<280:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with redirect_stdout(StepLog(out,cfg["training"])):
            engine.run(cfg,SEED,out,resume=resume,device="cuda:0",diagnostic_every=10)
    else:
        engine._write_metrics(out/"report/metrics.jsonl",state["history"])
        if not (art/"final_model.npz").exists():
            shutil.copyfile(stage_path,art/"final_model.npz")
        if not (out/"report/evaluation.json").exists():
            evaluate(cfg,load_data(cfg,stage=s),out/"report",vp,"cuda:0",initial=b["data"]["start"],stage=s)
    release_cuda_cache()
    assess(out,cfg,uuid)


if __name__=="__main__":
    name,uuid = sys.argv[1:]
    if uuid not in UUIDS or name!=NAMES[UUIDS.index(uuid)]:
        raise ValueError("组名或 GPU 分配错误")
    torch = bind(uuid)
    from workflow.data_io import (load_data,require,read_json,save_json,sha256,
                                  read_checkpoint,checked_vp,save_npz)
    target = HERE/"runs"/name
    target.mkdir(exist_ok=True)
    with (target/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status = dict(arm=name,uuid=uuid,pid=os.getpid(),started=now(),state="running")
        print(now(),status,"TF32 off",flush=True)
        save_json(target/"state.json",status)
        try:
            run(target,name,uuid)
        except BaseException as error:
            save_json(target/"state.json",dict(status,state="failed",error=repr(error),ended=now()))
            raise
        save_json(target/"state.json",dict(status,state="completed",ended=now()))
        print(now(),name,"completed",flush=True)
