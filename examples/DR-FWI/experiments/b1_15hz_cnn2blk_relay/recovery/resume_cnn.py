"""单卡 15 Hz 接力。只读检查已接受步，沿用 S3 三频带留出评分。"""
from contextlib import redirect_stdout
from importlib.metadata import version
import json
import os
import re
import sys
import numpy as np
import shutil
from pathlib import Path
REC = Path(__file__).resolve().parent
sys.path.insert(0,str(REC.parent))
from prepare_b1_configs import (HERE, NAMES, UUIDS, SEED, VP, HOLD, BANDS, GRID, FROZEN,
                                now, bind, verify_bundle, fingerprints, load_config, old)
from s3_metrics import measure


def motion(vp,start,truth):
    """输入同网格 [z,x] 三个 Vp (m/s)，返回沉积域净位移 RMS 和相对于目标扰动的余弦。"""
    d = vp[37:].astype(float)-start[37:]
    target = truth[37:].astype(float)-start[37:]
    scale = np.linalg.norm(d)*np.linalg.norm(target)
    return dict(rms_m_s=float(np.sqrt(np.mean(d*d))),
                cosine=float(np.sum(d*target)/scale) if scale else None)


def step_stats(row,mean):
    """由已接受步的沉积层平均增量和 RMS (m/s) 求正交 DC 能量占比及护栏信息。"""
    rms = row["rms_update_m_s"]
    return dict(step=row["stage_step"],update=200+row["stage_step"],mean_m_s=mean,rms_m_s=rms,
                dc_fraction=(mean/rms)**2 if rms else None,direction_cosine=row["direction_cosine"],
                retries=row["retries"],lr=row["effective_lr"],seconds=row["update_seconds"],
                peak_fraction=row["memory"]["peak_memory_fraction"])


class StepLog:
    """在工作流发布检查点后只映射读取 Vp，转发标准输出并记录每一步实测值。"""
    def __init__(self,out,tr):
        self.out,self.tr,self.stream = out,tr,sys.stdout
        self.previous = np.load(VP)
        self.steps = []

    def write(self,text):
        """从工作流进度行定位已接受步，校验水层、RMS 与连续性，输出步级 JSONL。"""
        n = self.stream.write(text)
        hit = re.match(r"^(\d+)/80 \[",text)
        if not hit:
            return n
        report = self.out/"report"
        k = int(hit.group(1))
        state = torch.load(self.out/"artifacts/checkpoint.pt",map_location="cpu",weights_only=True,mmap=True)
        row = state["history"][-1]
        require(k==len(self.steps)+1==state["update"]==row["update"] and row["water_max_delta_m_s"]==0
                and not row["memory_fallback"] and row["memory"]["effective_checkpoint_segments"]==
                self.tr["checkpoint_segments"],"接受步序号、水层或分段异常")
        vp = state["vp"].numpy().copy()
        delta = vp[37:].astype(float)-self.previous[37:]
        np.testing.assert_allclose(np.sqrt(np.mean(delta**2)),row["rms_update_m_s"],rtol=1e-6)
        stats = step_stats(row,float(delta.mean()))
        self.steps.append(stats)
        self.previous = vp
        with (report/"b1_steps.jsonl").open("a") as stream:
            stream.write(json.dumps(stats,allow_nan=False)+"\n")
        if k==1:
            gate = read_json(report/"first_step_gate.json")
            trial = gate["attempts"][-1]
            diff = read_json(report/"continuity.json")["max_absolute_m_s"]
            require(diff==0 and gate["passed"] and trial["accepted"] and
                    np.array_equal(state["initial_vp"].numpy(),np.load(VP)),"交接或首步验收异常")
            save_json(self.out/"startup.json",dict(pid=os.getpid(),time=now(),**stats,
                      uuid=os.environ["CUDA_VISIBLE_DEVICES"],max_absolute_m_s=diff,
                      target_rms_m_s=trial["target_rms_m_s"],gate_passed=gate["passed"],
                      backoff=row["retries"]>0,calibration=trial["calibration"],
                      loss_before=trial["loss_before"],loss_after=trial["loss_after"],
                      below_soft_limit=stats["peak_fraction"]<self.tr["memory_soft_limit_fraction"]))
        self.stream.write(f' seconds={stats["seconds"]:.3f} peak={stats["peak_fraction"]:.3%}'
                          f' retries={stats["retries"]} DC={stats["dc_fraction"]} {now()}')
        return n

    def flush(self):
        """同步刷新当前日志。"""
        self.stream.flush()


def holdouts(out,cfg,vp):
    """终模 Vp [z,x] (m/s) 按 S3 口径求三频带八炮相对 L2 和 WS-dUOT 逐炮及合计。"""
    from workflow.evaluate import holdout_fields, rel_l2_fp64
    from workflow.model_loss import _build_ws_misfit, resolve_ws_params
    scores,params = {},{}
    report = out/"report"
    for key,hz in BANDS.items():
        print(now(),"holdout",key,flush=True)
        stage = dict(file=key,band_hz=hz)
        b = load_data(cfg,stage=stage)
        require((b["holdout_ids"]-1).tolist()==HOLD,"留出炮变化")
        ref,predict = holdout_fields(cfg,b,"cuda:0",stage=stage)
        if key=="band_15":
            path = report/"holdout_prediction.npz"
            require(sha256(path)==read_json(report/"holdout_metrics.json")["prediction_sha256"],"留出压力指纹异常")
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["vp"],vp)
                np.testing.assert_array_equal(saved["shot_ids"],b["holdout_ids"])
                np.testing.assert_array_equal(saved["band_hz"],hz)
                pred = saved["prediction"]
        else:
            pred = predict(vp)
            save_npz(report/f"holdout_prediction_{key}.npz",prediction=pred,vp=vp,
                     shot_ids=b["holdout_ids"],band_hz=hz,time_s=b["coords"][2])
        # 有效压力已扣直达和加窗。复用 S3 的逐道 WS 损失及相同的默认物理标定。
        params[key] = resolve_ws_params(.001,5501,hz,old.SAFE)
        ws = _build_ws_misfit(.001,5501,hz,torch.ones((8,151),dtype=torch.bool,device="cuda:0"),old.SAFE)
        with torch.no_grad():
            values = ws.trace_losses(torch.as_tensor(pred,device="cuda:0"),torch.as_tensor(ref,device="cuda:0"),
                                     shot_index=np.arange(8)).double().sum(dim=1).cpu().numpy()
        require(values.shape==(8,) and np.isfinite(values).all(),"WS 留出失配异常")
        shots = [dict(index_0based=s,shot_id=s+1,x_m=float(b["holdout"]["source_x"][i]*12.5),
                      relative_l2=rel_l2_fp64(pred[i],ref[i]),ws_duot=float(values[i])) for i,s in enumerate(HOLD)]
        scores[key] = dict(relative_l2=rel_l2_fp64(pred,ref),ws_duot=float(values.sum()),per_shot=shots)
        del ws,predict,b,ref,pred
    return scores,params


def run(out,name,uuid):
    """按物理卡 UUID 执行 80 步，检查终模与已接受步并发布统一评测 JSON。"""
    from workflow import engine
    from workflow.evaluate import paper_model_metrics
    ctrl = read_json(HERE/"controls.json")
    path = HERE/"configs"/(name+".yaml")
    cfg = load_config(path,training=True)
    require(ctrl["passed"] and sha256(path)==ctrl["configs"][name] and ctrl["sources"]==fingerprints()
            and ctrl["bundle"]==verify_bundle() and ctrl["inputs"]["sha256"]==sha256(VP)
            and ctrl["seed"]==SEED and all(version(k)==v for k,v in ctrl["environment"]["packages"].items()),
            "输入、源码或配置变化")
    manifest = dict(git_sha=ctrl["environment"]["git"],workflow_source_sha256=ctrl["sources"],
                    controls_sha256=sha256(HERE/"controls.json"),uuid=uuid,seed=SEED,tf32=False)
    require(read_json(out/"manifest.json")==manifest and name==NAMES[0] and
            read_json(out/"state.json")["state"]=="failed","未找到匹配的 CNN 失败现场")
    snapshot = REC/"failed_step1"
    shutil.copytree(out,snapshot)
    resume = snapshot/"artifacts/checkpoint.pt"
    checkpoint = torch.load(resume,weights_only=True,map_location="cpu",mmap=True)
    require(checkpoint["update"]==1 and sha256(resume)==sha256(out/"artifacts/checkpoint.pt"),
            "第 1 步断点不一致")
    status.update(allocator=os.environ["PYTORCH_ALLOC_CONF"],resume_sha256=sha256(resume),
                  script_sha256=sha256(Path(__file__)),resume_step=1)
    save_json(out/"state.json",status)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log = StepLog(out,cfg["training"])
    # 从已接受步恢复前一帧及 DC 历史。Adam、调度器和随机数状态均由原 engine 恢复。
    log.previous = checkpoint["vp"].numpy().copy()
    log.steps = [json.loads(line) for line in (snapshot/"report/b1_steps.jsonl").read_text().splitlines()]
    require(len(log.steps)==1 and log.steps[0]["update"]==201,"步级记录不符")
    del checkpoint
    print("Resuming",status,flush=True)
    with redirect_stdout(log):
        engine.run(cfg,SEED,out,resume=resume,device="cuda:0",diagnostic_every=10)
    final = out/"artifacts/final_model.npz"
    with np.load(final) as model, np.load(FROZEN/"models_and_geometry.npz") as f:
        vp,x,z = model["vp"],model["x"],model["z"]
        linear,truth = f["vp_start"],f["vp_true"]
    require(len(log.steps)==80 and np.array_equal(log.previous,vp) and np.array_equal(vp[:37],truth[:37]),
            "末步或水层异常")
    start = np.load(VP)
    net = dict(from_200=motion(vp,start,truth),from_linear=motion(vp,linear,truth))
    mask = np.broadcast_to(z[:,None]>=462.5,vp.shape)
    error = paper_model_metrics(vp,truth,x,z,mask)
    rows = [json.loads(s) for s in (out/"report/metrics.jsonl").read_text().splitlines()]
    require(len(rows)==80 and sha256(out/"artifacts/gradient_snapshot.npz")==rows[0]["gradient_snapshot_sha256"],
            "步记录或首步梯度异常")
    # S3 分层统计的高速体变化以线性模型为基准。阶段内位移另据实际第 200 步计算。
    row = dict(rows[-1],net_displacement_rms_m_s=net["from_linear"]["rms_m_s"])
    details = measure(vp,linear,truth,x,z,row)
    holdout,params = holdouts(out,cfg,vp)
    save_json(out/"b1_eval.json",dict(arm=name,uuid=uuid,completed=now(),updates=80,global_step=280,
              controls_sha256=manifest["controls_sha256"],final_sha256=sha256(final),
              model_error=error,depth=details["depth"],fast=details["fast"],net=net,steps=log.steps,
              holdout=holdout,ws_params=params,ws_reduction="sum of 8 x 151 trace losses, channel mean, s^2",
              peak_fraction=max(r["peak_fraction"] for r in log.steps),
              seconds=sum(r["seconds"] for r in log.steps),retries=sum(r["retries"] for r in log.steps)))


if __name__=="__main__":
    name,uuid = sys.argv[1:]
    if UUIDS[NAMES.index(name)]!=uuid:
        raise ValueError("物理 GPU 与分组不符")
    torch = bind(uuid)
    from workflow.data_io import require, load_data, read_json, save_json, save_npz, sha256
    out = HERE/"runs"/name
    require(name==NAMES[0] and not (REC/"failed_step1").exists(),"防止重复续跑")
    status = dict(arm=name,uuid=uuid,pid=os.getpid(),started=now(),state="running")
    print(status,"dual TF32 off",flush=True)
    try:
        run(out,name,uuid)
    except BaseException as error:
        failed = dict(status,state="failed",error=repr(error),ended=now())
        save_json(REC/"failure.json",failed)
        if read_json(out/"state.json")["pid"]==os.getpid():
            save_json(out/"state.json",failed)
        raise
    save_json(out/"state.json",dict(status,state="completed",ended=now()))
    print(now(),name,"completed",flush=True)
