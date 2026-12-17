"""单组 20 个接受步，保存完整网格、优化器状态与真实模型指标。"""
from eval_b import *

def save_array(path,arr):
    """原子保存速度 [z,x]，m/s。"""
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.save(f,arr)
    tmp.replace(path)

def train(i,out,b,pair):
    """在固定 72 炮上完成一组，返回最终粗细网模型与末步统计。"""
    truth,initial,bounds=inputs_12p5m()
    exp=Experiment(i,pair,b)
    save_json(out/'config.json',dict(exp.cfg,seed=1234,train_indices=TRAIN,holdout_indices=HOLD,
              stage_a_reference=REF[i],gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],tf32=False))
    fine_prev=initial
    path=path25=0.
    v0=exp.previous.clone()
    mask=exp.mask
    true25=torch.as_tensor(b['data']['truth'],device=DEV)
    for n in range(1,21):
        print(now(),ARMS[i],'BEGIN',n)
        outside=reset_peak()
        t0=time.perf_counter()
        cache0=exp.cache()
        before,raw,smooth=exp.backward()
        if n==1:
            err=parity(i,smooth)
            require(err<1e-6,f'首步梯度硬检失败 {err}')
            save_npz(out/'first_gradient.npz',g_raw=raw,g_smooth=smooth,relative_l2=err)
            vp,gate=exp.first(before,out)
            after=gate['loss_after']
            retries=gate['retries']
            rate=gate['calibrated_lr']
            attempts=read_json(out/'first_step_gate.json')['attempts']
        else:
            try:
                vp,attempts=engine.guarded_step(exp.guard,exp.net,exp.opt,exp.sch,exp.previous,
                                              exp.velocity,evaluate=exp.cost,current_loss=before)
            except engine.StepRejected as exc:
                save_json(out/'rejected.json',dict(step=n,attempts=exc.attempts))
                raise
            after=attempts[-1]['objective_candidate']
            retries=len(attempts)-1
            rate=attempts[-1]['lr'][0]
        mem=peak(outside)
        elapsed=time.perf_counter()-t0
        cache=exp.cache()
        hits=cache['cache_hits']-cache0['cache_hits']
        require(i==5 or (hits>0 and cache['cache_evictions']==0),'缓存未命中或发生逐出')
        require(exp.sch.last_epoch==n and torch.equal(vp[~mask],v0[~mask]),'调度或水层异常')
        # 物理护栏在 25 m 沉积域标定；模型和累计路径沿用 Stage 0 的 12.5 m 细网。
        dv=(vp-exp.previous)[mask].double()
        target=(true25-exp.previous)[mask].double()
        cosine=float(torch.dot(dv,target)/(dv.norm()*target.norm())) if dv.norm()>0 and target.norm()>0 else None
        step=float(dv.square().mean().sqrt())
        path25+=step
        coarse=vp.cpu().numpy().copy()
        fine=refine(coarse,truth,bounds)
        step12=float(np.sqrt(np.mean((fine[37:].astype(float)-fine_prev[37:])**2)))
        path+=step12
        row=dict(arm=ARMS[i],update=n,time=now(),loss_before=before,loss_after=after,
                 step_rms=step,step_rms_12p5m=step12,path_rms=path,path_rms_25m=path25,
                 net_rms_25m=float((vp-v0)[mask].double().square().mean().sqrt()),retries=retries,
                 lr=rate,lr_next=exp.sch.get_last_lr()[0],guard_attempts=attempts,step_seconds=elapsed,
                 direction_cosine=cosine,cache_hits_step=hits,loss_increased=after>before,
                 raw_dot_step=float(np.vdot(raw.astype(float),coarse.astype(float)-exp.previous.cpu().numpy())),
                 **cache,**mem,**metrics(fine,truth,initial))
        if n==1:
            row.update(first_target=gate['target_rms_m_s'],relative_A=err)
        atomic_checkpoint(out/'checkpoints'/f'step_{n:02d}.pt',update=n,arm=ARMS[i],config=exp.cfg,
                          vp=vp.cpu(),network=exp.net.state_dict(),optimizer=exp.opt.state_dict(),
                          scheduler=exp.sch.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                          step_record=row)
        with (out/'trajectory.jsonl').open('a') as log:
            log.write(json.dumps(row,allow_nan=False)+'\n')
        print(now(),ARMS[i],'ACCEPT',n,'RMS',step,'loss',before,after,'s',elapsed,'peak',mem['peak_fraction'],
              'hits',hits,'evictions',cache['cache_evictions'],'retries',retries)
        exp.previous=vp
        fine_prev=fine
    save_array(out/'final_25m.npy',coarse)
    save_array(out/'handoff_12p5m.npy',fine)
    return coarse,fine,row

def main(i):
    """单物理 GPU 上的一个组，只有全局硬检完成方可启动。"""
    checks=read_json(R/'preflight.json')
    require(checks['passed'] and checks['probe_sha256']==sha256(PROBE),'启动硬检')
    gpu=0 if i in QUEUES[0] else 1
    uid=read_json(PROBE)['devices'][gpu]['uuid']
    bind(uid)
    out=RUNS/ARMS[i]
    out.mkdir(exist_ok=False)
    state=dict(arm=ARMS[i],gpu=gpu,uuid=uid,pid=os.getpid(),started=now(),status='training')
    save_json(out/'state.json',state)
    try:
        b=data25()
        coarse,fine,last=train(i,out,b,checks['pair'])
        del b
        release_cuda_cache()
        state.update(status='evaluating',train_finished=now())
        save_json(out/'state.json',state)
        final=holdout(coarse,fine)
        init=read_json(R/'initial.json')
        save_json(out/'stage_b_eval.json',dict(arm=ARMS[i],initial=init,final=last,holdout=final,
                  hashes={f:sha256(out/f) for f in ['config.json','final_25m.npy','handoff_12p5m.npy','trajectory.jsonl']}))
        state.update(status='completed',finished=now())
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),finished=now())
        raise
    finally:
        save_json(out/'state.json',state)

if __name__=='__main__':
    main(ARMS.index(sys.argv[1]))
