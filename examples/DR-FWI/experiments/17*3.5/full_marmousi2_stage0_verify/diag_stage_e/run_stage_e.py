"""titan 独立双卡队列。19 个训练集任务，两个 BM 任务各在共享正演上求第二个独立导数。"""
from features_e import *
from importlib.metadata import version

def backward(data,task,pair):
    """累积 72 训练炮 FP32 物理梯度，返回 [z,x] 网格、诊断数组、损失和资源记录。"""
    key,m,kind,band=task
    bs,segments=pair
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outside=c.cuda_memory_snapshot()['nonallocator_bytes']
    t0=time.perf_counter()
    vp=V[m]
    net=make_network('grid','cuda:0',shape=vp.shape,water_rows=19,center_sediment=False)
    prop,_=operator(data['case'],vp,data['pulse'],32,'cuda:0',network=net,cfg=CFG,stage=ST,bounds=data['bounds'])
    param=next(net.parameters())
    mask=torch.as_tensor(data['mask'],device='cuda')
    taper=torch.as_tensor(data['taper'],device='cuda')
    ws=d.misfit(mask,band) if kind!=L2 else None
    gden=torch.zeros_like(param) if kind=='E3b' else None
    total=dtotal=residual=0.
    stats=[]
    check=None
    digest=hashlib.sha256()
    for n,ix in enumerate(np.arange(72).reshape(-1,bs)):
        pred=prop.forward(shot_index=ix,checkpoint_segments=segments)['p']
        require(prop.last_run_info.step_ratio==1,'CFL')
        if n==0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(),vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(),data['case']['rho'])
        obs=torch.as_tensor(data['obs'][ix],device='cuda')
        syn=(pred-torch.as_tensor(data['direct'][ix],device='cuda'))*taper
        active=mask[ix]
        require(int((active & (obs.abs().amax(1)==0)).sum())==0,'活动掩码有静音道')
        if m=='true':
            digest.update(syn.detach().transpose(1,2)[active].cpu().numpy().tobytes())
        if band is not None:
            if n==0 and kind=='E3b' and band==0:
                check=chain_check(syn,obs,active)
                print(now(),'E4 real batch',check)
            loss,density,info=terms(ws.bands[0],syn,obs,active,kind)
            if density is not None:
                # 两个不同伴随源，复用正演保存的波场。autograd.grad 不累加到 param.grad。
                gden.add_(torch.autograd.grad(density,param,retain_graph=True)[0])
                dtotal+=float(density.detach())
                rows,cols=np.nonzero(info.pop('effective').cpu().numpy())
                stats.append(dict(shot=np.array(TRAIN)[ix[rows]],receiver=cols,offset=data['offsets'][ix[rows],cols],
                                  **{k:v.detach().cpu().numpy() for k,v in info.items()}))
                del density,info
        else:
            loss,_=d.objective(kind,ws,syn,obs,mask,ix)
            if kind==S:
                residual=max(residual,ws.last_relative_residual)
        loss.backward()
        total+=float(loss.detach())
        snap=c.cuda_memory_snapshot()
        outside=max(outside,snap['nonallocator_bytes'])
        del pred,syn,obs,loss
    torch.cuda.synchronize()
    arrays=dict(g_raw=param.grad.detach().cpu().numpy().copy(),loss=np.array(total),train_indices=np.array(TRAIN))
    if stats:
        arrays.update(g_density=gden.detach().cpu().numpy().copy(),density_loss=np.array(dtotal))
        arrays.update({k:np.concatenate([r[k] for r in stats]) for k in stats[0]})
        require(len(arrays['mass'])==14368 and dtotal>0 and np.isfinite(dtotal),'E3b 密度')
    for field in ['g_raw','g_density']:
        if field in arrays:
            g=arrays[field]
            require(g.shape==TRUE.shape and g.dtype==np.float32 and np.isfinite(g).all()
                    and not g[:19].any() and (m=='true' or norm(g)>0),'梯度异常')
    require(np.isfinite(total) and (total>0 or m=='true') and residual<=1e-5,'损失或收敛异常')
    rec=dict(key=key,model=m,kind=kind,band=band,pair=pair,loss=total,density_loss=dtotal if stats else None,
             gradient_passes=2 if stats else 1,check=check,valid_traces=14368,seconds=time.perf_counter()-t0,
             peak_bytes=outside+snap['peak_reserved_bytes'],peak_allocated=snap['peak_allocated_bytes'],
             uuid=os.environ['CUDA_VISIBLE_DEVICES'],true_pressure_sha256=digest.hexdigest() if m=='true' else None,
             sinkhorn_max_relative=residual if kind==S else None)
    return arrays,rec

def worker(i):
    """按 UUID 绑定 A10，每项只允许一次 OOM 回退，释放后写独立缓存。"""
    cfg=read_json(R/'inputs.json')
    c.bind(cfg['cards'][str(i)]['uuid'])
    print(now(),'GPU',i,os.getpid(),os.environ['CUDA_VISIBLE_DEVICES'],'loading 6 km')
    data=training()
    for task in QUEUES[i]:
        key=task[0]
        print(now(),'BEGIN',key)
        start=time.perf_counter()
        fallback=None
        try:
            arr,meta=backward(data,task,[2,1])
        except torch.cuda.OutOfMemoryError as exc:
            fallback=dict(reason=str(exc),pair=[2,1])
            print(now(),'OOM',key,fallback)
        if fallback:
            c.clean()
            arr,meta=backward(data,task,[12,8])
        c.clean()
        path=G/(key+'.npz')
        save_npz(path,**arr)
        meta.update(sha256=sha256(path),fallback=fallback,finished=now(),wall_s=time.perf_counter()-start)
        save_json(G/(key+'.json'),meta)
        print(now(),'DONE',key,meta['seconds'],meta['loss'],meta['peak_bytes'])
        del arr

def prepare():
    """锁定输入、源码、模型和运行参数，记录路径迁移后的绝对地址。"""
    locked=audit()
    _,hashes,qc=reuse()
    cards=c.hardware()
    save_npz(G/'beta_models.npz',**{k:v for k,v in V.items() if k.startswith('beta_')})
    src=[*D.glob('*.py'),D/'env.sh']
    versions={k:version(k) for k in ['torch','deepwave','numpy','scipy','matplotlib']}
    require(versions==DI['versions'],'环境变化')
    save_json(R/'inputs.json',dict(started=now(),pid=os.getpid(),host='titan',cards=cards,seed=1234,tf32=False,
            allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],queue=QUEUES,train=TRAIN,holdout_excluded=HOLD,
            dt_s=DT,nt=NT,water_rows=19,vp_bounds=[900,4800],rho='frozen true',boundary='plain',
            config=c.CFG_PATH.name,observations=str(FROZEN),band=ST['file'],preprocessing=CFG['preprocessing'],
            pml=CFG['pml'],ws=BANDS,rho_ref=.035,per_band_matched=True,betas=BETAS,oracle=True,
            beta_models_sha256=sha256(G/'beta_models.npz'),reuse_qc=qc,gradient_sha256=hashes,
            source_sha256={str(p):sha256(p) for p in src},inputs_sha256=locked,versions=versions,python=sys.executable,
            git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    return cards

def main():
    """父进程阻塞等候子任务，双卡成功后只调用一次确定性离线分析，失败保留现场。"""
    with (D/'logs/run.lock').open('x') as f:
        f.write(str(os.getpid()))
    require(not any(G.iterdir()) and not any(R.iterdir()),'拒绝覆盖')
    start=time.perf_counter()
    status=dict(pid=os.getpid(),started=now(),status='preflight')
    save_json(R/'status.json',status)
    try:
        cards=prepare()
        jobs=[]
        for i in (0,1):
            with (D/'logs'/f'gpu{i}.log').open('x') as log:
                jobs.append(subprocess.Popen([sys.executable,'-B',str(D/'run_stage_e.py'),str(i)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]['uuid']),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT))
        status.update(pids=[x.pid for x in jobs],status='running')
        save_json(R/'status.json',status)
        print(now(),status)
        status.update(exit_codes=[x.wait() for x in jobs],gpu_finished=now(),through_gpu_s=time.perf_counter()-start)
        require(status['exit_codes']==[0,0],'GPU worker 失败，见分卡日志')
        status.update(status='analysis')
        save_json(R/'status.json',status)
        subprocess.run([sys.executable,'-B',str(D/'analyze_stage_e.py')],check=True)
        status.update(status='completed')
    except BaseException as exc:
        status.update(status='failed',error=repr(exc))
        raise
    finally:
        status.update(finished=now(),wall_s=time.perf_counter()-start)
        save_json(R/'status.json',status)
        print(now(),status)
if __name__=='__main__':
    main() if len(sys.argv)==1 else worker(int(sys.argv[1]))
