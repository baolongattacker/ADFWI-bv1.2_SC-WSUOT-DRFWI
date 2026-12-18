"""固定双卡子进程，GPU 0 含一次双带复核。没有优化器和模型迭代。"""
from common_d import *
from importlib.metadata import version

def backward(data,active,vp,kind,band,pair):
    """累加一次 72 炮 FP32 物理梯度 [z,x]，返回梯度、损失与资源记录。"""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outside=c.cuda_memory_snapshot()['nonallocator_bytes']
    start=time.perf_counter()
    bs,segments=pair
    net=make_network('grid','cuda:0',shape=vp.shape,water_rows=19,center_sediment=False)
    prop,_=operator(data['case'],vp,data['pulse'],32,'cuda:0',network=net,cfg=CFG,stage=ST,bounds=data['bounds'])
    mask=torch.as_tensor(active,device='cuda')
    taper=torch.as_tensor(data['taper'],device='cuda')
    ws=misfit(mask,band) if kind!=L2 else None
    total=maximum=0.
    sums=np.zeros(len(ws.bands) if ws else 0)
    for ix in np.arange(len(TRAIN)).reshape(-1,bs):
        pred=prop.forward(shot_index=ix,checkpoint_segments=segments)['p']
        require(prop.last_run_info.step_ratio==1,'CFL')
        if ix[0]==0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(),vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(),data['data']['rho'])
        obs=torch.as_tensor(data['obs'][ix],device='cuda')
        syn=(pred-torch.as_tensor(data['direct'][ix],device='cuda'))*taper
        loss,parts=objective(kind,ws,syn,obs,mask,ix)
        if parts is not None:
            sums+=parts
        if kind in [T,S]:
            maximum=max(maximum,ws.last_relative_residual)
        loss.backward()
        total+=float(loss.detach())
        snap=c.cuda_memory_snapshot()
        outside=max(outside,snap['nonallocator_bytes'])
        del pred,syn,obs,loss
    torch.cuda.synchronize()
    g=next(net.parameters()).grad.detach().cpu().numpy().copy()
    require(g.dtype==np.float32 and not g[:19].any() and norm(g)>0 and np.isfinite(g).all()
            and np.isfinite(total) and total>0 and maximum<=1e-5,'梯度、损失或收敛异常')
    if ws:
        require(abs(sums.mean()/total-1)<1e-6,'分带损失未闭合')
    rec=dict(loss=total,band_totals=sums.tolist(),valid_traces=int(active.sum()),pair=pair,
             peak_bytes=outside+snap['peak_reserved_bytes'],peak_allocated=snap['peak_allocated_bytes'],
             seconds=time.perf_counter()-start,uuid=os.environ['CUDA_VISIBLE_DEVICES'],
             sinkhorn_max_relative=maximum if kind in [T,S] else None)
    return g,rec

def check_online():
    """双带 WS-L2 在线与独立单带的等权和作 FP64 相对差核验。"""
    gs=[]
    losses=[]
    for key,*_ in CASES[:3]:
        meta=read_json(G/(key+'.json'))
        gs.append(read_grad(G/(key+'.npz'),meta))
        losses.append(meta['loss'])
    errors=dict(gradient=norm((gs[0]+gs[1])/2-gs[2])/norm(gs[2]),
                loss=abs((losses[0]+losses[1])/(2*losses[2])-1))
    save_json(R/'online_check.json',errors)
    print('WS-L2 QC',errors)
    require(max(errors.values())<1e-6,'在线复核失败')

def worker(i):
    """每卡串行执行预定单步反传。只在 CUDA OOM 时清理并回退一次。"""
    cfg=read_json(R/'inputs.json')
    c.bind(cfg['cards'][str(i)]['uuid'])
    print(now(),'GPU',i,os.getpid(),os.environ['CUDA_VISIBLE_DEVICES'],'loading')
    data,masks=load_inputs()
    np.testing.assert_array_equal(V[M0],data['data']['start'])
    np.testing.assert_array_equal(TRUE,data['data']['truth'])
    require(data['taper'].shape==(1,NT,1),'冻结时间窗')
    for key,m,kind,off,band in QUEUES[i]:
        active=masks[off]
        print(now(),'BEGIN',key)
        fallback=None
        try:
            g,rec=backward(data,active,V[m],kind,band,[2,1])
        except torch.cuda.OutOfMemoryError as exc:
            fallback=dict(reason=str(exc),pair=[2,1])
            print(now(),'OOM',key,fallback)
        if fallback:
            c.clean()
            g,rec=backward(data,active,V[m],kind,band,[12,8])
        c.clean()
        path=G/(key+'.npz')
        save_npz(path,g_raw=g,loss=np.array(rec['loss']),train_indices=np.array(TRAIN))
        rec.update(key=key,model=m,objective=kind,band=band,offset=off,fallback=fallback,
                   sha256=sha256(path),finished=now())
        save_json(G/(key+'.json'),rec)
        print(now(),'DONE',key,rec['seconds'],rec['loss'],rec['peak_bytes'])
        if key=='D1_wsl2_6km_online':
            check_online()

def prepare():
    """锁定 Stage C、P1 与离线扫描指纹，登记版本和队列，拒绝覆盖。"""
    _,hashes,ci=stage_c()
    p1=read_json(R/'p1_shot2_transport.json')
    require(sha256(R/'p1_shot2_arrays.npz')==p1['arrays_sha256'] and
            max(x['abs_error'] for x in p1['identity'])<1e-5,'P1')
    for path,h in p1['code'].items():
        require(sha256(D/path)==h,path)
    frozen={k:v for k,v in ci['frozen_sha256'].items() if Path(k).is_relative_to(FROZEN)}
    for k,h in {**ci['source_sha256'],**frozen}.items():
        require(sha256(k)==h,k)
    sweep=read_json(R/'hybrid.json')
    require(sweep['hashes']==hashes and sha256(R/'d3_hybrid_sweep.csv')==sweep['csv_sha256'],'D3 数据')
    sources=[*D.glob('*.py'),D/'env.sh',C/'analyze_stage_c.py',c.DR/'workflow/data_io.py',
             *map(Path,ci['source_sha256'])]
    cards=c.hardware()
    require(cards[1]['uuid']==p1['uuid'],'P1 GPU 1')
    save_npz(G/'oracle_models.npz',w_ovb=WO,w_dl=WL,**{k:V[k] for k in [O,L,J]})
    save_json(R/'inputs.json',dict(cards=cards,started=now(),pid=os.getpid(),seed=1234,tf32=False,
        allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],frozen_sha256=frozen,stage_c_sha256=hashes,
        queue=QUEUES,train=TRAIN,holdout=HOLD,dt_s=DT,nt=NT,water_rows=19,velocity_bounds=[900,4800],
        preprocessing=CFG['preprocessing'],pml=CFG['pml'],ws=BANDS,rho_ref=.035,per_band_matched=True,
        source_sha256={str(p):sha256(p) for p in sources},python=sys.executable,mask_qc=MASK_QC,
        p1_sha256=sha256(R/'p1_shot2_transport.json'),hybrid_sha256=sha256(R/'hybrid.json'),
        oracle_sha256=sha256(G/'oracle_models.npz'),rho='frozen true',boundary='plain',
        versions={k:version(k) for k in ['torch','deepwave','numpy','scipy','matplotlib']},
        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    return cards

def main():
    """独立协调两卡，等待子进程退出后自动汇总，异常写入状态文件和日志。"""
    status_file=R/'status.json'
    with (D/'logs/run.lock').open('x') as f:
        f.write(str(os.getpid()))
    require(not (R/'inputs.json').exists() and not any(G.iterdir()),'拒绝重写')
    status=dict(pid=os.getpid(),started=now(),status='preflight',pids=[])
    save_json(status_file,status)
    try:
        cards=prepare()
        jobs=[]
        for i in (0,1):
            with (D/'logs'/f'gpu{i}.log').open('x') as out:
                jobs.append(subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),str(i)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]['uuid']),stdin=subprocess.DEVNULL,
                    stdout=out,stderr=subprocess.STDOUT))
        status.update(pids=[p.pid for p in jobs],status='running')
        save_json(status_file,status)
        print(now(),status)
        status.update(exit_codes=[p.wait() for p in jobs],gpu_finished=now())
        require(status['exit_codes']==[0,0],'GPU worker 失败')
        status.update(status='analysis')
        save_json(status_file,status)
        subprocess.run([sys.executable,'-B',str(D/'analyze_stage_d.py')],check=True)
        status.update(status='completed',finished=now())
    except BaseException as exc:
        status.update(status='failed',finished=now(),error=repr(exc))
        raise
    finally:
        save_json(status_file,status)
        print(now(),status)
if __name__=='__main__':
    main() if len(sys.argv)==1 else worker(int(sys.argv[1]))
