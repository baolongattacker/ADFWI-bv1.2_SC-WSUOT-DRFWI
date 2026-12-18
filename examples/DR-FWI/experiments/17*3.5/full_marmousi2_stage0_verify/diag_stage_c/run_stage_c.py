"""固定 13 个总梯度，独立静态双卡队列，无优化器、无迭代。"""
from common_c import *
import json

def load_inputs():
    """校验逐道压力相同，构造训练道有效掩码及纯远偏移壳层。"""
    six=bundle()
    eleven=load_data(CFG,stage=dict(ST,file='band_4p5_off11km'))
    np.testing.assert_array_equal(eleven['ids']-1,TRAIN)
    np.testing.assert_array_equal(eleven['holdout_ids']-1,HOLD)
    for key in ['pulse','taper','obs','direct','offsets']:
        require(np.array_equal(six[key],eleven[key]),'冻结记录差异 '+key)
    a,b=six['mask'],eleven['mask']
    np.testing.assert_array_equal(b,eleven['offsets']<=11000.)
    require(not (a&~b).any(),'掩码未嵌套')
    masks={'6':a,'11':b,'shell':b&~a}
    require([int(x.sum()) for x in masks.values()]==[14368,21568,7200],'有效道数')
    return six,masks

def windows(obs,syn,active):
    """截取每个有效训练道最强散射事件附近的参考窗和候选窗，供离线半周期风险检查。"""
    # dt=2 ms，参考中心两侧各 0.2 s，候选最大平移 ±0.25 s。
    ref=obs.transpose(1,2)[active]
    pred=syn.detach().transpose(1,2)[active]
    center=ref.abs().argmax(1)
    def around(x,radius):
        """在峰值附近提取半宽 radius 点的窗，越界道由离线统计标为不可用。"""
        ix=center[:,None]+torch.arange(-radius,radius+1,device=x.device)
        return x.gather(1,ix.clamp(0,NT-1)).cpu().numpy()
    return center.cpu().numpy(),around(ref,100),around(pred,225)

def backward(b,active,vp,key,kind,pair):
    """一次 72 炮目标求导。返回未平滑物理网格梯度、分带统计和显存峰值。"""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outside=cuda_memory_snapshot()['nonallocator_bytes']
    t0=time.perf_counter()
    bs,seg=pair
    net=make_network('grid','cuda:0',shape=vp.shape,water_rows=19,center_sediment=False)
    prop,_=operator(b['case'],vp,b['pulse'],32,'cuda:0',network=net,cfg=CFG,stage=ST,bounds=b['bounds'])
    mask=torch.as_tensor(active,device='cuda')
    taper=torch.as_tensor(b['taper'],device='cuda')
    bands=params((2.8,4.2)) if kind=='drop18' else []
    ws=Misfit_WS_dUOT_PerBand([dict(dt=DT,trace_mask=mask,**p) for p in bands]) if bands else None
    byband=np.zeros(len(bands))
    total=0.
    residual=0.
    snippets=[]
    for k,ix in enumerate(np.arange(72).reshape(-1,bs)):
        pred=prop.forward(shot_index=ix,checkpoint_segments=seg)['p']
        require(prop.last_run_info.step_ratio==1,'CFL')
        if k==0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(),vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(),b['data']['rho'])
        direct=torch.as_tensor(b['direct'][ix],device='cuda')
        obs=torch.as_tensor(b['obs'][ix],device='cuda')
        syn=(pred-direct)*taper
        if bands:
            # 保持原 PerBand 逐道等权平均的运算顺序，另记未乘权的各通道目标值。
            vals=torch.stack([band.trace_losses(syn,obs,shot_index=ix) for band in ws.bands])
            byband+=vals.detach().double().sum((1,2)).cpu().numpy()
            loss=vals.mean(0).sum()
            residual=max(residual,float(ws.last_relative_residual))
            del vals
        else:
            loss=peak_normalized_l2(syn,obs,dt=DT,mask=mask[ix])
            if key=='M0_l2_peak_11':
                snippets.append(windows(obs,syn,mask[ix]))
        loss.backward()
        total+=float(loss.detach())
        snap=cuda_memory_snapshot()
        outside=max(outside,snap['nonallocator_bytes'])
        del pred,direct,obs,syn,loss
    torch.cuda.synchronize()
    grad=next(net.parameters()).grad.detach().cpu().numpy().copy()
    require(grad.dtype==np.float32 and not grad[:19].any() and np.isfinite(grad).all()
            and np.linalg.norm(grad)>0 and np.isfinite(total) and total>0,'梯度或损失异常')
    peak=outside+snap['peak_reserved_bytes']
    rec=dict(key=key,loss=total,band_loss_unweighted=dict(zip(['2.8','4.2'],byband.tolist())),
             valid_traces=int(active.sum()),pair=pair,seconds=time.perf_counter()-t0,
             peak_bytes=peak,peak_fraction=peak/snap['total_bytes'],nonallocator=outside,
             peak_reserved=snap['peak_reserved_bytes'],peak_allocated=snap['peak_allocated_bytes'],
             sinkhorn_max_relative=residual if bands else None,uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    if snippets:
        center,ref,cand=(np.concatenate(a) for a in zip(*snippets))
        i,j=np.nonzero(active)
        save_npz(CACHE/'event_windows.npz',center=center,obs=ref,syn=cand,
                 offset_m=b['offsets'][i,j],shot=np.array(TRAIN)[i],receiver=j)
    del net,prop,mask,ws,taper
    return rec,grad

def worker(i):
    """按卡执行队列，11 km 相关任务仅在显存不足时回退到 12 炮 8 分段。"""
    bind(read_json(RESULTS/'inputs.json')['cards'][str(i)]['uuid'])
    b,masks=load_inputs()
    truth,vs=models()
    require(b['data']['start'].tobytes()==vs[0].tobytes(),'初模不一致')
    print(now(),'GPU',i,os.getpid(),os.environ['CUDA_VISIBLE_DEVICES'],'inputs verified')
    for m,kind,off in QUEUES[i]:
        key=task(m,kind,off)
        print(now(),'BEGIN',key)
        fallback=None
        try:
            rec,g=backward(b,masks[off],vs[m],key,kind,[2,1])
        except torch.cuda.OutOfMemoryError as exc:
            if off=='6':
                raise
            fallback=dict(reason=str(exc),original_pair=[2,1],memory=cuda_memory_snapshot())
            print(now(),key,'OOM',fallback)
        if fallback:
            clean()
            rec,g=backward(b,masks[off],vs[m],key,kind,[12,8])
        path=CACHE/(key+'.npz')
        save_npz(path,g_raw=g,loss=np.array(rec['loss']),train_indices=np.array(TRAIN))
        rec.update(fallback=fallback,sha256=sha256(path))
        save_json(CACHE/(key+'.json'),rec)
        clean()
        print(now(),'DONE',key,rec['seconds'],rec['loss'],rec['peak_fraction'])

def run():
    """启动前锁定输入 SHA 与硬件。两队列各运行一次，阻塞等待子进程退出，不轮询。"""
    require(not (RESULTS/'inputs.json').exists(),'拒绝覆盖实验')
    cards=hardware()
    control=read_json(D.parent/'controls.json')
    require(sha256(CFG_PATH)==control['configs'][CFG_PATH.name],'Stage 0 配置变化')
    hashes=read_json(D.parent/'diag_decouple_b/results/probe_stage_b_report.json')['hashes']
    locked={}
    paths=[FROZEN/k for k in [*read_json(FROZEN/'manifest.json')['files'],'manifest.json','qc_report.json']]
    for p in paths+[a_path(k) for k in ['drop18','A0_l2','A0_ws']]:
        locked[str(p)]=sha256(p)
        require(locked[str(p)]==hashes[str(p)],'SHA-256 mismatch '+str(p))
    truth,vs=models()
    save_npz(CACHE/'models.npz',**dict(zip(MODELS,vs)))
    sources=[D/'common_c.py',Path(__file__),CFG_PATH,DR/'workflow/model_loss.py',
             ROOT/'ADFWI/fwi/misfit/ws_duot.py',ROOT/'ADFWI/propagator/acoustic_deepwave.py']
    save_json(RESULTS/'inputs.json',dict(cards=cards,started=now(),pid=os.getpid(),seed=1234,tf32=False,
              allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],frozen_sha256=locked,queue=QUEUES,
              train=TRAIN,holdout=HOLD,dt_s=DT,nt=NT,water_rows=WATER,velocity_bounds=[900,4800],
              preprocessing=CFG['preprocessing'],pml=CFG['pml'],ws=params((2.8,4.2)),rho_ref=.035,
              source_sha256={str(p):sha256(p) for p in sources},python=sys.executable,
              versions={k:version(k) for k in ['torch','deepwave','numpy','scipy','matplotlib']},
              git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    jobs=[]
    for i in range(2):
        with (D/'logs'/f'gpu{i}.log').open('x') as log:
            jobs.append(subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),str(i)],
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]['uuid']),stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT))
    status=dict(pids=[j.pid for j in jobs],started=now(),status='running')
    save_json(RESULTS/'gpu_status.json',status)
    codes=[j.wait() for j in jobs]
    status.update(exit_codes=codes,finished=now(),status='completed' if codes==[0,0] else 'failed')
    save_json(RESULTS/'gpu_status.json',status)
    require(codes==[0,0],str(codes))
    print(status)

if __name__=='__main__':
    run() if len(sys.argv)==1 else worker(int(sys.argv[1]))
