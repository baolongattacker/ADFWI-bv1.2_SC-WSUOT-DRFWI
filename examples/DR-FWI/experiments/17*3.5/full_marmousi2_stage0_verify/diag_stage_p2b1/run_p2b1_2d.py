"""两张 A10 各自串行累积首步原始梯度。无优化器，无额外正演。"""
import time

from ps_ws_duot import *

M0,B0,B1,S3 = 'M0_linear','beta_000','beta_100','small_S3'
CW = 'CW-L2'
BASELINES = [L2,CW,WS]
PLAN = {0: [(M0,k) for k in (PL,P2,P4,SM)]+[(S3,k) for k in (PL,P2,P4)],
        1: [(m,k) for m in (B0,B1) for k in (P2,P4)]}


def file_for(m,k):
    """模型和目标名称映射到独立梯度路径。"""
    return G/(m+'__'+k+'.npz')


def references(m,k):
    """返回基线缓存路径，M0 的 CW 为 E 两个分带梯度等权平均。"""
    if m==M0:
        if k==CW:
            return [f.STAGE_E/'cache_grads'/('E1_cw_f'+freq+'.npz') for freq in ('2p8','4p2')]
        return [f.C/'cache_grads'/('M0_'+('drop18' if k==WS else 'l2_peak')+'_6.npz')]
    if m==S3:
        return [f.G/({L2:'P0_F0_l2',CW:'P0_F1_cw',WS:'P0_F4_wsduot'}[k]+'.npz')]
    b = m[-3:]
    label = {L2:'L2',CW:'CW_L2',WS:'WS_dUOT'}[k]
    return [f.G/f'P1_{label}_J{b}_q{b}.npz']


def load_gradient(m,k,ids):
    """校验归档哈希、训练炮、有效道与水层，返回 FP64 梯度及损失。"""
    paths = references(m,k) if k in BASELINES else [file_for(m,k)]
    grads,losses = [],[]
    for p in paths:
        meta = read_json(p.with_suffix('.json'))
        require(meta['sha256']==sha256(p) and meta['valid_traces']==(7248 if m==S3 else 14368),str(p))
        with np.load(p) as ar:
            np.testing.assert_array_equal(ar['train_indices'],ids)
            g = ar['g_raw']
            require(g.dtype==np.float32 and np.isfinite(g).all() and f.norm(g)>0
                    and not g[:37 if m==S3 else 19].any(),str(p))
            grads.append(g.astype(float))
            losses.append(meta.get('loss',meta.get('loss_b')))
    return np.mean(grads,0),float(np.mean(losses))


def energy(q,dt):
    """VJP 入口 [炮,时间,道] 的三窗平方和，含记录末样点。"""
    step = round(3/dt)
    return np.array([float(q[:,a:b].double().square().sum()) for a,b in
                     ((0,step),(step,2*step),(2*step,None))])


def reference_energy(size,syn,obs,mask,taper):
    """利用同批合成压力补齐历史未存的三窗统计，不再调用传播器。"""
    ans = {}
    x = syn.detach().requires_grad_(True)
    for k in BASELINES:
        if k==WS and size==FULL:
            continue  # 直接读取 P2a 已有的三窗能量
        if k==CW:
            ws = f.Misfit_WS_dUOT_PerBand(parameters(size,WS))
            loss = f.eval_objective(CW,ws,x,obs,mask,None,DT[size])[0]
        else:
            loss = Objective(size,k)(x,obs,mask)[0].sum()
        q = torch.autograd.grad(loss,x)[0]*taper
        ans[k] = energy(q,DT[size])
    return ans


def step(data,m,k,pair,refs):
    """在指定初模和冻结训练炮上求一次物理梯度及伴随能量。pair 为批大小、分段数。"""
    small = m==S3
    size = SMALL if small else FULL
    cfg,stage = (f.S3_CFG,f.S3_ST) if small else (f.CFG_FULL,f.ST_FULL)
    vp = data['data']['start'] if small else f.V_FULL[m]
    n,water = (48,37) if small else (72,19)
    bs,segments = pair
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    outside = f.cuda_memory_snapshot()['nonallocator_bytes']
    net = f.make_network('grid','cuda:0',shape=vp.shape,water_rows=water,center_sediment=False)
    prop,_ = f.operator(data['case'],vp,data['pulse'],20 if small else 32,'cuda:0',
                        network=net,cfg=cfg,stage=stage,bounds=data['bounds'])
    param = next(net.parameters())
    taper = torch.as_tensor(data['taper'],device='cuda')
    fun = Objective(size,k)
    total = density = residual = 0.
    iterations = valid = 0
    power = {k:np.zeros(3)}
    for j,ix in enumerate(np.arange(n).reshape(-1,bs)):
        pred = prop.forward(shot_index=ix,checkpoint_segments=segments)['p']
        require(prop.last_run_info.step_ratio==1,'CFL')
        if j==0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(),vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(),data['case']['rho'])
        obs = torch.as_tensor(data['obs'][ix],device='cuda')
        mask = torch.as_tensor(data['mask'][ix],device='cuda')
        valid += int((mask & (obs.abs().amax(1)>0)).sum())
        syn = ((pred.detach()-torch.as_tensor(data['direct'][ix],device='cuda'))*taper).requires_grad_()
        if refs:
            for key,val in reference_energy(size,syn,obs,mask,taper).items():
                power.setdefault(key,np.zeros(3))[:] += val
        losses,den = fun(syn,obs,mask)
        loss = losses.sum()
        total += float(loss.detach())
        if den is not None:
            density += float(den.detach().double().sum())
        residual = max(residual,fun.residual)
        iterations = max(iterations,fun.iterations)
        # 预处理的转置再乘一次 taper，伴随统计与 P2a 相同。
        q = torch.autograd.grad(loss,syn)[0]*taper
        require(torch.isfinite(q).all() and not q.transpose(1,2)[~mask].any(),'伴随源异常')
        power[k] += energy(q,DT[size])
        del syn,losses,loss,den
        pred.backward(q)
        del pred,q,obs
        snap = f.cuda_memory_snapshot()
        outside = max(outside,snap['nonallocator_bytes'])
        if j%6==0:
            print(f.now(),m,k,'shots',int(ix[-1])+1,'/',n,'max residual',residual,flush=True)
    g = param.grad.detach().cpu().numpy().copy()
    require(g.shape==vp.shape and g.dtype==np.float32 and np.isfinite(g).all() and
            f.norm(g)>0 and not g[:water].any() and np.isfinite(total) and total>0
            and residual<=1e-5 and valid==(7248 if small else 14368),'单步质控失败')
    require(all(np.isfinite(v).all() and v.sum()>0 for v in power.values()),'能量异常')
    rec = dict(model=m,method=k,loss=total,density_loss=density if k==PL else None,
               valid_traces=valid,pair=pair,uuid=os.environ['CUDA_VISIBLE_DEVICES'],
               peak_bytes=outside+snap['peak_reserved_bytes'],peak_allocated=snap['peak_allocated_bytes'],
               sinkhorn_max_relative=residual,iterations=iterations,seconds=time.monotonic()-start,
               energy={name:v.tolist() for name,v in power.items()},finished=f.now())
    return g,rec


def worker(gpu):
    """复核放行、绑定单卡 UUID，按预定顺序运行 7 或 4 次。仅 OOM 允许指定回退。"""
    part = read_json(R/'part1.json')
    require(part['passed'] and part['gate']==read_json(R/'gate.json') and
            part['gate']['source_sha256']==sha256(D/'ps_ws_duot.py') and len(part['rows'])==16,'1D 未通过')
    uid = read_json(R/'inputs.json')['cards'][str(gpu)]['uuid']
    require(os.environ['CUDA_VISIBLE_DEVICES']==uid,'物理卡')
    f.bind(uid)
    data = None
    previous = None
    for m,k in PLAN[gpu]:
        if data is None or (m==S3 and previous!=S3):
            data = f.load_small_training() if m==S3 else f.e.training()
        path = file_for(m,k)
        require(not path.exists(),'禁止覆盖')
        print(f.now(),'start',m,k,flush=True)
        rec = None
        try:
            g,rec = step(data,m,k,[2,1],m!=previous)
        except torch.cuda.OutOfMemoryError:
            print(f.now(),'OOM',m,k,flush=True)
        else:
            rec['fallback'] = False
        if rec is None:
            f.clean()
            g,rec = step(data,m,k,[12,16 if m==S3 else 8],m!=previous)
            rec['fallback'] = True
        save_npz(path,g_raw=g,train_indices=data['ids']-1,loss=np.array(rec['loss']))
        rec['sha256'] = sha256(path)
        save_json(path.with_suffix('.json'),rec)
        print(f.now(),'done',rec,flush=True)
        previous = m
        del g,rec
        f.clean()


if __name__=='__main__':
    worker(int(sys.argv[1]))
