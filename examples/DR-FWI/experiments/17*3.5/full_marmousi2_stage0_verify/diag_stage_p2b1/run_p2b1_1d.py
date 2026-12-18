"""冻结子波 1D 试验与独立 FP64 数值门禁，GPU 1。"""
import csv
from ps_ws_duot import *

PASSBAND = {FULL: (1.5,4.5), SMALL: (2.5,8.5)}


def random_trace(size, seed):
    """通过截取高斯白噪声的指定频带产生随机相位道，单位峰值，FP64。"""
    n = NT[size]
    hz = np.fft.rfftfreq(n, DT[size])
    lo,hi = PASSBAND[size]
    s = np.fft.rfft(np.random.default_rng(seed).normal(size=n))
    x = np.fft.irfft(s*((hz>=lo)&(hz<=hi)), n)
    return torch.tensor(x/abs(x).max(), device='cuda')


def check(size,kind,tol):
    """两类随机道上验证压力方向导数、自回放、极性代数与精确零子梯度。"""
    fun = Objective(size,kind)
    for p in fun.bands:
        p.tolerance = tol
    x,y,u,v = [random_trace(size,seed) for seed in range(1234,1238)]
    z = torch.tensor([0.,-2.,1.],device='cuda',dtype=x.dtype).reshape(1,1,-1).requires_grad_()
    c = split(torch.complex(z,z),kind)
    assert (c>=0).all()
    if kind==SM:
        assert (c>0).all()
    torch.testing.assert_close(c[:,0]-c[:,1],z[:,0])
    if kind==P4:
        torch.testing.assert_close(c[:,2]-c[:,3],z[:,0])
    slope = float(torch.autograd.grad(c[0,0,0],z)[0][0,0,0])
    assert slope == (.5 if kind==SM else 0.)
    # 第 2 道含精确零样点，第 3 道为自回放，第 4 道静音观测。
    x0,y0 = x.clone(),y.clone()
    x0[::11],y0[::13] = 0.,0.
    a = torch.stack([x,x0,y,x],1)[None].requires_grad_()
    b = torch.stack([y,y0,y,0*y],1)[None]
    for p in fun.bands:
        zz = f.morlet_feature(p, a.detach(), 'CW')
        c = split(zz,kind)
        assert (c>=0).all()
        if kind==SM:
            assert (c>0).all()
        if kind==P4:
            torch.testing.assert_close(c[:,2]-c[:,3],zz.imag[:,0])
        torch.testing.assert_close(c[:,0]-c[:,1],zz.real[:,0])
    loss,_ = fun(a,b)
    g = torch.autograd.grad(loss.sum(),a)[0]
    assert torch.isfinite(g).all() and loss[0,3]==0 and not g[:,:,3].any()
    replay,gn = float(loss[0,2].detach()),float(g[:,:,2].norm())
    directions = torch.stack([u,v,y-x],1)
    directions /= directions.norm(dim=0)
    h = 1e-6
    with torch.no_grad():
        batch = a[0,:,:2,None]+h*torch.cat([directions,-directions],1)[:,None,:]
        obs = b[0,:,:2,None].expand_as(batch)
        r,_ = fun(batch.flatten(1)[None],obs.flatten(1)[None])
        plus,minus = r.view(2,6).chunk(2,dim=-1)
        fd = (plus-minus)/(2*h)
        ad = g[0,:,:2].T @ directions
        rel = (ad-fd).abs()/torch.maximum(ad.abs(),fd.abs()).clamp_min(1e-30)
    return dict(size=size,method=kind,h=h,fd=fd.tolist(),autograd=ad.tolist(),relative=rel.tolist(),
                zero_slope=slope,replay=replay,grad_norm=gn,max_relative=float(rel.max()),
                passed=bool(rel.max()<1e-6 and abs(replay)<1e-10 and gn<1e-7))


def gate():
    """固定相同样本、方向和差分步长，并列保存生产与 FP64 复核，后者决定放行。"""
    checks = {}
    for tol in (1e-5,1e-9):
        rows = [check(s,k,tol) for s in BIN for k in (P2,P4,SM)]
        checks[str(tol)] = rows
        print('FP64',tol,[(r['size'],r['method'],r['max_relative'],r['passed']) for r in rows],flush=True)
    result = dict(checks=checks,passed=all(r['passed'] for r in checks['1e-09']),
                  decision_tolerance=1e-9,production_tolerance=1e-5,device=os.environ['CUDA_VISIBLE_DEVICES'],
                  seed=1234,source_sha256=sha256(D/'ps_ws_duot.py'),time=f.now())
    save_json(R/'gate.json',result)
    return result


def wave(size):
    """原样读取冻结源，主周期由零填充频谱峰定义，返回道、峰样点与 f0 (Hz)。"""
    with np.load(PATHS[size]) as ar:
        w = ar['wavelet'].astype(float)
    require(w.shape==(NT[size],) and np.isfinite(w).all(), '冻结源')
    nfft = 2**18
    f0 = np.abs(np.fft.rfft(w,nfft)).argmax()/(nfft*DT[size])
    return torch.tensor(w,device='cuda'),int(abs(w).argmax()),float(f0)


def events(w,peak,centers):
    """把主峰放在各指定样点，零延拓无循环回绕。输出 [1,nt,道]。"""
    idx = torch.arange(w.numel(),device=w.device)[:,None]+peak-torch.as_tensor(centers,device=w.device)
    return (w[idx.clamp(0,w.numel()-1)]*((idx>=0)&(idx<w.numel())))[None]


def evaluate(fun,x,y,derivatives=False):
    """多道并行评估主损失和附报密度，导数对未归一合成波形求取。"""
    x = x.detach().requires_grad_(derivatives)
    val,density = fun(x,y.expand_as(x))
    out = {}
    for name,r in ((fun.kind,val),(DENS,density)):
        if r is None:
            continue
        require(torch.isfinite(r).all(),'1D 非有限')
        grad = torch.autograd.grad(r.sum(),x,retain_graph=density is not None and name==PL)[0] if derivatives else None
        out[name] = (r.detach().flatten().cpu().numpy(),grad)
    return out


def window(t,loss,ok=None):
    """以真对齐点为中心，两边逐点严格上升，返回左右端点和全宽 (s)。"""
    i = j = int(np.flatnonzero(t==0)[0])
    while i>0 and loss[i-1]>loss[i] and (ok is None or ok[i-1]):
        i -= 1
    while j+1<len(t) and loss[j+1]>loss[j] and (ok is None or ok[j+1]):
        j += 1
    return dict(left_s=float(t[i]),right_s=float(t[j]),width_s=float(t[j]-t[i]))


def trial(size,kind):
    """单事件全采样、等幅双事件差异时移、固定噪声观测和极性翻转。"""
    w,peak,f0 = wave(size)
    dt = DT[size]
    center = len(w)//2
    one = events(w,peak,[center])
    fun = Objective(size,kind)
    names = [kind,DENS] if kind==PL else [kind]
    m = round(1/dt)
    shifts = np.arange(-m,m+1)
    # 噪声扫描保留 ±1 s 范围，零点邻域 ±20 ms 使用原采样。
    scan = np.unique(np.r_[shifts[::round(.01/dt)],shifts[np.abs(shifts)*dt<=.02]])
    stats = {k:dict(size=size,method=k,f0_hz=f0,T0_s=1/f0) for k in names}
    raw = {k:dict(t=shifts*dt,noise_t=scan*dt) for k in names}
    batch = 512//(4 if kind==P4 else 2)
    for i in range(0,len(shifts),batch):
        x = events(w,peak,center+shifts[i:i+batch])
        for k,(v,_) in evaluate(fun,x,one).items():
            raw[k].setdefault('loss',[]).append(v)
    for k,(v,g) in evaluate(fun,-one,one,True).items():
        a = raw[k]
        L = a['loss'] = np.concatenate(a['loss'])
        win = window(a['t'],L)
        stats[k].update(**win,width_T0=win['width_s']*f0,
                        minimum_s=float(a['t'][L.argmin()]),self_loss=float(L[m]),
                        local_minima=int(((L[1:-1]<L[:-2])&(L[1:-1]<L[2:])).sum()),
                        curvature=float((L[m+1]+L[m-1]-2*L[m])/dt**2),
                        polarity=float(v[0]-L[m]),polarity_grad=float(g.norm()))
    for gap in (.4,.8):
        # 第一事件固定，第二事件移动。用波形对峰时的中心差分投影伴随，测未移动事件串扰。
        key = 'gap'+str(round(gap*1000))
        half = round(.5*gap/dt)
        first = events(w,peak,[center-half])
        obs = first+events(w,peak,[center+half])
        offsets = np.arange(-half,half+1,round(.01/dt))
        centers = center+half+offsets
        x = first+events(w,peak,centers)
        def tangent(loc):
            """峰时增加 1 s 对应的波形切向量，差分步长 dt。"""
            return (events(w,peak,loc+1)-events(w,peak,loc-1))/(2*dt)
        d1,d2 = tangent(np.array([center-half])),tangent(centers)
        for k,(v,g) in evaluate(fun,x,obs,True).items():
            q1,q2 = [(g*d).sum(1).flatten().cpu().numpy() for d in (d1,d2)]
            t = offsets*dt
            ok = (q2*t>0)&(abs(q1)<abs(q2))
            win = window(t,v,ok)
            raw[k][key] = np.stack([t,v,q1,q2])
            stats[k].update({key+'_'+a:b for a,b in win.items()})
            stats[k][key+'_cross_peak'] = float(abs(q1).max())
            stats[k][key+'_cross_ratio'] = float(abs(q1).max()/abs(q2).max())
    for db in (20,10,5):
        noise = torch.stack([random_trace(size,s) for s in range(1234,1244)],1)[None]
        obs = one+noise/noise.norm(dim=1,keepdim=True)*one.norm()*10**(-db/20)
        ii,jj = np.indices((10,len(scan))).reshape(2,-1)
        key = 'snr'+str(db)
        for i in range(0,len(ii),batch):
            x = events(w,peak,center+scan[jj[i:i+batch]])
            for k,(v,_) in evaluate(fun,x,obs[:,:,ii[i:i+batch]]).items():
                raw[k].setdefault(key,[]).append(v)
        for k in names:
            curves = raw[k][key] = np.concatenate(raw[k][key]).reshape(10,-1)
            drift = raw[k]['noise_t'][curves.argmin(1)]
            raw[k][key+'_shifts'] = drift
            stats[k][key+'_bias_s'] = float(drift.mean())
            stats[k][key+'_mae_s'] = float(abs(drift).mean())
            stats[k][key+'_max_s'] = float(abs(drift).max())
    for k in names:
        path = G/(size+'_'+k+'.npz')
        save_npz(path,**raw[k])
        stats[k].update(sha256=sha256(path))
        save_json(path.with_suffix('.json'),stats[k])
    print(f.now(),size,kind,stats[kind],flush=True)
    return list(stats.values())


def run():
    """按 FP64 门禁记录复用已核验结果，全部 1D 完成后才发布放行状态。"""
    f.bind(os.environ['CUDA_VISIBLE_DEVICES'])
    record = read_json(R/'gate.json') if (R/'gate.json').exists() else gate()
    require(record['source_sha256']==sha256(D/'ps_ws_duot.py') and
            record['device']==os.environ['CUDA_VISIBLE_DEVICES'],'门禁来源')
    rows = []
    for size in BIN:
        for kind in METHODS:
            print(f.now(),'starting',size,kind,flush=True)
            if size==FULL and kind==L2 and (G/'full_L2_peak.json').exists():
                pilot = read_json(G/'full_L2_peak.json')
                require(sha256(G/'full_L2_peak.npz')==pilot['sha256'],'L2 预检指纹')
                rows.append(pilot)
            else:
                rows.extend(trial(size,kind))
            f.clean()
    for row in rows:
        for tol,checks in record['checks'].items():
            rec = next((c for c in checks if c['size']==row['size'] and c['method']==row['method']),{})
            for key in ['max_relative','replay','grad_norm','passed']:
                row[tol+'_'+key] = rec.get(key)
    with (R/'p2b1_1d_metrics.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        writer = csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(R/'part1.json',dict(rows=rows,gate=record,passed=record['passed'],finished=f.now()))


if __name__=='__main__':
    run()
