"""只读陈列 S2 与 V2 速度，并在 FP64 下投影冻结梯度。"""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.fft import dctn
from numpy.linalg import norm
D=Path(__file__).resolve().parent
S=D.parent
sys.path[:0]=[str(S),str(S.parents[1]),str(S.parents[3])]
from workflow.evaluate import paper_masks
from workflow.data_io import sha256, read_json, save_json
from prepare_formal_configs import NAMES, DCT

def table(name,rows):
    """同一组记录以 JSON、CSV 两种格式输出，单位见列名及报告。"""
    save_json(D/(name+'.json'),rows)
    with (D/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def rms(a):
    """向量 RMS，与输入单位相同。"""
    return float(np.sqrt(np.mean(a*a)))

def cos(a,b):
    """同域非零数组的方向余弦，无量纲。"""
    return float(np.sum(a*b)/(norm(a)*norm(b)))

v4=S.parent/'a100_multiscale_v4_dw/frozen'
manifest=read_json(v4/'manifest.json')
path=v4/'models_and_geometry.npz'
assert sha256(path)==manifest['artifacts'][path.name]
v=np.load(path)
f=np.load(S/'frozen_56shot'/path.name)
np.testing.assert_array_equal(v['vp_true'],f['vp_true'])
np.testing.assert_array_equal(v['init_linear_fine'],f['vp_start'])
init=f['vp_start'].astype('d')
truth=f['vp_true'].astype('d')
x,z=v['x_m'],v['z_m']
X,Z=np.meshgrid(x,z)
sed=Z>=462.5
np.testing.assert_array_equal(~sed,v['water'].astype(bool))
masks=paper_masks(x,z,sed)
masks.pop('deep_corners')
masks.update({'462-2500':sed&(Z<2500),'2500-2750':Z>=2500,'1000-2000':(Z>=1000)&(Z<2000),
              '2000-2500':(Z>=2000)&(Z<2500)})
layers={'462-1000':sed&(Z<1000),'1000-1500':(Z>=1000)&(Z<1500),'1500-2000':(Z>=1500)&(Z<2000),
        '2000-2500':masks['2000-2500'],'2500-2750':masks['2500-2750']}
np.testing.assert_array_equal(sum(layers.values()),sed)
hot=(Z>=2500)&(truth>=4000)
regions={'full':np.ones_like(sed),'sediment':sed,**layers,'1000-2000':masks['1000-2000'],
         'right_fast':hot&(X>3750),'deep_right_fast':hot&(X>6000),'bottom_fast':hot,
         'deep_left':masks['deep_left'],'deep_right':masks['deep_right']}
models={'start':init}
hashes={'V4':sha256(path),'S2':sha256(S/'frozen_56shot'/path.name)}
for key,name in manifest['config']['arm_sources'].items():
    if name in ['ws_rho040','ws_hybrid_2d']:
        models[name]=v[key].astype('d')
assert len(models)==3
folders={i:S/'runs'/NAMES[i] for i in (1,3,5)}
for i,folder in folders.items():
    ev=read_json(folder/'formal_eval.json')
    assert ev['controls_sha256']==sha256(S/'controls.json')
    for item in ev['stages']:
        step=item['update']
        if step==200 or (step==80 and i==5):
            continue
        label=f'F{i}_{step}'
        p=folder/'artifacts/stage_models'/(item['stage']+'.npz')
        hashes[label]=sha256(p)
        assert hashes[label]==item['model_sha256']
        with np.load(p) as a:
            np.testing.assert_array_equal(a['x'],x)
            np.testing.assert_array_equal(a['z'],z)
            models[label]=a['vp'].astype('d')
        np.testing.assert_allclose(rms((models[label]-truth)[sed]),item['model_error']['regions']['sediment']['rmse_m_s'],rtol=1e-10)
C=[]
for name,model in models.items():
    if name.endswith('_80'):
        continue
    np.testing.assert_array_equal(model[~sed],init[~sed])
    for region,mask in regions.items():
        delta=(model-init)[mask]
        err=(model-truth)[mask]
        C.append(dict(model=name,region=region,nodes=int(mask.sum()),net_rms_m_s=rms(delta),
                      rmse_m_s=rms(err),bias_m_s=float(err.mean()),mean_m_s=float(model[mask].mean()),
                      true_mean_m_s=float(truth[mask].mean()),net_cosine=cos(delta,(truth-init)[mask]) if norm(delta) else None))
table('C_models',C)
save_json(D/'model_hashes.json',hashes)
if '--models' in sys.argv:
    sys.exit()

# 波数分箱复现 paper_model_metrics，直流归于 >800 m。
nz,nx=init[37:].shape
radial=np.hypot(np.arange(nz)[:,None]/(2*nz*np.diff(z)[0]),np.arange(nx)[None,:]/(2*nx*np.diff(x)[0]))
edges=[0,1/800,1/400,1/200,1/100,1/50,np.inf]
bands={k:(radial>=l)&(radial<h) for k,l,h in zip(DCT,edges,edges[1:])}

def split(a):
    """返回 [z,x] 数组的区域及六段沉积层 DCT-II 系数，正交变换保持能量。"""
    c=dctn(a[37:],type=2,norm='ortho')
    p={k:c[m] for k,m in bands.items()}
    np.testing.assert_allclose(sum(norm(v)**2 for v in p.values()),norm(a[sed])**2,rtol=1e-12)
    return {**{k:a[m] for k,m in masks.items()},**p}

qc={}
def load(label,key):
    """校验独立反传记录并返回损失元数据及 [raw/smooth,z,x] 梯度。"""
    base=f'{label}_{key}'
    r=read_json(D/(base+'.json'))
    p=D/(base+'.npz')
    assert sha256(p)==r['gradient_sha256'] and r['model_sha256']==hashes.get(label,hashes['S2'])
    np.testing.assert_array_equal(r['train_indices'],f['train_indices'])
    with np.load(p) as a:
        g=np.stack([a['raw'],a['smooth']]).astype('d')
    assert np.isfinite(g).all() and not np.any(g[1,:37])
    return r,g

def compare(label,loss,g):
    """将单项或通道重组结果与正式下一步的更新前损失、平滑范数和首步快照对齐。"""
    arm,step=label.split('_')
    folder=folders[int(arm[1])]
    row=json.loads((folder/'report/metrics.jsonl').read_text().splitlines()[int(step)])
    assert row['update']==int(step)+1
    diffs=dict(loss_rel=abs(loss/row['objective_before_update']-1),
               smooth_norm_rel=abs(norm(g[1][sed])/next(iter(row['gradient_l2'].values()))-1))
    if step=='0':
        p=folder/'artifacts/gradient_snapshot.npz'
        assert sha256(p)==row['gradient_snapshot_sha256']
        with np.load(p) as a:
            np.testing.assert_array_equal(a['vp_before'],init)
            snap=a['gradient_vp'].astype('d')
            diffs['raw_vector_rel']=norm(snap-g[0])/norm(snap)
    qc[label]=diffs

def project(rows,label,model,kind,g,loss,weights,channels=None):
    """以当前剩余真值扰动为靶，输出各区域和波段下降方向余弦、梯度范数及有符号内积。"""
    target=split(truth-model)
    for j,mode in enumerate(['raw','smooth']):
        parts=split(-g[j])
        for region,a in parts.items():
            b=target[region]
            share=None
            if channels is not None:
                share=norm(a)/sum(channels[mode,region])
            rows.append(dict(state=label,method=kind,gradient=mode,domain='DCT_m' if region in bands else 'region',
                             region=region,loss=loss,grad_norm=norm(a),norm_share=share,
                             cos_down=cos(a,b),dot_down=float(np.sum(a*b)),weights=json.dumps(list(weights))))

A,offsets=[],[]
for i in (1,3,5):
    label=f'F{i}_140'
    model=models[label]
    l,l2=load(label,'l2_peak')
    compare(label,l['loss'],l2)
    project(A,label,model,'l2_peak',l2,l['loss'],[1,0,0])
    if i==1:
        continue
    w,ws=load(label,'ws_duot_v2')
    d,default=load(label,'ws_duot_default')
    project(A,label,model,'ws_duot_v2',ws,w['loss'],[0,1,0])
    project(A,label,model,'ws_duot_default',default,d['loss'],[0,0,1])
    # 固定起点沉积层原始梯度标度，合成梯度及对应的固定权重目标。
    ratio=norm(l2[0][sed])/norm(ws[0][sed])
    for alpha in (.25,.5,1.):
        scale=alpha*ratio
        project(A,label,model,f'hybrid_{alpha}',l2+scale*ws,l['loss']+scale*w['loss'],[1,scale,0])
    if i==3:
        deep=masks['deep_left']
        target=(truth-model)[deep]
        parts={k:load(label,k) for k in ('near','middle','far')}
        assert sum(r['trace_count'] for r,g in parts.values())==l['trace_count']
        qc['offsets']={'loss_rel':abs(sum(r['loss'] for r,g in parts.values())/l['loss']-1)}
        for j,mode in enumerate(['raw','smooth']):
            whole=-l2[j][deep]
            qc['offsets'][mode+'_rel']=norm(sum(g[j] for r,g in parts.values())-l2[j])/norm(l2[j])
            for key,(r,g) in dict(parts,all=(l,l2)).items():
                a=-g[j][deep]
                dot=float(np.dot(a,target))
                offsets.append(dict(bin=key,gradient=mode,traces=r['trace_count'],loss=r['loss'],
                                    grad_norm=norm(a),cos_down=cos(a,target),dot_down=dot,
                                    cos_contribution=dot/(norm(whole)*norm(target))))
table('A_direction',A)
table('A_offsets',offsets)
save_json(D/'qc_A.json',qc)
if '--A' in sys.argv:
    sys.exit()

B=[]
for i in (1,3):
    for step in (0,80):
        label=f'F{i}_{step}'
        model=init if step==0 else models[label]
        keys=['3.0','5.0','7.5']
        data=[load(label,k) for k in keys]
        rho=np.array([r['ws_params']['bands'][0]['rho'] for r,g in data])
        np.testing.assert_allclose(rho,[.56,.2016,.0896],rtol=1e-12)
        losses=np.array([r['loss'] for r,g in data])
        gs=np.stack([g for r,g in data])
        norms={}
        for g in gs:
            for j,mode in enumerate(('raw','smooth')):
                for region,a in split(g[j]).items():
                    norms.setdefault((mode,region),[]).append(norm(a))
        for k,g,loss,weight in zip(keys,gs,losses,np.eye(3)):
            project(B,label,model,k,g,loss,weight,norms)
        schemes={'mean':np.ones(3)/3}
        if i==3:
            schemes.update(inv_rho=1/rho,unit_norm=1/np.array(norms['raw','sediment']))
        for kind,weight in schemes.items():
            mix=np.einsum('i,ijkl->jkl',weight,gs)
            value=float(weight@losses)
            if kind=='mean':
                compare(label,value,mix)
            project(B,label,model,kind,mix,value,weight)
table('B_channels',B)
save_json(D/'qc.json',qc)
print(qc)
