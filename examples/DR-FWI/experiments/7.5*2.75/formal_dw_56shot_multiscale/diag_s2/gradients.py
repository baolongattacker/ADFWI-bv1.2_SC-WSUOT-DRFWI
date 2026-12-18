"""S2 冻结状态单次物理反传。按设备分配独立目标，不构造优化器。"""
import sys
import time
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from formal_common import HERE, UUIDS, HOLD, bind, environment, verify_bundle, now
gpu = int(sys.argv[1])
torch = bind(UUIDS[gpu])
from prepare_formal_configs import NAMES, SAFE, PER, sources, resolve_stages, load_config
from workflow import model_loss as ml
from workflow.data_io import load_data, sha256, read_json, save_json, checked_vp, read_checkpoint, require

ctrl = read_json(HERE/'controls.json')
env = environment()
require(ctrl['passed'] and ctrl['selected']==[12,16] and ctrl['sources']==sources()
        and ctrl['bundle']==verify_bundle() and ctrl['environment']['packages']==env['packages'],'正式输入漂移')
env.update(uuid=UUIDS[gpu], controls_sha256=sha256(HERE/'controls.json'), script_sha256=sha256(__file__),
           batch_size=12,checkpoint_segments=16)
save_json(D/f'env{gpu}.json',env)
v2 = dict(PER,frequencies=[3.5,6.5,10.])
A = ['l2_peak','ws_duot_v2','ws_duot_default']
B = [3.,5.,7.5]
jobs = [
    [(3,140,A+['near','middle','far']),(1,140,A[:1]),(1,0,B),(1,80,B[:1])],
    [(5,140,A),(3,0,B),(3,80,B),(1,80,B[1:])]
]

def measure(cfg,b,stage,vp,key,label,model_sha):
    """在固定 Vp[z,x] (m/s) 上返回各目标原始、平滑物理梯度及全炮标量，写入独立文件。"""
    start=time.perf_counter()
    off=b['offsets']
    bins={'near':off<1500,'middle':(off>=1500)&(off<=3500),'far':off>3500}
    active=b['mask'] & bins[key] if key in bins else b['mask']
    s=stage.copy()
    if key in ('ws_duot_v2','ws_duot_default'):
        s.update(loss_type='ws_duot',ws_config=v2 if key=='ws_duot_v2' else SAFE)
    elif isinstance(key,float):
        require(s['ws_config']==PER,'通道标定漂移')
        s.update(ws_config=dict(PER,frequencies=[key]))
    params=ml.resolve_ws_params(.001,5501,s['band_hz'],s['ws_config']) if s['ws_config'] else None
    prop,network,loss=ml.build_stage(cfg,dict(b,mask=active),vp,'cuda:0',stage=s)
    raw=torch.zeros(vp.shape,device='cuda:0')
    obs=torch.as_tensor(b['obs'],device='cuda:0')
    # 复用正式微批传播和 dJ/dVp 钩子，平滑前保留未经水层裁切的物理梯度。
    total=ml.objective(prop,loss,obs,cfg['training'],backward=True,gradient_vp=raw,
                       network=network,water_rows=b['water_rows'],grad_sigma_zx=s['grad_sigma_zx'])
    smooth=ml.smooth_sediment_gradient(raw,b['water_rows'],s['grad_sigma_zx'])
    require(bool(torch.isfinite(raw).all() and torch.isfinite(smooth).all()) and
            len(loss.components)==4 and prop.last_run_info.step_ratio==1,'物理梯度或分段异常')
    name=f'{label}_{key}'
    dest=D/(name+'.npz')
    require(not dest.exists(), '保留已有梯度')
    np.savez(dest,raw=raw.cpu().numpy(),smooth=smooth.cpu().numpy())
    row=dict(name=name,device=gpu,model_sha256=model_sha,gradient_sha256=sha256(dest),
             config=s,ws_params=params,loss=total,trace_count=int(active.sum()),
             train_indices=(b['ids']-1).tolist(),sinkhorn=loss.sinkhorn,
             batch_losses=loss.components,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
             seconds=time.perf_counter()-start,finished=now())
    save_json(D/(name+'.json'),row)
    print(now(),name,total,row['seconds'],flush=True)

def group(arm,step,keys):
    """核对组别、步数及模型指纹，按指定目标各做一次 48 炮反传。"""
    name=NAMES[arm]
    folder=HERE/'runs'/name
    path=HERE/'configs'/(name+'.yaml')
    require(sha256(path)==ctrl['configs'][name]==sha256(folder/'config.yaml'),'配置漂移')
    cfg=load_config(path,training=True)
    s=resolve_stages(cfg)[{0:0,80:1,140:2}[step]]
    b=load_data(cfg,stage=s)
    require(b['obs'].shape==(48,5501,151) and b['water_rows']==37 and b['mask'].all()
            and b['obs_preprocessed'] and (b['holdout_ids']-1).tolist()==HOLD,'炮集或水层异常')
    vp=b['data']['start']
    digest=b['fingerprints']['models_and_geometry.npz']
    if step:
        item=next(q for q in read_json(folder/'formal_eval.json')['stages'] if q['update']==step)
        p=folder/'artifacts/stage_models'/(item['stage']+'.npz')
        digest=sha256(p)
        require(digest==item['model_sha256'],'阶段模型漂移')
        vp=checked_vp(read_checkpoint(p),b)
    for key in keys:
        label=f'F{arm}_{step}'
        path=D/f'{label}_{key}.json'
        if path.exists():
            previous=read_json(path)
            require(previous['model_sha256']==digest and previous['gradient_sha256']==sha256(path.with_suffix('.npz')),'已有文件不一致')
            continue
        measure(cfg,b,s,vp,key,label,digest)

for args in jobs[gpu]:
    group(*args)
print(now(),'done',gpu)
