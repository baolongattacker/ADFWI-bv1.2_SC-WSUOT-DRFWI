"""沿用 Stage 0 细网评价；所有留出指标按有效炮道合并。"""
from common_b import *
from stage0_metrics import inputs_12p5m,refine,measure,measure_left_depth
from stage0_common import base_12p5m_overnight,SAFE_WS_EVAL,WS_V2_4P5
from workflow.evaluate import holdout_fields
from workflow.model_loss import _build_ws_misfit

BANDS=['band_4p5_off6km','band_4p5_off11km','band_8p5']
RISKS=['deep','deep_left','deep_right','left_salt2']
FIELDS=['sediment','core','left_overburden','left_mid','deep','deep_left','deep_center','deep_right',
        'left_salt2','gt400','gt800','bias_left_overburden']

def metrics(vp,truth,initial):
    """12.5 m 节点速度输入，返回 m/s 区域、深度和波长 RMSE 及有符号偏差。"""
    rec=measure(vp,truth,initial)
    ld=measure_left_depth(vp,truth)
    reg=rec['regions']
    reg['left_overburden']=ld['overburden_0p45_2p0']
    reg['left_mid']=ld['mid_2p0_2p5']
    # x < 3000 m，2850 <= z < 3250 m。保持与阶段 A 的盐层口径一致。
    err=vp[228:260,:240].astype(float)-truth[228:260,:240]
    reg['left_salt2']=dict(n=err.size,rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()))
    # 正交 DCT-II 只有含 DC 的最长波段对沉积域均值有贡献。
    rec['dct_bias']={k:reg['sediment']['bias'] if k=='>800' else 0. for k in rec['dct']}
    rec['left_depth']=ld
    return rec

def flat(rec):
    """从细网记录提取可直接比较的物理量，包含所有区域及分波段。"""
    result={k:v['rmse'] for k,v in rec['regions'].items()}
    result.update({'bias_'+k:v['bias'] for k,v in rec['regions'].items()})
    result.update(gt400=rec['long_rmse'],gt800=rec['dct']['>800'],net_rms=rec['net_rms'])
    result.update({'dct_'+k:v for k,v in rec['dct'].items()})
    for group,layers in [('depth',rec['depth']),('left',rec['left_depth']['layers'])]:
        for k,v in layers.items():
            for stat in ['rmse','bias']:
                result[f'{group}_{k}_{stat}']=v[stat]
    return result

@torch.no_grad()
def evaluate_band(key,vp):
    """在冻结的 12 个留出炮上计算统一 L2 比及 WS 总和，另报左 4 炮及逐炮值。"""
    fine=key=='band_8p5'
    cfg=base_12p5m_overnight() if fine else BASE
    hz=[2.5,8.5] if fine else [1.5,4.5]
    stage=dict(file=key,band_hz=hz)
    b=load_data(cfg,stage=stage)
    np.testing.assert_array_equal(b['holdout_ids']-1,HOLD)
    np.testing.assert_array_equal(b['ids']-1,TRAIN)
    require(b['obs_preprocessed'] and b['holdout_obs'] is not None,'禁止重建观测')
    ref,predict=holdout_fields(cfg,b,DEV,stage=stage)
    pred=predict(vp)
    mask=b['holdout_mask']
    opts=SAFE_WS_EVAL if fine else WS_V2_4P5
    params=resolve_ws_params(b['dt_s'],len(b['pulse']),hz,opts)
    ws=_build_ws_misfit(b['dt_s'],len(b['pulse']),hz,torch.as_tensor(mask,device=DEV),opts)
    scores=[]
    for ix in np.arange(12).reshape(-1,2):
        val=ws.trace_losses(torch.as_tensor(pred[ix],device=DEV),torch.as_tensor(ref[ix],device=DEV),shot_index=ix)
        scores.extend(val.double().sum(1).cpu().tolist())
    den=np.array([np.sum(o.astype(float)**2) for o in ref])
    num=np.array([np.sum((s.astype(float)-o)**2) for s,o in zip(pred,ref)])
    require(np.all(den>0) and np.isfinite(scores).all() and np.isfinite(num).all(),'留出记录无效')
    report=dict(params=params,per_shot=[dict(index_0based=s,valid=int(mask[j].sum()),
                 x_m=float(b['holdout']['source_x'][j]*b['holdout']['dx_m']),residual_energy=float(num[j]),
                 obs_energy=float(den[j]),relative_l2=float(np.sqrt(num[j]/den[j])),ws_duot=scores[j])
                 for j,s in enumerate(HOLD)])
    for subset,n in [('all12',12),('left4',4)]:
        report[subset]=dict(relative_l2=float(np.sqrt(num[:n].sum()/den[:n].sum())),ws_duot=sum(scores[:n]))
    return report

def holdout(coarse,fine):
    """给定两网速度，只做三套留出评测，不求任何验证梯度。"""
    result={}
    for key in BANDS:
        print(now(),'holdout',key)
        result[key]=evaluate_band(key,fine if key=='band_8p5' else coarse)
        release_cuda_cache()
    return result

def initial_eval():
    """六组共用一次初模评测，核对细网指标和历史 8.5 Hz 参考。"""
    truth,start,bounds=inputs_12p5m()
    with np.load(F25/'models_and_geometry.npz') as data:
        coarse=data['vp_start']
    np.testing.assert_array_equal(coarse,start[::2,::2])
    init=metrics(start,truth,start)
    with (S/'runs/s0_ws_v2_strip/trajectory.jsonl').open() as f:
        old=json.loads(next(f))
    for k in ['net_rms','long_rmse']:
        require(abs(init[k]-old[k])<1e-8,'初始指标口径不符')
    h=holdout(coarse,start)
    ref=read_json(S/'results/initial_holdout_12p5m.json')['holdout']['band_8p5']
    diff={k:h['band_8p5']['all12'][k]-ref[k] for k in ['relative_l2','ws_duot']}
    save_json(R/'initial.json',dict(metrics=init,holdout=h,delta_vs_previous_8p5=diff))
