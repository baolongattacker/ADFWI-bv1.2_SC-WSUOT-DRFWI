"""六组收齐后只读汇总。模型指标取细网沉积域，所有差值按后组减前组。"""
import csv
from eval_b import *

CONTRASTS={'B1-B0':(1,0),'B3-B2':(3,2),'B2-B0':(2,0),'B3-B1':(3,1),
           'B4-B3':(4,3),'B3-B5':(3,5),'B4-B5':(4,5)}
FIT=[(band,subset,stat) for band in BANDS for subset in ['all12','left4'] for stat in ['relative_l2','ws_duot']]

def write_table(name,rows):
    """以记录键的并集为表头，原子保存表格。"""
    path=R/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def series(i):
    """校验完整的 20 个接受步及结果文件，返回轨迹与留出表。"""
    root=RUNS/ARMS[i]
    require(read_json(root/'state.json')['status']=='completed',ARMS[i]+' 未完成')
    ev=read_json(root/'stage_b_eval.json')
    require(all(sha256(root/f)==h for f,h in ev['hashes'].items()),'轨迹或模型指纹变化')
    rows=[json.loads(line) for line in (root/'trajectory.jsonl').read_text().splitlines()]
    require([r['update'] for r in rows]==list(range(1,21)) and
            all(r['cache_evictions']==0 for r in rows),'接受步或缓存异常')
    init=dict(ev['initial']['metrics'],update=0,path_rms=0.,path_rms_25m=0.,net_rms_25m=0.,
              loss_after=rows[0]['loss_before'])
    return [init]+rows,ev['holdout']

def align(traj,common):
    """沿细网累计步长在相邻接受节点间插值标量，不插值速度场或构造留出指标。"""
    x=np.array([r['path_rms'] for r in traj])
    require(np.all(np.diff(x)>0) and x[0]<=common<=x[-1],'路径节点不合法')
    j=int(np.searchsorted(x,common))
    f=float((common-x[j-1])/(x[j]-x[j-1]))
    a,b=flat(traj[j-1]),flat(traj[j])
    out={k:a[k]+f*(b[k]-a[k]) for k in a}
    out.update(path_rms=common,update=j-1+f,lower_step=j-1,upper_step=j,alpha=f)
    return out

def model_gates(model,base,b0):
    """给定同一路径口径的模型、初模和 B0，返回绝对变化与门禁 1 至 3。"""
    out={'delta_'+k:model[k]-base[k] for k in base}
    bias_drop=1-abs(model['bias_left_overburden'])/abs(base['bias_left_overburden'])
    out.update(abs_bias_drop_fraction=bias_drop,gate1=model['left_overburden']<364.32 and bias_drop>=.05,
               gate2=model['gt400']<397.54 and model['gt800']<333.17 and
                     model['gt400']<base['gt400'] and model['gt800']<base['gt800'])
    for key in RISKS:
        delta=out['delta_'+key]
        d0=b0[key]-base[key]
        out['B0_delta_'+key]=d0
        out['signed_ratio_'+key]=delta/d0 if d0!=0 else None
        out['increase_'+key]=max(delta,0.)
        out['B0_increase_'+key]=max(d0,0.)
        out['increase_ratio_'+key]=max(delta,0.)/d0 if d0>0 else None
        out['vs_B0_'+key]=model[key]-b0[key]
    out['limit_left']=.5*out['B0_increase_deep_left']
    out['limit_right']=max(10.,.5*out['B0_increase_deep_right'])
    out['gate3']=(out['increase_deep_left']<=out['limit_left'] and
                  out['increase_deep_right']<=out['limit_right'] and
                  model['deep']<=b0['deep'] and model['left_salt2']<=b0['left_salt2'])
    return out

def fit_gates(traj,hold,init):
    """门禁 4 保守要求训练损失逐步不升且终值下降、三频距的两种留出指标全改善。"""
    steps=traj[1:]
    ratios=[r['loss_after']/r['loss_before'] for r in steps]
    fit=dict(loss_initial=steps[0]['loss_before'],loss_final=steps[-1]['loss_after'],
             loss_rises=sum(q>1 for q in ratios),max_loss_ratio=max(ratios),
             retries=sum(r['retries'] for r in steps),peak_fraction=max(r['peak_fraction'] for r in steps),
             step_seconds_mean=float(np.mean([r['step_seconds'] for r in steps])),
             strict_decrease_count=sum(q<1 for q in ratios),guard_pass=all(q<1.25 for q in ratios))
    checks=[]
    for band,subset,stat in FIT:
        key=band+'_'+subset+'_'+stat
        v0=init[band][subset][stat]
        v=hold[band][subset][stat]
        fit[key]=v
        fit['initial_'+key]=v0
        fit['delta_'+key]=v-v0
        fit['relative_change_'+key]=v/v0-1
        checks.append(v<v0)
    fit['loss_declined']=fit['loss_final']<fit['loss_initial']
    fit['holdout_improved']=all(checks)
    fit['gate4']=fit['loss_declined'] and fit['loss_rises']==0 and all(checks)
    return fit

def attribution(rows,keys,scale):
    """主效应、配对差及交互作用。RMSE 差值为负表示后组改善。"""
    records=[]
    for label,(i,j) in CONTRASTS.items():
        records.append(dict(scale=scale,contrast=label,**{k:rows[i][k]-rows[j][k] for k in keys}))
    for label,coefs in [('SD_minus_Adam',[-.5,.5,-.5,.5]),('isqrt_minus_orig',[-.5,-.5,.5,.5]),
                        ('interaction',[1,-1,-1,1])]:
        records.append(dict(scale=scale,contrast=label,
                            **{k:sum(c*rows[i][k] for i,c in enumerate(coefs)) for k in keys}))
    return records

def summarize():
    """从六组实测结果生成两种对照表、四门判定、旧调度附表与绘图。"""
    init=read_json(R/'initial.json')
    base=flat(init['metrics'])
    paths,holds=zip(*(series(i) for i in range(6)))
    common=min(t[-1]['path_rms'] for t in paths)
    final=[dict(arm=ARMS[i],scale='step20',update=20,path_rms=t[-1]['path_rms'],
                path_rms_25m=t[-1]['path_rms_25m'],net_rms_25m=t[-1]['net_rms_25m'],**flat(t[-1]))
           for i,t in enumerate(paths)]
    aligned=[dict(arm=ARMS[i],scale='equal_path',**align(t,common)) for i,t in enumerate(paths)]
    for i,t in enumerate(paths):
        final[i].update(model_gates(final[i],base,final[0]))
        final[i].update(fit_gates(t,holds[i],init['holdout']))
        final[i]['all_pass']=all(final[i][f'gate{k}'] for k in range(1,5))
        aligned[i].update(model_gates(aligned[i],base,aligned[0]))
        # 同路径只有模型曲线，留出只存在于初始及实际第 20 步。
        aligned[i]['gate4']=None
        for k in ['gt800','left_overburden',*RISKS]:
            seq=np.array([flat(r)[k] for r in t])
            final[i]['improving_steps_'+k]=int(np.sum(np.diff(seq)<0))
            final[i]['best_step_'+k]=int(seq.argmin())
            final[i]['max_increase_'+k]=float(seq.max()-seq[0])
            final[i]['last5_delta_'+k]=float(seq[-1]-seq[-6])
    comparisons=attribution(final,list(base)+['_'.join(k) for k in FIT],'step20')+attribution(aligned,list(base),'equal_path')
    old=[json.loads(line) for line in (S/'runs/s0_ws_v2_strip/trajectory.jsonl').read_text().splitlines()[:21]]
    appendix=[dict(schedule='old_60',update=r['update'],path_rms=r['path_rms'],gt400=r['long_rmse'],
                   gt800=r['dct']['>800'],left_overburden=r['left_depth']['overburden_0p45_2p0']['rmse'],
                   **{k:v['rmse'] for k,v in r['regions'].items()}) for r in old]
    write_table('stage_b_summary.csv',final+aligned)
    write_table('attribution.csv',comparisons)
    write_table('equal_path.csv',aligned)
    write_table('old_schedule_reference.csv',appendix)
    from plots_b import figures
    figures(paths,final,aligned,comparisons,init,common)
    save_json(R/'stage_b_summary.json',dict(initial=init,step20=final,common_path_rms=common,
              equal_path=aligned,attribution=comparisons,previous_schedule_reference=appendix,
              preflight=read_json(R/'preflight.json'),finished=now(),
              definitions=dict(path_rms='12.5 m sediment cumulative RMS; scalar linear interpolation',
                  gate1='RMSE <364.32 and absolute bias reduced by at least 5%',
                  gate2='>400 and >800 below 397.54 and 333.17 m/s and initial values',
                  gate3='positive increases left <= 0.5 B0, right <= max(0.5 B0,10); deep and left_salt2 <= B0',
                  gate4='no within-step loss rise, net loss decrease and all 12 holdout comparisons improve; step 20 only',
                  ratios='null for zero denominator; signed and positive-increase ratios reported separately',
                  caution='A plateau in left RMSE alone cannot establish cycle skipping.')))
    print(now(),'completed',[(r['arm'],r['all_pass']) for r in final])

if __name__=='__main__':
    summarize()
