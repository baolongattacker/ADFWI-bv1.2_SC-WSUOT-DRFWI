"""独立预检，无任何训练更新。B0 直接用胜出热步，其他目标在同一组合下只求导一次。"""
from eval_b import *

def preflight(gpu):
    """以所选硬件参数核对 A 的 plain 平滑梯度，保存完整标定值。"""
    report=read_json(PROBE)
    require(report['passed'],'尚未选型')
    bind(report['devices'][gpu]['uuid'])
    b=data25()
    pair=report['selected_pair']
    checks={}
    if gpu==0:
        checks['B0_B1']=dict(relative_l2=report['B0_relative_A'],source='hot B0',reference=REF[0])
    for i in ([4,5] if gpu==0 else [2]):
        print(now(),'checking',ARMS[i])
        exp=Experiment(i,pair,b)
        baseline=reset_peak()
        before,raw,smooth=exp.backward()
        rel=parity(i,smooth)
        key='B2_B3' if i==2 else f'B{i}'
        checks[key]=dict(relative_l2=rel,reference=REF[i],loss=before,**peak(baseline),**exp.cache(),
                         bands=exp.cfg.get('actual_bands'),weights=exp.cfg.get('weights'))
        print(now(),key,rel)
        del exp
        release_cuda_cache()
    save_json(R/f'checks_gpu{gpu}.json',checks)
    if gpu==1 and not (R/'initial.json').exists():
        del b
        initial_eval()

if __name__=='__main__':
    preflight(int(sys.argv[1]))
