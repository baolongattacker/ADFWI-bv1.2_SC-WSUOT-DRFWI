"""GPU 0 固定初模缓存探测。热反传和实际首步试探共用训练实现。"""
from common_b import *

def measure(pair,b):
    """冷启动填满观测缓存，热步实测全部训练炮和护栏前向，返回统计及两种梯度。"""
    outside=reset_peak()
    exp=Experiment(0,pair,b)
    start=time.perf_counter()
    cold,_,_=exp.backward()
    cold_mem=peak(outside)
    cold_s=time.perf_counter()-start
    print(now(),pair,'cold',cold_s,cold_mem,exp.cache())
    outside=max(outside,reset_peak())
    start=time.perf_counter()
    before,raw,smooth=exp.backward()
    torch.cuda.synchronize()
    mid=time.perf_counter()
    _,gate=exp.first(before,R/f'probe_{pair[0]}_{pair[1]}')
    hot_mem=peak(outside)
    end=time.perf_counter()
    row=dict(cold_s=cold_s,cold_loss=cold,cold_memory=cold_mem,hot_memory=hot_mem,gate=gate,
             hot_backward_s=mid-start,guard_s=end-mid,total_s=end-start,
             peak_fraction=max(cold_mem['peak_fraction'],hot_mem['peak_fraction']),
             peak_mem=max(cold_mem['peak_mem'],hot_mem['peak_mem']),**exp.cache())
    return row,raw,smooth

def main():
    """检查冻结归档和 A10，按固定三个组合选型，不修改历史输出。"""
    require(not PROBE.exists(),'已有探测文件')
    devices=cards()
    print(now(),devices,'checking all frozen SHA-256')
    hashes=verify()
    bind(devices[0]['uuid'])
    b=data25()
    files=[D/'common_b.py',Path(__file__),CFGFILE,DR/'workflow/engine.py',DR/'workflow/model_loss.py',
           ROOT/'ADFWI/fwi/misfit/ws_duot.py',ROOT/'ADFWI/propagator/acoustic_deepwave.py']
    report=dict(devices=devices,hashes=hashes,code={str(p):sha256(p) for p in files},started=now(),
                git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),seed=1234,
                versions={k:version(k) for k in ['numpy','torch','deepwave','scipy','matplotlib']},
                python=sys.executable,tf32=False,allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],
                candidates=[],passed=False,selected_pair=None)
    save_json(PROBE,report)
    ref=None
    best=None
    for pair in [[12,8],[4,1],[3,1]]:
        row=dict(pair=pair,eligible=False,oom=False)
        print(now(),'probe',pair)
        try:
            m,raw,smooth=measure(pair,b)
            row.update(m)
            if pair==[12,8]:
                ref=raw
            err=relative(raw,ref) if ref is not None else None
            row.update(relative_raw_l2=err,relative_A=parity(0,smooth))
            row['eligible']=err is not None and err<=1e-4 and m['peak_fraction']<=.8 and m['cache_hits']>0 and m['cache_evictions']==0
            if row['eligible'] and (best is None or m['total_s']<best['total_s']):
                best=row
        except torch.cuda.OutOfMemoryError as exc:
            row.update(oom=True,error=str(exc))
        finally:
            release_cuda_cache()
        report['candidates'].append(row)
        save_json(PROBE,report)
        print(now(),row)
    require(best is not None,'无合格组合')
    report.update(passed=True,selected_pair=best['pair'],finished=now(),B0_relative_A=best['relative_A'])
    save_json(PROBE,report)
    print(now(),'selected',best['pair'])

if __name__=='__main__':
    main()
