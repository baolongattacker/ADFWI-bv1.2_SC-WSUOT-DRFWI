"""仅 GPU 0，逐候选预热一批，然后计时全部 72 炮，无模型更新。"""
from diagnostic import *
import deepwave

def probe():
    """在 titan 选取满足吞吐、总显存与沉积层梯度门限的实测组合。"""
    start=time.time()
    cards=hardware()
    bind(cards[0]['uuid'])
    b=bundle()
    audit={'examples/DR-FWI/workflow/model_loss.py':'235-282 case rho, auto_update_rho=False',
           'ADFWI/propagator/acoustic_propagator.py':'228-231 model.rho',
           'ADFWI/propagator/acoustic_deepwave.py':'492,502-505,553-560 rho_t -> deepwave.acoustic',
           str(Path(deepwave.__file__).parent/'acoustic.py'):'230-253 K=rho*v**2, staggered buoyancy',
           'ADFWI/fwi/misfit/ws_duot.py':'121-124,333-337 epsilon independent of rho_ref, sigma_f=f/4'}
    paths=[ROOT/p for p in audit]+[CFG_PATH,D/'diagnostic.py',Path(__file__)]
    report=dict(started=now(),start_epoch=start,pid=os.getpid(),cards=cards,seed=1234,tf32=False,
                cache_observed=False,allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],python=sys.executable,
                versions={k:version(k) for k in ['torch','deepwave','numpy','scipy','matplotlib']},
                git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                source_sha256={str(p):sha256(p) for p in paths},source_audit=audit,
                fingerprints=dict(b['fingerprints'],qc=sha256(FROZEN/'qc_report.json')),
                mask_count=int(b['mask'].sum()),train=TRAIN,holdout=HOLD,peak_limit=.82,grad_limit=1e-4,
                candidates=[],selected_pair=None,passed=False)
    path=RESULTS/'probe_a10_report.json'
    save_json(path,report)
    print(now(),'verified',cards,b['fingerprints'],params())
    reference=None
    best=None
    for pair in [(12,12),(12,8),(6,4),(2,1)]:
        row=dict(pair=pair,oom=False,eligible=False)
        report['candidates'].append(row)
        try:
            warm,_=step(b,pair,'warmup',warmup=True)
            clean()
            row['warmup']=warm
            hot,arrays=step(b,pair,'A0_ws')
            g=arrays['g_raw'][WATER:].astype(float)
            if pair==(12,12):
                reference=g
            err=float(np.linalg.norm(g-reference)/np.linalg.norm(reference)) if reference is not None else None
            peak=max(warm['peak_fraction'],hot['peak_fraction'])
            row.update(hot=hot,hot_seconds=hot['seconds'],peak=peak,gradient_relative_l2=err,
                       eligible=peak<=.82 and err is not None and err<=1e-4)
            if row['eligible'] and (best is None or hot['seconds']<best[0]['seconds']):
                best=hot,arrays
        except torch.cuda.OutOfMemoryError as exc:
            row.update(oom=True,error=str(exc))
        finally:
            clean()
        print(now(),pair,{k:v for k,v in row.items() if k not in ('hot','warmup')})
        save_json(path,report)
    if best:
        publish(*best)
        report.update(passed=True,selected_pair=best[0]['pair'])
    report.update(finished=now(),seconds=time.time()-start)
    save_json(path,report)
    require(best is not None,'无候选通过，禁止入队')
    print(now(),'SELECTED',report['selected_pair'])

if __name__=='__main__':
    probe()
