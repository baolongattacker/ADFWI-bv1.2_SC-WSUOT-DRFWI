"""GPU 队列和按名独立执行入口。强制留出炮与训练集互斥。"""
from diagnostic import *

def single(ref,f,high=False):
    """按参考传输尺度、频率 Hz 和幅值下限返回唯一的任务名。"""
    return f'band_{int(1000*ref):03d}_{f:.1f}_'+('030' if high else '001')

def queues():
    """返回两张物理卡的静态任务列表。在线 A0_ws 复用胜出探测的完整热步。"""
    a,b={},{}
    for replay in ['self','frozen']:
        for kind,freq in [('l2',()),('ws',OLD)]:
            a[f'gate_{replay}_{kind}']=dict(freq=freq,replay=replay)
    a['A0_l2']=dict(freq=())
    a['A0_l2_early5s']=dict(freq=(),early=True)
    for queue,ref,group,fs in [(a,.035,'G2a',OLD),(b,.025,'G2d',NEW)]:
        for f in (*OLD,2.5,3.2):
            queue[single(ref,f)]=dict(freq=(f,),ref=ref)
        for f in fs:
            queue[single(ref,f,True)]=dict(freq=(f,),ref=ref,floor=.03)
        for floor in [.001,.03]:
            queue[f'{group}_{floor}_early5s']=dict(freq=fs,ref=ref,floor=floor,early=True)
    a['A6_rho_smooth_l2']=dict(freq=(),density=True)
    a['A6_rho_smooth_G2a']=dict(density=True)
    b['A4_inv_rho']=dict(mode='inv_rho')
    b['A6b']=dict(freq=(1.8,),rho=.667)
    b['A6d']=dict(freq=(1.8,),rho=.667,floor=.03)
    b['A6_rho_smooth_G2d030']=dict(freq=NEW,ref=.025,floor=.03,density=True)
    for shot in CHECK:
        cases={'l2':dict(freq=()),'G2a':{},'G2a030':dict(floor=.03),
               'G2d030':dict(freq=NEW,ref=.025,floor=.03)}
        for f in OLD:
            cases[str(f)]=dict(freq=(f,))
        for key,opt in cases.items():
            b[f'shot{shot}_{key}']=dict(shot=shot,**opt)
    require(not set(a)&set(b),'任务重名')
    return a,b

def worker(index,name):
    """在单个 UUID 上串行执行本队列或指定的一个任务，错误保留 traceback。"""
    probe=read_json(RESULTS/'probe_a10_report.json')
    require(probe['passed'],'探测未通过')
    bind(probe['cards'][str(index)]['uuid'])
    data=bundle()
    np.testing.assert_array_equal(data['holdout']['source_x'][[HOLD.index(s) for s in CHECK]]*25,
                                  [800,2200,13400])
    tasks=queues()[index]
    if name:
        tasks={name:tasks[name]}
    state=RESULTS/f'gpu{index}.json'
    status=dict(pid=os.getpid(),uuid=os.environ['CUDA_VISIBLE_DEVICES'],started=now(),completed=[],total=len(tasks))
    try:
        for key,options in tasks.items():
            status.update(current=key,status='running',time=now())
            save_json(state,status)
            print(now(),'BEGIN',key,options)
            require(not (CACHE/(key+'.json')).exists(),'完成项不可覆盖')
            rec,arrays=step(data,probe['selected_pair'],key,**options)
            clean()
            publish(rec,arrays)
            status['completed'].append(key)
            print(now(),'DONE',key,rec['seconds'],rec['peak_fraction'])
            del arrays
        status.update(current=None,status='completed',time=now())
    except BaseException as exc:
        status.update(status='failed',error=repr(exc),time=now())
        raise
    finally:
        clean()
        save_json(state,status)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('gpu',type=int,choices=[0,1])
    ap.add_argument('--task')
    args=ap.parse_args()
    worker(args.gpu,args.task)
