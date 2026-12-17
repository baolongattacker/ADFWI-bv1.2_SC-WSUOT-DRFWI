"""titan 独立调度。两条静态队列都完成后仅调用一次 CPU 汇总。"""
from diagnostic import *
from run_task import queues

def launch():
    """在已经通过的探测结果上核验硬件、数据与代码，再按物理 UUID 启动两队列。"""
    path=RESULTS/'status.json'
    require(not path.exists(),'拒绝重复调度')
    state=dict(status='checking',pid=os.getpid(),started=now(),session=os.getsid(0),workers={})
    save_json(path,state)
    try:
        p=read_json(RESULTS/'probe_a10_report.json')
        require(p['passed'] and len(p['candidates'])==4,'探测不完整')
        winner=min((r for r in p['candidates'] if r['eligible']),key=lambda r:r['hot_seconds'])
        require(winner['pair']==p['selected_pair'] and winner['peak']<=.82 and
                winner['gradient_relative_l2']<=1e-4 and not winner['oom'],'无合格组合')
        for f,h in p['source_sha256'].items():
            require(sha256(f)==h,'探测后源文件变化 '+f)
        for f,h in p['fingerprints'].items():
            require(sha256(FROZEN/('qc_report.json' if f=='qc' else f))==h,'冻结文件变化 '+f)
        cards=hardware()
        for i in range(2):
            require(cards[i]['uuid']==p['cards'][str(i)]['uuid'],'UUID 变化')
        state.update(cards=cards,pair=p['selected_pair'],status='running',schedule=queues(),
                     hashes={f.name:sha256(f) for f in [*D.glob('*.py'),D/'env.sh']})
        children=[]
        for i in range(2):
            with (D/'logs'/f'gpu{i}.log').open('x') as log:
                child=subprocess.Popen([sys.executable,'-B','run_task.py',str(i)],cwd=D,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]['uuid']),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT)
            state['workers'][i]=child.pid
            children.append(child)
        print(now(),'workers',state['workers'])
        save_json(path,state)
        state['exit_codes']=[ch.wait() for ch in children]
        require(state['exit_codes']==[0,0],'GPU 任务失败，禁止出不完整结论')
        state.update(status='offline',offline_started=now())
        save_json(path,state)
        with (D/'logs'/'analysis.log').open('x') as log:
            subprocess.run([sys.executable,'-B','analyze_stage_a.py'],cwd=D,check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT)
        state.update(status='completed',finished=now())
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),finished=now())
        raise
    finally:
        save_json(path,state)
        print(now(),state['status'])

if __name__=='__main__':
    launch()
