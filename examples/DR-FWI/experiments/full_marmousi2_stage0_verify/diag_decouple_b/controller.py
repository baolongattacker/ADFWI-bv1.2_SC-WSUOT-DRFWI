"""Stage B 受控继电。每卡独立进程按指定顺序启动单组，双卡均完成方可出总表。"""
from common_b import *
import concurrent.futures
import threading

STATE=R/'run_state.json'
LOCK=threading.Lock()

def approve():
    """锁定唯一合格最快组合、阶段 A 一致性和初始留出表。"""
    p=read_json(PROBE)
    require(p['passed'] and [r['pair'] for r in p['candidates']]==[[12,8],[4,1],[3,1]],'探测不完整')
    winner=min([r for r in p['candidates'] if r['eligible']],key=lambda r:r['total_s'])
    require(winner['pair']==p['selected_pair'] and not winner['oom'] and winner['peak_fraction']<=.8
            and winner['relative_raw_l2']<=1e-4 and winner['cache_hits']>0 and not winner['cache_evictions'],'选型失败')
    checks={**read_json(R/'checks_gpu0.json'),**read_json(R/'checks_gpu1.json')}
    require(set(checks)=={'B0_B1','B2_B3','B4','B5'},'预检不完整')
    for f,h in p['code'].items():
        require(sha256(f)==h,'探测后代码变化 '+f)
    require(verify()==p['hashes'],'启动前输入变化')
    require(set(read_json(R/'initial.json')['holdout'])=={'band_4p5_off6km','band_4p5_off11km','band_8p5'},'留出基线不全')
    ok=all(0<=r['relative_l2']<1e-6 for r in checks.values())
    devices=cards()
    require([d['uuid'] for d in devices]==[d['uuid'] for d in p['devices']],'UUID 变化')
    code=[*D.glob('*.py'),D/'env.sh',D/'launch_stage_b_dual_a10.sh',S/'stage0_metrics.py',S/'stage0_common.py',
          DR/'workflow/_step_guard.py',DR/'workflow/evaluate.py',DR/'workflow/data_io.py']
    save_json(R/'preflight.json',dict(passed=ok,checks=checks,devices=devices,time=now(),
              code_sha256={str(f):sha256(f) for f in code},pair=winner['pair'],probe_sha256=sha256(PROBE)))
    require(ok,'与阶段 A 首步平滑梯度不一致')
    return devices

def run_queue(gpu,state):
    """同卡串行、跨卡并发，任何失败仅停止该卡后续组，不干预另一卡。"""
    uid=state['devices'][gpu]['uuid']
    for i in QUEUES[gpu]:
        arm=ARMS[i]
        with (D/'logs'/(arm+'.log')).open('x') as log:
            worker=subprocess.Popen([sys.executable,'-B','run_stage_b_arm.py',arm],cwd=D,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid))
            with LOCK:
                state['jobs'][arm]=dict(gpu=gpu,uuid=uid,pid=worker.pid,status='running',started=now())
                save_json(STATE,state)
            print(now(),arm,'worker',worker.pid)
            rc=worker.wait()
            with LOCK:
                state['jobs'][arm].update(status='completed' if rc==0 else 'failed',exit_code=rc,finished=now())
                save_json(STATE,state)
            require(rc==0,arm+' 失败，详见单组日志')

def main():
    """只运行已授权六组，不重试训练，不自动延伸阶段。"""
    require(not STATE.exists() and not any(RUNS.iterdir()),'拒绝重复启动')
    state=dict(status='preflight',pid=os.getpid(),sid=os.getsid(0),started=now(),
               queues=[[ARMS[i] for i in q] for q in QUEUES],jobs={})
    save_json(STATE,state)
    try:
        devices=approve()
        state.update(devices=devices,status='running',pair=read_json(PROBE)['selected_pair'])
        save_json(STATE,state)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(run_queue,i,state) for i in range(2)]
            for f in futures:
                f.result()
        state.update(status='summarizing')
        save_json(STATE,state)
        with (D/'logs/summary.log').open('x') as log:
            subprocess.run([sys.executable,'-B','summarize_stage_b.py'],cwd=D,check=True,
                           stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        state.update(status='completed')
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:
        state['finished']=now()
        save_json(STATE,state)
        print(now(),state['status'])

if __name__=='__main__':
    main()
