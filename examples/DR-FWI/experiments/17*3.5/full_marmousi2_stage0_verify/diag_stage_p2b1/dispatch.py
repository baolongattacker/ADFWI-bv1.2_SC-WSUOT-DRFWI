"""独立控制器，等待子进程退出码，门禁失败或运行异常时停止后续阶段。"""
import os
import sys
import subprocess
import traceback
from pathlib import Path
from importlib.metadata import version

D = Path(__file__).resolve().parent
if __name__=='__main__' and '--detach' in sys.argv:
    with (D/'logs/controller.log').open('xb') as stream:
        p = subprocess.Popen([sys.executable,'-Bu',str(D/'dispatch.py')],cwd=D,
                             start_new_session=True,stdin=subprocess.DEVNULL,
                             stdout=stream,stderr=subprocess.STDOUT,close_fds=True)
    print('PID',p.pid)
    sys.exit(0)

from run_p2b1_2d import *
STATUS = R/'status.json'
state = dict(pid=os.getpid(),started=f.now(),children={},exit_codes={})


def stage(name):
    """原子更新阶段状态、进程号与时间。"""
    state.update(status=name,updated=f.now())
    save_json(STATUS,state)
    print(f.now(),state,flush=True)


def start(job,script,args,gpu=None):
    """以独立日志启动进程，物理 UUID 在导入 torch 之前绑定。"""
    uid = cards[gpu]['uuid'] if gpu is not None else ''
    with (LOG/(job+'.log')).open('xb') as log:
        child = subprocess.Popen([sys.executable,'-Bu',str(D/script),*args],cwd=D,
                                 env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid),
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    state['children'][job] = child.pid
    return child


def one(job,script,args,gpu=None):
    """阻塞等待单阶段返回，非零退出码禁止启动后续阶段。"""
    child = start(job,script,args,gpu)
    stage(job)
    state['exit_codes'][job] = child.wait()
    require(child.returncode==0,'失败，请查看 '+job+'.log')


def preflight():
    """核验历史指纹、训练炮与原始梯度，记录本轮配置及代码版本。"""
    from summarize import old_ws_power
    require(read_json(f.R/'status.json')['status']=='completed','Stage F')
    locked,_ = f.verify_preflight()
    small = f.load_small_training()
    hashes = {}
    for m in [M0,B0,B1,S3]:
        ids = small['ids']-1 if m==S3 else f.TRAIN_FULL
        if m!=S3:
            require(abs(sum(old_ws_power(m))-1)<1e-9,'P2a')
        for k in BASELINES:
            load_gradient(m,k,ids)
            for p in references(m,k):
                hashes[str(p)] = sha256(p)
    sources = list(D.glob('*.py'))+[D/'env.sh',f.D/'common_f.py',f.STAGE_E/'common_e.py',
               f.ROOT/'ADFWI/fwi/misfit/ws_duot.py']
    info = dict(cards=cards,seed=1234,python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
                deepwave=version('deepwave'),numpy=np.__version__,scipy=version('scipy'),matplotlib=version('matplotlib'),
                git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=D,text=True).strip(),
                source_sha256={str(p):sha256(p) for p in sources},locked=locked,reference_sha256=hashes,
                plan=PLAN,batch_segments=[2,1],fallback={FULL:[12,8],SMALL:[12,16]},tf32=False,
                env={k:os.environ[k] for k in ['PYTORCH_CUDA_ALLOC_CONF','NVIDIA_TF32_OVERRIDE','OMP_NUM_THREADS']},
                parameters={s:{k:parameters(s,k) for k in [WS,P2,QUARTER]} for s in BIN},
                training_indices={FULL:f.TRAIN_FULL,SMALL:(small['ids']-1).tolist()},
                bands={s:str(p) for s,p in PATHS.items()},delta=.001,fd_tolerance=1e-9)
    save_json(R/'inputs.json',info)


if __name__=='__main__':
    require(not STATUS.exists(),'已有任务')
    try:
        stage('preflight')
        cards = f.hardware()
        state['uuids'] = [cards[g]['uuid'] for g in (0,1)]
        preflight()
        one('gpu1_1d','run_p2b1_1d.py',[],1)
        one('summary_1d','summarize.py',['part1'])
        if not read_json(R/'part1.json')['passed']:
            stage('stopped_by_gate')
            sys.exit(2)
        current = f.hardware()
        require(all(cards[i]['uuid']==current[i]['uuid'] for i in (0,1)),'UUID 变化')
        children = {f'gpu{i}_2d':start(f'gpu{i}_2d','run_p2b1_2d.py',[str(i)],i) for i in (0,1)}
        stage('dual_gpu_2d')
        for task,child in children.items():
            state['exit_codes'][task] = child.wait()
            stage('dual_gpu_2d')
        require(not any(state['exit_codes'].values()),'2D 子任务失败')
        one('summary_2d','summarize.py',['final'])
        stage('completed')
    except Exception as exc:
        traceback.print_exc()
        state['error'] = str(exc)
        stage('failed')
        raise
