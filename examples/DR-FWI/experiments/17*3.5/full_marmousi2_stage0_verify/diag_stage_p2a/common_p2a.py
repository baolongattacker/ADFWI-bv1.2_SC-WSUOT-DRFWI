"""Stage-P2a 公共配置、只读预检、分时窗定义与核心常量。所有输出仅写入 diag_stage_p2a/。"""
import os, sys, time, gc, math, json, hashlib, socket, subprocess
from pathlib import Path
from datetime import datetime
from importlib.metadata import version

D = Path(__file__).resolve().parent
BASE = D.parent
EXP_FULL = BASE.parent
EXP_ROOT = EXP_FULL.parent
DR = EXP_ROOT.parent
ROOT = DR.parents[1]

A, C, STAGE_D, STAGE_E, STAGE_F = [
    BASE / k for k in ('diag_decouple_a', 'diag_stage_c', 'diag_stage_d', 'diag_stage_e', 'diag_stage_f')
]
R, G, LOGS = D / 'results', D / 'cache_grads', D / 'logs'

sys.dont_write_bytecode = True
sys.path[:0] = list(map(str, [ROOT, DR, STAGE_F, STAGE_E, STAGE_D, C]))
os.environ.update(
    MPLCONFIGDIR=str(D / '.mpl'),
    MPLBACKEND='Agg',
    NVIDIA_TF32_OVERRIDE='0',
    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',
)

import matplotlib
matplotlib.get_cachedir()

import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import common_f as f
import common_e as e
import common_d as d
import common_c as c
os.environ['MPLCONFIGDIR'] = str(D / '.mpl')

from workflow.data_io import read_json, save_json, save_npz, sha256, require
from workflow.model_loss import operator, make_network
from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot

# ── 全尺寸 17 × 3.5 km 核心物理与网格常量 ──
FROZEN_FULL = e.FROZEN
CFG_FULL = e.CFG
ST_FULL = e.ST
DT_FULL, NT_FULL, WATER_FULL = e.DT, e.NT, 19
TRAIN_FULL, HOLD_FULL = e.TRAIN, e.HOLD
TRUE_FULL = e.TRUE
V_FULL = e.V
REG_FULL = e.REG
SED_FULL = e.SED
S0, S3 = e.S0, e.S3
SCALES_FULL = [S0, S3]
BANDS_FULL = e.BANDS
LONG_FULL = e.LONG
VP_BOUNDS = (900.0, 4800.0)
TARGET_RMS = 10.0

# ── P2a 评估区域清单（空间 7 区 + 辅助浅层 + DCT-II 2 带）──
SPATIAL_REGIONS = [
    'sediment',
    'left_overburden',
    'deep',
    'deep_left',
    'left_salt2',
    'deep_right',
    'high',
]
DCT_REGIONS = ['gt400', 'gt800']
ALL_REGIONS = SPATIAL_REGIONS + DCT_REGIONS
LOCAL_REGIONS = ['deep_left', 'left_salt2']

# ── 严格互斥完备三时窗定义（施加于预处理反传后、波动方程 VJP 入口处伴随源 q_pred）──
T_AXIS = np.arange(NT_FULL, dtype=np.float64) * DT_FULL
WINDOW_SPECS = [
    ('w1', '0–3 s', 0.0, 3.0),
    ('w2', '3–6 s', 3.0, 6.0),
    ('w3', '6–9 s', 6.0, 9.002),
]
WINDOW_KEYS = [w[0] for w in WINDOW_SPECS]
WINDOW_LABELS = {w[0]: w[1] for w in WINDOW_SPECS}


def build_window_masks():
    """返回互斥完备布尔时窗掩码，确保逐点求和严格等于 1。"""
    masks = {
        'w1': T_AXIS < 3.0,
        'w2': (T_AXIS >= 3.0) & (T_AXIS < 6.0),
        'w3': T_AXIS >= 6.0,
    }
    cov = masks['w1'].astype(np.int32) + masks['w2'].astype(np.int32) + masks['w3'].astype(np.int32)
    require(int(cov.min()) == 1 and int(cov.max()) == 1, '时窗掩码非互斥完备')
    require(
        int(masks['w1'].sum()) == 1500
        and int(masks['w2'].sum()) == 1500
        and int(masks['w3'].sum()) == 1501,
        f'时窗样点数异常: {[int(masks[k].sum()) for k in WINDOW_KEYS]}',
    )
    return masks


WINDOW_MASKS = build_window_masks()

# ── 7 组归因任务（4 组 Oracle 2×2 + 3 组 M0_linear），双卡均衡调度（GPU 0: 12 次，GPU 1: 9 次）──
GROUPS = [
    dict(
        group_id='oracle_J0_q0',
        family='oracle',
        label='J0^T q0',
        objective='WS-dUOT',
        jac_model='beta_000',
        adj_model='beta_000',
        adj_id='WS_dUOT_beta_000',
        eval_model='beta_000',
        gpu=0,
        ref_npz=STAGE_F / 'cache_grads/P1_WS_dUOT_J000_q000.npz',
        ref_json=STAGE_F / 'cache_grads/P1_WS_dUOT_J000_q000.json',
        cross_ref_npz=STAGE_D / 'cache_grads/P_dl_only_WS-dUOT_6km.npz',
        cross_ref_json=STAGE_D / 'cache_grads/P_dl_only_WS-dUOT_6km.json',
    ),
    dict(
        group_id='oracle_J1_q0',
        family='oracle',
        label='J1^T q0',
        objective='WS-dUOT',
        jac_model='beta_100',
        adj_model='beta_000',
        adj_id='WS_dUOT_beta_000',
        eval_model='beta_100',
        gpu=0,
        ref_npz=STAGE_F / 'cache_grads/P1_WS_dUOT_J100_q000.npz',
        ref_json=STAGE_F / 'cache_grads/P1_WS_dUOT_J100_q000.json',
        cross_ref_npz=None,
        cross_ref_json=None,
    ),
    dict(
        group_id='oracle_J0_q1',
        family='oracle',
        label='J0^T q1',
        objective='WS-dUOT',
        jac_model='beta_000',
        adj_model='beta_100',
        adj_id='WS_dUOT_beta_100',
        eval_model='beta_000',
        gpu=1,
        ref_npz=STAGE_F / 'cache_grads/P1_WS_dUOT_J000_q100.npz',
        ref_json=STAGE_F / 'cache_grads/P1_WS_dUOT_J000_q100.json',
        cross_ref_npz=None,
        cross_ref_json=None,
    ),
    dict(
        group_id='oracle_J1_q1',
        family='oracle',
        label='J1^T q1',
        objective='WS-dUOT',
        jac_model='beta_100',
        adj_model='beta_100',
        adj_id='WS_dUOT_beta_100',
        eval_model='beta_100',
        gpu=1,
        ref_npz=STAGE_F / 'cache_grads/P1_WS_dUOT_J100_q100.npz',
        ref_json=STAGE_F / 'cache_grads/P1_WS_dUOT_J100_q100.json',
        cross_ref_npz=STAGE_D / 'cache_grads/P_joint_WS-dUOT_6km.npz',
        cross_ref_json=STAGE_D / 'cache_grads/P_joint_WS-dUOT_6km.json',
    ),
    dict(
        group_id='M0_WS_dUOT',
        family='m0',
        label='M0 WS-dUOT',
        objective='WS-dUOT',
        jac_model='M0_linear',
        adj_model='M0_linear',
        adj_id='WS_dUOT_M0_linear',
        eval_model='M0_linear',
        gpu=0,
        ref_npz=C / 'cache_grads/M0_drop18_6.npz',
        ref_json=C / 'cache_grads/M0_drop18_6.json',
        cross_ref_npz=None,
        cross_ref_json=None,
    ),
    dict(
        group_id='M0_WS_L2',
        family='m0',
        label='M0 WS-L2',
        objective='WS-L2',
        jac_model='M0_linear',
        adj_model='M0_linear',
        adj_id='WS_L2_M0_linear',
        eval_model='M0_linear',
        gpu=1,
        ref_npz=STAGE_D / 'cache_grads/D1_wsl2_6km_online.npz',
        ref_json=STAGE_D / 'cache_grads/D1_wsl2_6km_online.json',
        cross_ref_npz=None,
        cross_ref_json=None,
    ),
    dict(
        group_id='M0_L2',
        family='m0',
        label='M0 L2',
        objective='L2',
        jac_model='M0_linear',
        adj_model='M0_linear',
        adj_id='L2_M0_linear',
        eval_model='M0_linear',
        gpu=0,
        ref_npz=C / 'cache_grads/M0_l2_peak_6.npz',
        ref_json=C / 'cache_grads/M0_l2_peak_6.json',
        cross_ref_npz=None,
        cross_ref_json=None,
    ),
]
GROUP_MAP = {g['group_id']: g for g in GROUPS}


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def norm(v):
    return float(np.linalg.norm(np.asarray(v, dtype=np.float64).ravel()))


def rms(v):
    arr = np.asarray(v, dtype=np.float64)
    return norm(arr) / math.sqrt(arr.size)


def div(a, b):
    return float(a / b) if b else None


def cos(a, b):
    return div(np.vdot(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)), norm(a) * norm(b))


def clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def hardware():
    return c.hardware()


def bind(uid):
    c.bind(uid)


def task_key(group_id, win_key):
    return f'{group_id}_{win_key}'


def load_ref_grad(npz_path, json_path):
    """读取并校验历史已存全窗原始梯度（FP32 -> FP64）。"""
    meta = read_json(json_path)
    require(sha256(npz_path) == meta['sha256'], f'参考梯度 SHA 异常: {npz_path}')
    with np.load(npz_path) as ar:
        np.testing.assert_array_equal(ar['train_indices'], TRAIN_FULL)
        g_arr = ar['g_raw']
        require(
            g_arr.shape == TRUE_FULL.shape
            and g_arr.dtype == np.float32
            and np.isfinite(g_arr).all()
            and not g_arr[:WATER_FULL].any()
            and norm(g_arr) > 0,
            f'参考梯度格式异常: {npz_path}',
        )
        return g_arr.astype(np.float64), meta


def verify_preflight():
    """前置只读核查：锁定冻结数据、历史模型、全窗参考梯度与 Stage F 正演指纹。"""
    locked_full = e.audit()

    f_status = read_json(STAGE_F / 'results/status.json')
    require(f_status['status'] == 'completed', 'Stage F 未完成')
    fwd0 = read_json(STAGE_F / 'cache_grads/P1_forward_gpu0.json')
    fwd1 = read_json(STAGE_F / 'cache_grads/P1_forward_gpu1.json')
    require(fwd0['sha256'] == fwd1['sha256'], 'Stage F 双卡正演指纹不一致')

    # 检查是否存在已落盘伴随源张量（Stage F 未将完整 4D/3D 压力/伴随源落盘，仅存摘要统计）
    saved_q_files = sorted(
        str(p) for base in (STAGE_F, STAGE_E, STAGE_D, C)
        for p in (base / 'cache_grads').glob('*adj*.npz')
    )

    # 校验 beta_000 (P_dl_only), beta_100 (P_joint), M0_linear 与历史归档逐比特一致
    e_inputs = read_json(STAGE_E / 'results/inputs.json')
    beta_npz = STAGE_E / 'cache_grads/beta_models.npz'
    require(sha256(beta_npz) == e_inputs['beta_models_sha256'], 'Stage E beta_models.npz 指纹变化')
    with np.load(beta_npz) as ar:
        for mk in ('beta_000', 'beta_100'):
            require(V_FULL[mk].tobytes() == ar[mk].tobytes(), f'模型 {mk} 与 Stage E 不一致')
    with np.load(FROZEN_FULL / 'models_and_geometry.npz') as ar:
        require(V_FULL['M0_linear'].tobytes() == ar['vp_start'].tobytes(), 'M0_linear 与冻结归档不一致')
        require(TRUE_FULL.astype(np.float32).tobytes() == ar['vp_true'].tobytes(), 'vp_true 与冻结归档不一致')

    # 核查 beta_000 与 beta_100 在 deep_left / left_salt2 上逐比特一致
    for area in LOCAL_REGIONS:
        m = REG_FULL[area]
        np.testing.assert_array_equal(V_FULL['beta_000'][m], V_FULL['beta_100'][m])

    # 校验全部 7 组参考全窗梯度（及 Oracle 对角项相对 Stage D 的交叉校验）
    ref_grads = {}
    ref_meta = {}
    for gspec in GROUPS:
        gid = gspec['group_id']
        g_ref, meta = load_ref_grad(gspec['ref_npz'], gspec['ref_json'])
        ref_grads[gid] = g_ref
        entry = dict(
            path=str(gspec['ref_npz']),
            sha256=meta['sha256'],
            loss=meta.get('loss', meta.get('loss_b')),
            valid_traces=meta.get('valid_traces'),
        )
        if gspec['cross_ref_npz'] is not None:
            g_xref, xmeta = load_ref_grad(gspec['cross_ref_npz'], gspec['cross_ref_json'])
            rel = norm(g_ref - g_xref) / norm(g_xref)
            require(rel < 1e-6, f'{gid} Stage F vs Stage D 梯度偏差过大: {rel}')
            entry['cross_ref_path'] = str(gspec['cross_ref_npz'])
            entry['cross_ref_rel_l2'] = rel
        ref_meta[gid] = entry

    return dict(
        locked_full=locked_full,
        stage_f_forward_sha256=fwd0['sha256'],
        saved_adjoint_files=saved_q_files,
        adjoint_recompute_required=(len(saved_q_files) == 0),
        beta_models_sha256=e_inputs['beta_models_sha256'],
        oracle_sha256=e.DI['oracle_sha256'],
        ref_meta=ref_meta,
    ), ref_grads
