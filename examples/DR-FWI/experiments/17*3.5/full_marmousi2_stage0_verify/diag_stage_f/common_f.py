"""Stage F 公共配置、只读预检、双尺度数据加载与算子定义。所有输出仅写入 diag_stage_f/。"""
import os, sys, time, gc, math, json, hashlib, socket, subprocess
from pathlib import Path
from datetime import datetime
from importlib.metadata import version

D = Path(__file__).resolve().parent
BASE = D.parent
EXP_FULL = BASE.parent
EXP_ROOT = EXP_FULL.parent
EXP_SMALL = EXP_ROOT / '7.5*2.75'
DR = EXP_ROOT.parent
ROOT = DR.parents[1]

A, C, STAGE_D, STAGE_E = [BASE / k for k in ('diag_decouple_a', 'diag_stage_c', 'diag_stage_d', 'diag_stage_e')]
R, G, LOGS = D / 'results', D / 'cache_grads', D / 'logs'

sys.dont_write_bytecode = True
sys.path[:0] = list(map(str, [ROOT, DR, STAGE_E, STAGE_D, C]))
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
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from scipy.fft import dctn
from scipy.optimize import brentq

import common_e as e
import common_d as d
import common_c as c
os.environ['MPLCONFIGDIR'] = str(D / '.mpl')

from workflow.data_io import load_custom_bundle, read_json, save_json, save_npz, sha256, require
from workflow.model_loss import (
    operator, make_network, resolve_ws_params, Misfit_WS_dUOT_PerBand,
    peak_normalized_l2, observation_peak, smooth_sediment_gradient, StageLoss,
)
from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot

# ── 全尺寸 17 × 3.5 km (P1) 常量 ──
FROZEN_FULL = e.FROZEN
CFG_FULL = e.CFG
ST_FULL = e.ST
DT_FULL, NT_FULL, WATER_FULL = e.DT, e.NT, 19
TRAIN_FULL, HOLD_FULL = e.TRAIN, e.HOLD
TRUE_FULL = e.TRUE
V_FULL = e.V
REG_FULL = e.REG
REGIONS_FULL = e.REGIONS
SED_FULL = e.SED
LOCAL_FULL = ['deep_left', 'left_salt2']
SCALES_FULL = [e.S0, e.S3]
P1_BETAS = [0.0, 0.5, 1.0]
P1_BETA_KEYS = [e.beta_key(b) for b in P1_BETAS]
P1_OBJECTIVES = ['L2', 'CW-L2', 'MW-L2', 'WS-dUOT']
BANDS_FULL = e.BANDS
TIME_WINDOWS_FULL = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 9.002)]
TIME_WINDOW_LABELS = ['0–2 s', '2–4 s', '4–6 s', '6–8 s', '8–9 s']

# ── 小尺度 7.5 × 2.75 km (P0) 常量 ──
S3_DIR = EXP_SMALL / 's3_budget_and_11hz_protect'
S3_CFG_PATH = S3_DIR / 'configs/s3_f5_11hz_protect.yaml'
FROZEN_SMALL = EXP_SMALL / 'formal_dw_56shot_multiscale/frozen_56shot'
S3_CFG_RAW = read_json(S3_CFG_PATH)
S3_CFG = dict(S3_CFG_RAW, observations=str(FROZEN_SMALL))
S3_ST = S3_CFG['stages'][0]
DT_SMALL, NT_SMALL, WATER_SMALL = 0.001, 5501, 37
BOUNDS_SMALL = (1400.0, 4800.0)
FREQ_SMALL = (3.0, 5.0, 7.5)
SCALES_SMALL = {'S0_none': [0.0, 0.0], 'S3_small': [3.0, 5.0]}
S0_SMALL, S3_SMALL = 'S0_none', 'S3_small'
P0_LEVELS = ['F0', 'F1', 'F2', 'F3', 'F3b', 'F4']
P0_NAMES = {
    'F0': 'l2_peak',
    'F1': 'CW-L2',
    'F2': 'MW-L2',
    'F3': 'WS-L2',
    'F3b': 'WS-UOT',
    'F4': 'WS-dUOT',
}
P0_TASKS = [
    ('P0_F0_l2', 'F0'),
    ('P0_F1_cw', 'F1'),
    ('P0_F2_mw', 'F2'),
    ('P0_F3_wsl2', 'F3'),
    ('P0_F3b_wsuot', 'F3b'),
    ('P0_F4_wsduot', 'F4'),
]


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


def small_ws_params():
    """返回小尺度 [3.0, 5.0, 7.5] Hz per_band_matched 参数，显式 cache_observed=False。"""
    opt = dict(
        S3_ST['ws_config'],
        frequencies=list(FREQ_SMALL),
        per_band_matched=True,
        rho_ref=0.035,
        amplitude_floor=0.001,
        cache_observed=False,
    )
    resolved = resolve_ws_params(DT_SMALL, NT_SMALL, S3_ST['band_hz'], opt)
    bands = resolved['bands']
    for p in bands:
        require(
            p['relative_tolerance'] and p['tolerance'] == 1e-5 and p['symmetric_self']
            and p['chunk_size'] == 1024 and p['mass_floor'] == 1e-6 and p['pre_trace_normalize']
            and not p['trace_normalize'] and not p['cache_observed'],
            f'小尺度 WS 选项异常: {p}',
        )
        p.setdefault('normalize_mass', False)
    # 与 S3 历史 ws_params_stage_1a_low.json 逐带核对物理标定参数
    ref = read_json(S3_DIR / 'runs/s3_f5_11hz_protect/report/ws_params_stage_1a_low.json')['bands']
    require(len(bands) == len(ref) == 3, '小尺度频带数异常')
    for bp, rp in zip(bands, ref):
        require(
            list(bp['frequencies']) == rp['frequencies']
            and bp['J'] == rp['J']
            and bp['time_bin'] == rp['time_bin']
            and abs(bp['epsilon'] - rp['epsilon']) < 1e-12
            and abs(bp['rho'] - rp['rho']) < 1e-12,
            f'小尺度 WS 标定与 S3 不一致: {bp} vs {rp}',
        )
    return bands


def small_misfit(mask):
    return Misfit_WS_dUOT_PerBand([dict(dt=DT_SMALL, trace_mask=mask, **p) for p in small_ws_params()])


def load_small_training():
    """加载小尺度 7.5×2.75 km 48 训练炮 2.5–8.5 Hz 数据包，核对全部物理底座参数。"""
    b = load_custom_bundle(FROZEN_SMALL, S3_CFG, stage=S3_ST)
    require(
        b['obs_preprocessed'] and b['dt_s'] == DT_SMALL and len(b['pulse']) == NT_SMALL
        and b['water_rows'] == WATER_SMALL and b['bounds'] == BOUNDS_SMALL
        and b['data']['truth'].shape == (221, 601)
        and b['obs'].shape == (48, NT_SMALL, 151)
        and b['mask'].shape == (48, 151) and int(b['mask'].sum()) == 48 * 151
        and len(b['holdout_ids']) == 8
        and len(set(b['ids'].tolist()) & set(b['holdout_ids'].tolist())) == 0
        and S3_CFG['pml']['cells'] == 20
        and S3_CFG['preprocessing'] == dict(subtract_direct=True, record_taper_s=0.25)
        and S3_ST['grad_sigma_zx'] == [3.0, 5.0],
        '小尺度冻结 56 炮配置或维度异常',
    )
    vp_true = b['data']['truth']
    vp_start = b['data']['start']
    require(
        vp_true.dtype == np.float32 and vp_start.dtype == np.float32
        and (vp_true[:WATER_SMALL] == 1500.0).all()
        and (vp_start[:WATER_SMALL] == 1500.0).all()
        and np.allclose(vp_start[WATER_SMALL:, :1], vp_start[WATER_SMALL:]),
        '小尺度初模或水层异常',
    )
    return {k: v for k, v in b.items() if not k.startswith('holdout')}


def small_regions(vp_true):
    """小尺度 7.5 × 2.75 km (221 × 601, 12.5 m) 区域掩码，与 S3 s3_eval.json 严格一致。"""
    Z, X = np.indices(vp_true.shape) * 12.5
    sed = Z >= WATER_SMALL * 12.5
    deep = sed & (Z >= 2000.0) & (Z <= 2750.0)
    reg = dict(
        sediment=sed,
        shallow=sed & (Z < 2000.0),
        core=sed & (Z >= 475.0) & (Z <= 2000.0) & (X >= 1500.0) & (X <= 6000.0),
        deep=deep,
        deep_left=deep & (X < 1500.0),
        deep_right=deep & (X > 6000.0),
        z_2000_2500=(Z >= 2000.0) & (Z < 2500.0),
        z_2500_2750=(Z >= 2500.0) & (Z <= 2750.0),
        fast_body=(X > 3750.0) & (Z >= 2500.0) & (vp_true >= 4000.0),
    )
    # 节点数核对 S3 s3_eval.json
    require(
        int(reg['sediment'].sum()) == 110584
        and int(reg['core'].sum()) == 44403
        and int(reg['deep'].sum()) == 36661
        and int(reg['deep_left'].sum()) == 7320
        and int(reg['deep_right'].sum()) == 7320
        and int(reg['z_2000_2500'].sum()) == 24040
        and int(reg['z_2500_2750'].sum()) == 12621
        and int(reg['fast_body'].sum()) == 1837,
        '小尺度区域节点数与 S3 口径不一致',
    )
    return reg


def small_dct_masks():
    nz, nx = 221 - WATER_SMALL, 601
    K = np.hypot(np.arange(nz)[:, None] / (2 * nz * 12.5), np.arange(nx)[None, :] / (2 * nx * 12.5))
    return {'gt800': K < 1.0 / 800.0, '400_800': (K >= 1.0 / 800.0) & (K < 1.0 / 400.0), 'gt400': K < 1.0 / 400.0}


def smooth_small(g, label):
    if label == S0_SMALL:
        return g.astype(np.float64)
    return smooth_sediment_gradient(torch.from_numpy(g.astype(np.float64)), WATER_SMALL, SCALES_SMALL[label]).numpy()


def sd_calibrated(v, u, sed, bounds, water_rows, target_rms=10.0):
    """在指定速度限界内标定单一正标量，使沉积层实际更新 RMS 严格等于 target_rms (m/s)。"""
    lo, hi = float(bounds[0]), float(bounds[1])
    v = np.asarray(v, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    scale = target_rms / rms(u[sed])

    def delta(a):
        return np.clip(v + a * u, lo, hi) - v

    if abs(rms(delta(scale)[sed]) - target_rms) > 1e-9:
        scale = brentq(lambda a: rms(delta(a)[sed]) - target_rms, 0.0, scale * 1024.0)
    dv = delta(scale)
    require(abs(rms(dv[sed]) - target_rms) < 1e-7 and not dv[:water_rows].any(), f'SD {target_rms} 标定失败')
    return dv, float(scale)


def morlet_feature(band, waveform, level):
    """严格复用 ws_duot.py 去直流解析 Morlet 滤波与 Charbonnier 平滑模值。"""
    require(
        band.pre_trace_normalize and not band.normalize_mass and band.amplitude_floor == 0.001
        and band.time_gain_power == 0.0 and band.mass_floor == 1e-6 and len(band.frequencies) == 1,
        'Morlet 特征配置异常',
    )
    nshot, nt, nreceiver = waveform.shape
    traces = waveform.transpose(1, 2).reshape(nshot * nreceiver, nt)
    frequencies = traces.new_tensor(band.frequencies)[:, None]
    bandwidth = frequencies / 4.0
    sigma_max = 1.0 / (2.0 * math.pi * min(band.frequencies) / 4.0)
    pad = math.ceil(5.0 * sigma_max / band.dt)
    nfft = 1 << (nt + 2 * pad - 1).bit_length()
    freq_hz = torch.fft.rfftfreq(nfft, band.dt, device=traces.device, dtype=traces.dtype)
    spectrum = torch.fft.rfft(F.pad(traces, (pad, pad)), n=nfft)

    morlet = torch.exp(-0.5 * ((freq_hz - frequencies) / bandwidth).square())
    dc_correction = torch.exp(-0.5 * (frequencies / bandwidth).square())
    morlet = morlet - dc_correction * torch.exp(-0.5 * (freq_hz / bandwidth).square())
    morlet[:, 0] = 0.0
    morlet[:, -1] = 0.0
    analytic_spectrum = 2.0 * spectrum[:, None, :] * morlet
    analytic_spectrum = F.pad(analytic_spectrum, (0, nfft - analytic_spectrum.shape[-1]))
    coefficients = torch.fft.ifft(analytic_spectrum)[..., pad:pad + nt]
    if level == 'CW':
        return coefficients
    floor = band.amplitude_floor
    modulus = (coefficients.real.square() + coefficients.imag.square() + floor ** 2).sqrt() - floor
    if level == 'MW':
        return modulus
    raise ValueError(f'未知特征级别: {level}')


def pack_active(syn, obs, active):
    """筛除静音道，按观测安全峰值归一返回 [1, nt, n_valid]。"""
    valid = active & (obs.abs().amax(1) > 0)
    x = syn.transpose(1, 2)[valid].T.unsqueeze(0)
    y = obs.transpose(1, 2)[valid].T.unsqueeze(0)
    peak = observation_peak(y)
    return x / peak, y / peak, valid


def eval_objective(kind, ws, syn, obs, active, shot_index, dt_s):
    """统一计算单批次目标值及未加权分带和。支持 L2 / CW-L2 / MW-L2 / WS-L2 / WS-UOT / WS-dUOT。"""
    if kind in ('L2', 'F0'):
        val = peak_normalized_l2(syn, obs, dt=dt_s, mask=active)
        return val, None, 0.0
    if kind in ('CW-L2', 'F1', 'MW-L2', 'F2'):
        feat_level = 'CW' if kind in ('CW-L2', 'F1') else 'MW'
        x, y, _ = pack_active(syn, obs, active)
        band_losses = []
        for band in ws.bands:
            a = morlet_feature(band, x, feat_level)
            b = morlet_feature(band, y, feat_level)
            res = a - b
            power = (res.real.square() + res.imag.square()) if feat_level == 'CW' else res.square()
            band_losses.append(0.5 * band.dt * power.sum())
        stacked = torch.stack(band_losses)
        return stacked.mean(), stacked.detach().double().cpu().numpy(), 0.0
    if kind in ('WS-L2', 'F3'):
        vals = [p.trace_l2_losses(syn, obs, shot_index=shot_index) for p in ws.bands]
        a = torch.stack(vals)
        return a.mean(0).sum(), a.detach().double().sum((1, 2)).cpu().numpy(), 0.0
    if kind in ('WS-UOT', 'F3b'):
        valid = active & (obs.abs().amax(1) > 0)
        x = syn.transpose(1, 2)[valid].T.unsqueeze(0)
        y = obs.transpose(1, 2)[valid].T.unsqueeze(0)
        vals = []
        max_rel = 0.0
        for band in ws.bands:
            band.last_residual = None
            band.last_relative_residual = None
            band.last_iterations = None
            state = band._prepare_observed(y)
            require(bool(state['active'].all()) and state['obs_mass'] is not None, 'WS-UOT 观测状态异常')
            a_w, t_bins = band.scattering_weights(x / state['safe_peak'], amplitude_floor=state['floor_tensor'])
            a_w = (a_w / state['obs_mass']).clamp_min(1e-12).flatten(0, 1)
            b_w = state['weights']
            cost = 0.5 * (t_bins[:, None] - t_bins[None, :]).square()
            # 显式 include_mass_product=True 计算完整未去偏 KL-UOT T(a, b)
            chunks = [
                band._transport_cost_core(aa, bb, cost, 'Stage F full KL-UOT', include_mass_product=True)
                for aa, bb in zip(a_w.split(band.chunk_size), b_w.split(band.chunk_size))
            ]
            max_rel = max(max_rel, float(band.last_relative_residual or 0.0))
            vals.append(syn.new_zeros(valid.shape).masked_scatter(valid, torch.cat(chunks)))
        a = torch.stack(vals)
        return a.mean(0).sum(), a.detach().double().sum((1, 2)).cpu().numpy(), max_rel
    if kind in ('WS-dUOT', 'F4'):
        vals = [p.trace_losses(syn, obs, shot_index=shot_index) for p in ws.bands]
        max_rel = float(max(p.last_relative_residual or 0.0 for p in ws.bands))
        a = torch.stack(vals)
        return a.mean(0).sum(), a.detach().double().sum((1, 2)).cpu().numpy(), max_rel
    raise ValueError(f'未知目标类型: {kind}')


def verify_preflight():
    """前置路径只读核查：锁定小尺度冻结归档、全尺寸冻结归档、Stage D/E 掩码与模型及参考梯度。"""
    # 1. 全尺寸历史源码与冻结归档校验（复用 Stage E 审计）
    locked_full = e.audit()
    # 2. 验证 Stage E beta_models.npz 与 Stage D oracle_models.npz 逐比特一致
    e_inputs = read_json(STAGE_E / 'results/inputs.json')
    e_status = read_json(STAGE_E / 'results/status.json')
    require(e_status['status'] == 'completed', 'Stage E 未完成')
    beta_npz = STAGE_E / 'cache_grads/beta_models.npz'
    require(sha256(beta_npz) == e_inputs['beta_models_sha256'], 'Stage E beta_models.npz 指纹变化')
    with np.load(beta_npz) as ar:
        for bk in P1_BETA_KEYS:
            require(V_FULL[bk].tobytes() == ar[bk].tobytes(), f'P1 模型 {bk} 与 Stage E 不一致')
    # 3. 验证全尺寸参考梯度 (P_dl_only / beta_050 / P_joint for L2 and WS-dUOT)
    refs_p1 = {}
    ref_meta = {}
    ref_map = {
        ('L2', 0.0): (STAGE_D / 'cache_grads/P_dl_only_L2_6km'),
        ('L2', 0.5): (STAGE_E / 'cache_grads/beta_050_L2'),
        ('L2', 1.0): (STAGE_D / 'cache_grads/P_joint_L2_6km'),
        ('WS-dUOT', 0.0): (STAGE_D / 'cache_grads/P_dl_only_WS-dUOT_6km'),
        ('WS-dUOT', 0.5): (STAGE_E / 'cache_grads/beta_050_WS-dUOT'),
        ('WS-dUOT', 1.0): (STAGE_D / 'cache_grads/P_joint_WS-dUOT_6km'),
    }
    for key, stem in ref_map.items():
        p_npz = Path(str(stem) + '.npz')
        p_js = Path(str(stem) + '.json')
        meta = read_json(p_js)
        require(sha256(p_npz) == meta['sha256'], f'参考梯度 SHA 异常: {p_npz}')
        with np.load(p_npz) as ar:
            np.testing.assert_array_equal(ar['train_indices'], TRAIN_FULL)
            g_arr = ar['g_raw']
            require(g_arr.shape == TRUE_FULL.shape and g_arr.dtype == np.float32 and float(ar['loss']) == meta['loss'], str(p_npz))
            refs_p1[key] = g_arr.astype(np.float64)
        ref_meta[f'{key[0]}_beta_{key[1]:.1f}'] = dict(path=str(p_npz), sha256=meta['sha256'], loss=meta['loss'])

    # 4. 小尺度冻结 56 炮归档与 S3 配置 SHA-256 核查
    small_manifest = read_json(FROZEN_SMALL / 'manifest.json')
    small_qc = read_json(FROZEN_SMALL / 'qc_report.json')
    small_probe = read_json(S3_DIR / 'baselines_and_6arm/results/probe_ckpt1_report.json')
    small_files = [
        FROZEN_SMALL / 'manifest.json',
        FROZEN_SMALL / 'qc_report.json',
        FROZEN_SMALL / 'models_and_geometry.npz',
        FROZEN_SMALL / 'bands/band_8p5.npz',
        S3_CFG_PATH,
    ]
    small_hashes = {str(p): sha256(p) for p in small_files}
    require(
        small_hashes[str(FROZEN_SMALL / 'models_and_geometry.npz')] == small_manifest['files']['models_and_geometry.npz']
        and small_hashes[str(FROZEN_SMALL / 'bands/band_8p5.npz')] == small_manifest['files']['bands/band_8p5.npz']
        and small_hashes[str(FROZEN_SMALL / 'manifest.json')] == small_probe['bundle']['manifest.json']
        and small_hashes[str(FROZEN_SMALL / 'qc_report.json')] == small_probe['bundle']['qc_report.json']
        and small_hashes[str(FROZEN_SMALL / 'models_and_geometry.npz')] == small_probe['bundle']['models_and_geometry.npz']
        and small_hashes[str(FROZEN_SMALL / 'bands/band_8p5.npz')] == small_probe['bundle']['bands/band_8p5.npz'],
        '小尺度 frozen_56shot 指纹与 manifest / probe 不一致',
    )
    # 读取 S3 stage_1a_low 历史首步 loss_before 供单步交叉核验
    s3_gate_losses = {
        'F0': read_json(S3_DIR / 'baselines_and_6arm/runs/s3_f0_l2_peak/report/first_step_gate_stage_1a_low.json')['attempts'][0]['loss_before'],
        'F3': read_json(S3_DIR / 'runs/s3_f1_ws_l2/report/first_step_gate_stage_1a_low.json')['attempts'][0]['loss_before'],
        'F4': read_json(S3_DIR / 'runs/s3_f5_11hz_protect/report/first_step_gate_stage_1a_low.json')['attempts'][0]['loss_before'],
    }
    return dict(
        locked_full=locked_full,
        beta_models_sha256=e_inputs['beta_models_sha256'],
        oracle_sha256=e.DI['oracle_sha256'],
        p1_ref_meta=ref_meta,
        small_hashes=small_hashes,
        s3_gate_losses=s3_gate_losses,
    ), refs_p1
