"""Marmousi-2 非破坏性增量精修：同预算40m低频接力，再做20m的8→11Hz。"""
import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.signal import butter, sosfilt
import torch
import run_sc_wsuot_marmousi_hd as hd
from ADFWI.propagator.gradient_process import smooth2d
from run_sc_wsuot_ablation import LateWeightedL2, ScaledGrid, ScaledTV
from run_sc_wsuot_wide import validate_recipe

coarse, small, imaging = hd.coarse, hd.small, hd.imaging
ROOT = imaging.DATA_ROOT / 'sc_wsuot_marmousi_incremental'
SOURCES = ('dip_l2', 'dip_ws_duot')


def read_json(path):
    """输入JSON路径；输出可检查的参数/诊断字典，无单位转换。"""
    return json.loads(path.read_text())


def fingerprint(paths):
    """输入只读文件路径；输出绝对路径到SHA256的映射，用于科研溯源。"""
    return {str(path.resolve()): small.sha256(path) for path in paths}


def verify_inputs(records):
    """输入冻结的路径与SHA256；逐项检查只读源，发生变化即停止。"""
    for filename, expected in records.items():
        if small.sha256(Path(filename)) != expected:
            raise RuntimeError(f'只读输入发生变化：{filename}')


def load_data(root):
    """输入新归档目录；输出SI单位模型、[炮,时间,道]压力及冻结配置。"""
    config = read_json(root / 'config.json')
    if small.sha256(root / 'data.npz') != config['data_sha256']:
        raise RuntimeError('增量炮集指纹不符')
    verify_inputs(config['inputs'])
    with np.load(root / 'data.npz') as archive:
        data = dict(archive)
    return data, config


def depth_scale(config):
    """输入网格配置；输出[nz,1]无量纲速度参数倍率，2600m以下连续达到3.5。"""
    normalized_depth = np.linspace(0., 1., config['nz'])
    scale = np.interp(normalized_depth, [0., .05, .25, .60, .70, 1.], [.5, .5, 1., 2., 3.5, 3.5])
    return scale[:, None].astype(np.float32)


def late_gain(t):
    """输入时间s；输出固定无量纲增益，1s后增加、4.8s起保持5（不删除尾波）。"""
    return (1. + 4. * np.clip((t - 1.) / 3.8, 0., 1.) ** 2).astype(np.float32)


class DepthTaperTV(imaging.SmoothTV):
    """输入物理Vp(m/s)；返回原生光滑TV标量，2800–3500m惩罚权重平滑降至1/4。"""
    def __init__(self, config, coefficient, spatial_weights=None):
        super().__init__()
        self.coefficient = coefficient
        # S3可选接口：传入[nz-1,nx-1]无量纲空间权重；默认None严格保留历史路径。
        # 权重只乘TV惩罚标量，保持原光滑TV形式及完整自动微分；每频段由调用方冻结。
        self.spatial_weights = spatial_weights
        cell_depth = config['z_start_m'] + (np.arange(config['nz'] - 1) + .5) * config['dz_m']
        fraction = np.clip((cell_depth - 2800.) / 700., 0., 1.)
        self.depth_weight = 1. - .75 * fraction ** 2 * (3. - 2. * fraction)
        self.alphax, self.alphaz = .25, .25

    def forward(self, vp):
        # 对正则化标量加权，自动微分保留权重变化对应的完整梯度。
        delta_x = vp[:-1, 1:] - vp[:-1, :-1]
        delta_z = vp[1:, :-1] - vp[:-1, :-1]
        penalty = torch.sqrt(self.alphax * delta_x ** 2 + self.alphaz * delta_z ** 2 + imaging.TV_DELTA_M_S ** 2) - imaging.TV_DELTA_M_S
        weight = torch.as_tensor(self.depth_weight[:, None], dtype=vp.dtype, device=vp.device)
        if self.spatial_weights is not None:
            local_weight = torch.as_tensor(self.spatial_weights, dtype=vp.dtype, device=vp.device)
            if local_weight.shape != penalty.shape:
                raise ValueError('TV spatial weights must have shape [nz-1, nx-1]')
            if not torch.isfinite(local_weight).all() or torch.any(local_weight < 0):
                raise ValueError('TV spatial weights must be finite and nonnegative')
            weight = weight * local_weight
        return self.coefficient * imaging.TV_WEIGHT * torch.sum(weight * penalty) / 1000.


class PhysicalIllumination(imaging.GradProcessor):
    """输入物理Vp梯度和照明；输出照明预条件梯度，平滑支持半径1600m（20m下span=80）。"""
    def __init__(self, config):
        super().__init__(grad_smooth=0, norm_grad=False, forw_illumination=True)
        self.span = round(1600. / config['dx_m'])

    def forward(self, nx, nz, vmax, grad, forw=None):
        if forw is not None:
            illumination = smooth2d(forw, self.span)
            preconditioner = illumination / np.max(illumination + 1.e-5)
            preconditioner[preconditioner < 1.e-4] = 1.e-4
            grad = grad / preconditioner ** 2
        return super().forward(nx, nz, vmax, grad, forw=None)


def make_propagator(model, survey, device, config):
    """输入原生模型/测线；输出仅记录压力的正演算子，局部调整吸收层曲线，不修改物理区。"""
    prop = coarse.make_fast_propagator(model, survey, device, config)
    power = config.get('pml_power', 2)
    reflection = config.get('pml_reflection', 1.e-6)
    if power != 2 or reflection != 1.e-6:
        length_m = (config['nabc'] - 1) * config['dx_m']
        native_peak = -3. * 4800. * math.log(1.e-6) / (2. * length_m)
        new_peak = -(power + 1.) * 4800. * math.log(reflection) / (2. * length_m)
        # 原生阻尼为归一化距离平方；保留其边角布局，仅更换层内幂次和积分吸收率。
        prop.damp = (prop.damp / native_peak).clamp(0., 1.).pow(power / 2.) * new_peak
    return prop


def predict(velocity, data, config, wavelet, device):
    """输入速度m/s、固定密度kg/m³、同采样子波；输出[炮,时间,道]压力（同归一化单位）。"""
    model = imaging.make_model(velocity, data['rho'], config, device, trainable=False)
    survey = imaging.make_survey(data, config, wavelet)
    prop = make_propagator(model, survey, device, config)
    with torch.no_grad():
        pressure = prop.forward(checkpoint_segments=0)['p'].cpu().numpy()
    if not np.isfinite(pressure).all():
        raise RuntimeError('正演压力非有限')
    return pressure


def boundary_qc(root, device):
    """输入设备；比较三个模型、8/11Hz与320格原生边界，并检查均匀4800m/s尾波，输出选型。"""
    output = root / 'boundary_qc.json'
    inputs = fingerprint([hd.ROOT / 'data.npz', hd.ROOT / 'config.json', Path(__file__)])
    if output.is_file():
        saved = read_json(output)
        if saved['inputs'] != inputs:
            raise RuntimeError('边界校验输入变化')
        return
    data, config = hd.load_data(hd.ROOT)
    local = coarse.shard_data(data, np.array([0, 20, 39]))
    models = {'truth': data['vp_true'], 'coarse_stage2_ws': data['vp_40_stage2'], 'upper': np.full_like(data['vp_true'], 4800.)}
    reference_config = dict(config, nabc=320, pml_power=2, pml_reflection=1.e-6)
    references = {}
    for name, velocity in models.items():
        for high in (8, 11):
            references[name, high] = predict(velocity, local, reference_config, data[f'wavelet_{high}'], device)
    candidates = []
    selected = None
    for cells, power in ((80, 4), (120, 4), (160, 4), (240, 2)):
        candidate = dict(config, nabc=cells, pml_power=power, pml_reflection=1.e-6)
        errors, tails = {}, {}
        for name, velocity in models.items():
            for high in (8, 11):
                pressure = predict(velocity, local, candidate, data[f'wavelet_{high}'], device)
                reference = references[name, high]
                errors[f'{name}_{high}'] = small.rms(pressure - reference) / small.rms(reference)
                if name == 'upper':
                    tails[str(high)] = small.rms(pressure[:, -100:]) / small.rms(pressure[:, :config['nt'] // 2])
        passed = max(errors.values()) < .01 and max(tails.values()) < .01
        record = dict(nabc=cells, pml_power=power, pml_reflection=1.e-6, errors=errors, tail_ratios=tails, passed=passed)
        candidates.append(record)
        print(f'吸收边界 {record}', flush=True)
        if passed:
            selected = {key: record[key] for key in ('nabc', 'pml_power', 'pml_reflection')}
            break
    if selected is None:
        raise RuntimeError('所有吸收边界方案均未达到1%门槛')
    small.save_json(output, dict(inputs=inputs, selected=selected, candidates=candidates, reference_cells=320,
                    test_shot_indices=[0, 20, 39], passed=True, scope='three diagnostic models, not all possible velocities'))


def coarse_stage(root, source, device, smoke, checkpoint_segments):
    """输入Stage1来源；复用WS已有150轮，或对L2原样补跑40+50+60轮低频，输出独立40m终模。"""
    data, config = coarse.load_data(coarse.ROOT)
    out = root / 'coarse40' / source
    out.mkdir(parents=True, exist_ok=True)
    source_path = coarse.ROOT / 'stage1' / source / 'final.npz'
    source_metrics = read_json(source_path.parent / 'metrics.json')
    if source_metrics['updates'] != config['stage1_updates']:
        raise RuntimeError('Stage1起点未完成')
    with np.load(source_path) as archive:
        velocity = archive['vp']
    original_recipe = read_json(coarse.ROOT / 'stage2/recipe.json')
    if config['stage2_schedule'] != [[3, 40], [4, 50], [5, 60]]:
        raise RuntimeError('原40m低频预算发生变化')
    np.testing.assert_array_equal(coarse.parameter_scale(config).ravel(), original_recipe['depth_scale'])
    assert original_recipe['lr_start'] == 8. and original_recipe['lr_end'] == 4.
    assert original_recipe['tv_alpha_x'] == 1. and original_recipe['tv_alpha_z'] == .25
    assert original_recipe['tv_base_weight'] == imaging.TV_WEIGHT
    for high in (3, 4, 5):
        energy_ratio = (small.rms(data[f'p_{high}']) / small.rms(data['p_5'])) ** 2
        np.testing.assert_allclose(energy_ratio, original_recipe['band_tv_scales'][str(high)], rtol=1.e-12)
    recipe = dict(original_recipe)
    recipe['initial_vp_sha256'] = hashlib.sha256(velocity.tobytes()).hexdigest()
    recipe['checkpoint_segments'] = checkpoint_segments
    recipe.update(source=source, smoke=smoke, inputs=fingerprint([source_path, coarse.ROOT / 'config.json',
                  coarse.ROOT / 'data.npz', coarse.ROOT / 'fast_qc/diagnostics.npz', coarse.ROOT / 'stage2/recipe.json']),
                  driver_sha256=small.sha256(Path(__file__)))
    if smoke and source == 'dip_l2':
        recipe['schedule'] = [[3, 1], [4, 1], [5, 1]]
    validate_recipe(out / 'recipe.json', recipe)
    if (out / 'metrics.json').is_file():
        return
    if source == 'dip_ws_duot':
        # 完整复用已冻结的40m结果，不对其续写检查点或重绘历史图。
        old_output = coarse.ROOT / 'stage2'
        metrics = read_json(old_output / 'metrics.json')
        if metrics['updates'] != 150:
            raise RuntimeError('可复用的40m Stage2预算不符')
        with np.load(old_output / 'final.npz') as archive:
            small.save_npz(out / 'final.npz', vp=archive['vp'])
        small.save_json(out / 'reference.json', dict(inputs=fingerprint([old_output / 'final.npz', old_output / 'metrics.json']), reused=True))
        metrics.update(reused=True, computed_updates_this_run=0)
        small.save_json(out / 'metrics.json', metrics)
        return
    schedule = config['stage2_schedule']
    if smoke:
        indices = np.round(np.linspace(0, len(data['source_x']) - 1, 6)).astype(int)
        local = coarse.shard_data(data, indices)
        for high, _ in schedule:
            local[f'p_{high}'] = data[f'p_{high}'][indices]
        data = local
        schedule = [(high, 1) for high, _ in schedule]
    scale = coarse.parameter_scale(config)
    with np.load(coarse.ROOT / 'fast_qc/diagnostics.npz') as archive:
        gain = torch.as_tensor(archive['late_time_gain'], device=device)
    budget = sum(count for _, count in schedule)
    total, seconds = 0, 0.
    for high, count in schedule:
        band = out / f'band_{high}'
        band.mkdir(exist_ok=True)
        survey = imaging.make_survey(data, config, data[f'wavelet_{high}'])
        model = ScaledGrid(velocity, data['rho'], config, scale, device)
        observation = imaging.SeismicData(survey)
        observation.data = {'p': data[f'p_{high}']}
        optimizer = torch.optim.Adam(model.parameters(), lr=8.)
        optimizer.register_step_post_hook(model.after_update)
        def lr_multiplier(step, offset=total):
            """输入段内步号；输出原40m全局8→4余弦倍率，无量纲。"""
            return (6. + 2. * math.cos(math.pi * (offset + step) / budget)) / 8.
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
        tv_scale = original_recipe['band_tv_scales'][str(high)]
        fwi = coarse.DistributedScaledFWI(propagator=coarse.make_fast_propagator(model, survey, device, config),
                    model=model, optimizer=optimizer, scheduler=scheduler, loss_fn=LateWeightedL2(config['dt_s'], gain),
                    obs_data=observation, gradient_processor=imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=True),
                    regularization_fn=ScaledTV(tv_scale), regularization_weights_x=[1., 0.], regularization_weights_z=[.25, 0.],
                    waveform_normalize=False, cache_result=True, cache_result_epoch=1)
        velocity, losses, elapsed = coarse.distributed_iterate(fwi, optimizer, scheduler, band, count, total, device, checkpoint_segments)
        total += len(losses)
        seconds += elapsed
        small.save_json(band / 'metrics.json', coarse.model_metrics(velocity, data, config))
        del fwi, model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
    pressure = coarse.predict(velocity, data, config, data['wavelet_5'], device)
    metrics = coarse.model_metrics(velocity, data, config)
    metrics.update(updates=total, wall_seconds=seconds, reused=False,
                   pressure_relative_rms=small.rms(pressure - data['p_5']) / small.rms(data['p_5']))
    small.save_npz(out / 'final.npz', vp=velocity, p_syn=pressure)
    small.save_json(out / 'metrics.json', metrics)


def prepare(root, device, smoke):
    """输入两个同预算40m终模；输出20m的共同8/11Hz观测、精确插值起点和参数指纹。"""
    if (root / 'config.json').is_file():
        _, config = load_data(root)
        if config['smoke'] != smoke:
            raise RuntimeError('模式不符')
        return
    old, old_config = hd.load_data(hd.ROOT)
    data = {key: old[key] for key in ('vp_true', 'rho', 'x_m', 'z_m', 'source_x', 'receiver_x', 'offset_m', 'stage1_mask', 't')}
    config = dict(old_config)
    for key in ('coarse_inputs', 'bands', 'pml_qc', 'data_sha256'):
        config.pop(key, None)
    boundary = read_json(root / 'boundary_qc.json')
    if not boundary['passed']:
        raise RuntimeError('边界门槛未通过')
    verify_inputs(boundary['inputs'])
    config.update(boundary['selected'])
    config.update(smoke=smoke, schedule=[[8, 1 if smoke else 60], [11, 1 if smoke else 80]],
                  tv_target_deep_ratio=.0125, tv_coefficient_cap=1.5, tv_taper_start_m=2800., tv_taper_bottom=.25,
                  illumination_span=80, illumination_support_radius_m=1600., lr_start=8., lr_end=1.5,
                  late_gain='1+4*clip((t-1)/3.8,0,1)**2; cap=5 after 4.8s',
                  depth_scale=depth_scale(old_config).ravel().tolist())
    config.pop('tv_ratio_interval', None)
    input_paths = [hd.ROOT / 'data.npz', hd.ROOT / 'config.json', root / 'boundary_qc.json']
    coarse_data, _ = coarse.load_data(coarse.ROOT)
    for source in SOURCES:
        folder = root / 'coarse40' / source
        metrics = read_json(folder / 'metrics.json')
        if not smoke and metrics['updates'] != 150:
            raise RuntimeError('正式粗网格两组必须各150轮')
        with np.load(folder / 'final.npz') as archive:
            data[f'vp_start_{source}'] = hd.interpolate_velocity(archive['vp'], coarse_data['z_m'], coarse_data['x_m'], data['z_m'], data['x_m'])
        input_paths += [folder / 'final.npz', folder / 'recipe.json', folder / 'metrics.json']
        reference_path = folder / 'reference.json'
        if reference_path.is_file():
            reference = read_json(reference_path)
            verify_inputs(reference['inputs'])
            input_paths += [reference_path] + [Path(name) for name in reference['inputs']]
    data['vp_init'] = data['vp_start_dip_ws_duot']
    if smoke:
        indices = np.round(np.linspace(0, len(data['source_x']) - 1, 6)).astype(int)
        data = coarse.shard_data(data, indices)
        receiver_indices = np.round(np.linspace(0, len(data['receiver_x']) - 1, 64)).astype(int)
        data['receiver_x'] = data['receiver_x'][receiver_indices]
        data['offset_m'] = data['offset_m'][:, receiver_indices]
        data['stage1_mask'] = data['stage1_mask'][:, receiver_indices]
    config.update(shots=len(data['source_x']), receivers=len(data['receiver_x']), inputs=fingerprint(input_paths))
    full_pressure = predict(data['vp_true'], data, config, old['wavelet_11'], device)
    gain = 1. / small.rms(full_pressure)
    config['bands'] = {}
    for high in (8, 11):
        if high == 11:
            wavelet, pressure = old['wavelet_11'], full_pressure
        else:
            sos = butter(8, high, fs=1. / config['dt_s'], btype='lowpass', output='sos')
            wavelet = sosfilt(sos, old['wavelet_11'])
            pressure = sosfilt(sos, full_pressure, axis=1).astype(np.float32)
        replay = predict(data['vp_true'], data, config, wavelet, device)
        error = small.rms(replay - pressure) / small.rms(pressure)
        if error >= 1.e-4:
            raise RuntimeError(f'{high}Hz回放失败：{error}')
        config['bands'][str(high)] = dict(old_config['bands'][str(high)], replay_relative_error=error)
        data[f'p_{high}'], data[f'wavelet_{high}'] = pressure * gain, wavelet * gain
        print(f'{high} Hz新算子回放误差 {error:.3g}', flush=True)
    config['pressure_scale_relative_to_old_wavelet'] = gain
    small.save_npz(root / 'data.npz', **data)
    config['data_sha256'] = small.sha256(root / 'data.npz')
    small.save_json(root / 'config.json', config)


def tv_gradient(velocity, config, coefficient):
    """输入Vp(m/s)及无量纲系数；返回TV标量及对物理Vp的float64梯度。"""
    tensor = torch.tensor(velocity, dtype=torch.float64, requires_grad=True)
    value = DepthTaperTV(config, coefficient)(tensor)
    value.backward()
    return float(value.detach()), tensor.grad.numpy()


def measure_gradient(velocity, data, config, high, device, segments):
    """输入物理速度与频段；输出晚时数据损失、原始物理Vp梯度和前向照明。"""
    model = ScaledGrid(velocity, data['rho'], config, depth_scale(config), device)
    survey = imaging.make_survey(data, config, data[f'wavelet_{high}'])
    prop = make_propagator(model, survey, device, config)
    result = prop.forward(checkpoint_segments=segments)
    loss_fn = LateWeightedL2(config['dt_s'], torch.as_tensor(late_gain(data['t']), device=device))
    observed = torch.as_tensor(data[f'p_{high}'], device=device)
    loss = loss_fn.forward(result['p'], observed)
    loss.backward()
    measurement = (float(loss.detach()), model.vp.grad.detach().cpu().numpy().copy(), result['forward_wavefield_p'].cpu().numpy().copy())
    del model, prop, result, loss
    gc.collect()
    torch.cuda.empty_cache()
    return measurement


def ratios(data_gradient, tv_grad, data):
    """输入同尺度原始梯度；输出中心区浅/中/深及底部500m的TV/数据RMS比（无量纲）。"""
    columns = (data['x_m'] >= 7000.) & (data['x_m'] < 11000.)
    result = {}
    for name, low, high in (('shallow', 500., 1500.), ('middle', 1500., 2500.), ('deep', 2500., 3501.), ('bottom500', 3000., 3501.)):
        mask = np.ix_((data['z_m'] >= low) & (data['z_m'] < high), columns)
        result[name] = small.rms(tv_grad[mask]) / max(small.rms(data_gradient[mask]), 1.e-30)
    return result


def fast_qc(root, device, segments):
    """输入归档；检验数据/带深度权TV/参数链方向导数，并冻结两组共同TV系数及梯度诊断。"""
    data, config = load_data(root)
    folder = root / 'fast_qc'
    folder.mkdir(exist_ok=True)
    identity = fingerprint([root / 'data.npz', root / 'config.json', Path(__file__)])
    if (folder / 'summary.json').is_file():
        if read_json(folder / 'summary.json')['inputs'] != identity:
            raise RuntimeError('QC之后配置变化')
        return
    reference = data['vp_start_dip_ws_duot']
    _, gradient, _ = measure_gradient(reference, data, config, 11, device, segments)
    # 真值只用于独立检验TV导数，训练系数仅由共同40m Stage2参考模型标定。
    _, unit_tv_grad = tv_gradient(data['vp_true'], config, 1.)
    checks = {}
    loss_fn = LateWeightedL2(config['dt_s'], torch.as_tensor(late_gain(data['t']), device=device))
    observed = torch.as_tensor(data['p_11'], device=device)
    for name in ('l2', 'smooth_tv', 'scaled_grid'):
        grad = unit_tv_grad if name == 'smooth_tv' else gradient
        scale = depth_scale(config) if name == 'scaled_grid' else np.ones((config['nz'], 1), dtype=np.float32)
        grad_parameter = grad * scale
        direction = np.zeros_like(grad_parameter)
        direction[20:-10, 8:-8] = grad_parameter[20:-10, 8:-8]
        direction /= max(np.abs(direction).max(), 1.e-30)
        analytic = float(np.sum(grad_parameter * direction, dtype=np.float64))
        base = data['vp_true'] if name == 'smooth_tv' else reference
        values = []
        for sign in (-1., 1.):
            velocity = base + sign * direction * scale
            if name == 'smooth_tv':
                value, _ = tv_gradient(velocity, config, 1.)
            else:
                pressure = predict(velocity, data, config, data['wavelet_11'], device)
                value = float(loss_fn.forward(torch.as_tensor(pressure, device=device), observed))
            values.append(value)
        numerical = (values[1] - values[0]) / 2.
        error = abs(numerical - analytic) / max(abs(analytic), 1.e-30)
        checks[name] = dict(autodiff=analytic, finite_difference=numerical, relative_error=error, step_m_s=1.)
        print(f'中心差分 {name}: {checks[name]}', flush=True)
    small.save_json(folder / 'finite_difference.json', checks)
    if any(not np.isfinite(check['relative_error']) or check['relative_error'] >= .01 for check in checks.values()):
        raise RuntimeError('中心差分未达到1%门槛')
    weights, diagnostics, gradients = {}, {}, {}
    _, unit_tv_grad = tv_gradient(reference, config, 1.)
    for high in (8, 11):
        _, data_gradient, _ = measure_gradient(reference, data, config, high, device, segments)
        unit_ratio = ratios(data_gradient, unit_tv_grad, data)['deep']
        coefficient = min(config['tv_coefficient_cap'], config['tv_target_deep_ratio'] / max(unit_ratio, 1.e-30))
        weights[str(high)] = dict(final_weight=coefficient, unit_deep_ratio=unit_ratio, cap=config['tv_coefficient_cap'])
        for source in SOURCES:
            velocity = data[f'vp_start_{source}']
            if source == 'dip_ws_duot':
                raw = data_gradient
            else:
                _, raw, _ = measure_gradient(velocity, data, config, high, device, segments)
            _, tv_grad = tv_gradient(velocity, config, coefficient)
            diagnostics[f'{source}_{high}'] = ratios(raw, tv_grad, data)
            gradients[f'{source}_{high}_data'] = raw
            gradients[f'{source}_{high}_tv'] = tv_grad
        print(f'{high}Hz共同TV系数 {coefficient:.6g}；梯度比 {diagnostics}', flush=True)
    small.save_npz(folder / 'gradients.npz', **gradients)
    small.save_json(folder / 'summary.json', dict(inputs=identity, finite_difference=checks, tv_weights=weights,
                    gradient_ratios=diagnostics, calibration_reference='40m WS Stage2 interpolated; shared by both sources',
                    ratio_definition='raw physical Vp RMS TV/data gradient before illumination preconditioning'))


def make_fwi(velocity, data, config, qc, high, offset, device):
    """输入SI模型及全局步号；输出固定新配方FWI、Adam与全局余弦调度器。"""
    model = ScaledGrid(velocity, data['rho'], config, depth_scale(config), device)
    survey = imaging.make_survey(data, config, data[f'wavelet_{high}'])
    observation = imaging.SeismicData(survey)
    observation.data = {'p': data[f'p_{high}']}
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr_start'])
    optimizer.register_step_post_hook(model.after_update)
    budget = sum(count for _, count in config['schedule'])
    def lr_multiplier(step):
        """输入段内步号；输出跨频段连续8→1.5学习率的无量纲倍率。"""
        rate = config['lr_end'] + .5 * (config['lr_start'] - config['lr_end']) * (1. + math.cos(math.pi * (offset + step) / budget))
        return rate / config['lr_start']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    gain = torch.as_tensor(late_gain(data['t']), device=device)
    fwi = coarse.DistributedScaledFWI(propagator=make_propagator(model, survey, device, config), model=model,
            optimizer=optimizer, scheduler=scheduler, loss_fn=LateWeightedL2(config['dt_s'], gain), obs_data=observation,
            gradient_processor=PhysicalIllumination(config),
            regularization_fn=DepthTaperTV(config, qc['tv_weights'][str(high)]['final_weight']),
            regularization_weights_x=[.25, 0.], regularization_weights_z=[.25, 0.],
            waveform_normalize=False, cache_result=True, cache_result_epoch=1)
    return fwi, optimizer, scheduler


def run(root, source, device, segments):
    """输入同预算粗网格起点；执行细网格8/11Hz，5轮原子检查点、每段梯度诊断和终模。"""
    data, config = load_data(root)
    qc = read_json(root / 'fast_qc/summary.json')
    verify_inputs(qc['inputs'])
    if any(check['relative_error'] >= .01 for check in qc['finite_difference'].values()):
        raise RuntimeError('梯度门槛未通过')
    out = root / 'runs' / source
    out.mkdir(parents=True, exist_ok=True)
    recipe = dict(source=source, inputs=fingerprint([root / 'data.npz', root / 'config.json', root / 'fast_qc/summary.json', Path(__file__)]),
                  coarse_inputs=config['inputs'], schedule=config['schedule'], checkpoint_segments=segments,
                  tv_weights=qc['tv_weights'], depth_scale=config['depth_scale'], late_gain=config['late_gain'],
                  illumination_span=80, tv_depth_taper=[2800., 3500., 1., .25],
                  learning_rate=[8., 1.5], scheduler='global cosine; fresh Adam per band')
    validate_recipe(out / 'recipe.json', recipe)
    if (out / 'metrics.json').is_file():
        return
    velocity = data[f'vp_start_{source}']
    total, seconds = 0, 0.
    for high, count in config['schedule']:
        band = out / f'band_{high}'
        band.mkdir(exist_ok=True)
        fwi, optimizer, scheduler = make_fwi(velocity, data, config, qc, high, total, device)
        velocity, losses, elapsed = coarse.distributed_iterate(fwi, optimizer, scheduler, band, count, total, device, segments)
        total += len(losses)
        seconds += elapsed
        del fwi, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        _, raw_gradient, _ = measure_gradient(velocity, data, config, high, device, segments)
        tv_value, regularization_gradient = tv_gradient(velocity, config, qc['tv_weights'][str(high)]['final_weight'])
        metrics = coarse.model_metrics(velocity, data, config)
        metrics.update(updates=len(losses), global_update=total, native_loss_increases=int((np.diff(losses) > 0).sum()),
                       tv_value=tv_value, gradient_ratios=ratios(raw_gradient, regularization_gradient, data))
        small.save_json(band / 'metrics.json', metrics)
        small.save_npz(band / 'gradients.npz', data_gradient=raw_gradient, tv_gradient=regularization_gradient)
    pressure = predict(velocity, data, config, data['wavelet_11'], device)
    metrics = coarse.model_metrics(velocity, data, config)
    metrics.update(updates=total, wall_seconds=seconds, pressure_relative_rms=small.rms(pressure - data['p_11']) / small.rms(data['p_11']))
    metrics['pressure_by_time'] = {}
    for low, high in ((0., 2.), (2., 4.8), (4.8, 6.)):
        mask = (data['t'] >= low) & (data['t'] < high)
        metrics['pressure_by_time'][f'{low:g}_{high:g}_s'] = small.rms(pressure[:, mask] - data['p_11'][:, mask]) / small.rms(data['p_11'][:, mask])
    small.save_npz(out / 'final.npz', vp=velocity, p_syn=pressure)
    small.save_json(out / 'metrics.json', metrics)


def bench_worker(root, source, device, segments):
    """输入重算段数；输出一次预热和两次更新的稳态s/it与峰值显存bytes，不写训练检查点。"""
    data, config = load_data(root)
    qc = read_json(root / 'fast_qc/summary.json')
    fwi, _, _ = make_fwi(data[f'vp_start_{source}'], data, config, qc, 11, 0, device)
    durations, peak = [], 0
    for index in range(3):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        fwi.forward(iteration=1, start_iter=index, batch_size=fwi.propagator.src_n, checkpoint_segments=segments)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - begin
        peak = max(peak, torch.cuda.max_memory_allocated(device))
        if index:
            durations.append(elapsed)
        for field in ('iter_vp', 'iter_rho', 'iter_loss', 'cache_iter_index', 'iter_vp_grad'):
            getattr(fwi, field).clear()
    result = dict(checkpoint_segments=segments, seconds_per_iteration=float(np.median(durations)),
                  peak_allocated_bytes=peak, measured_steps=2, inputs=fingerprint([root / 'config.json', Path(__file__)]))
    small.save_json(root / 'bench' / f'ckpt{segments}.json', result)


def bench(root, source, device, smoke):
    """输入源与设备；独立子进程测4/8/12段显存和耗时，输出单卡模式A推荐。"""
    folder = root / 'bench'
    folder.mkdir(exist_ok=True)
    results = []
    for segments in (4, 8, 12):
        path = folder / f'ckpt{segments}.json'
        if not path.is_file():
            command = [sys.executable, '-u', str(Path(__file__).resolve()), 'bench', '--bench-worker', '--out', str(root),
                       '--source', source, '--device', device, '--checkpoint-segments', str(segments)]
            if smoke:
                command.append('--smoke')
            with (folder / f'ckpt{segments}.log').open('w') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                print(f'测速ckpt={segments}失败，退出码{result.returncode}', flush=True)
                continue
        measurement = read_json(path)
        verify_inputs(measurement['inputs'])
        results.append(measurement)
        print(f'单卡测速 {measurement}', flush=True)
    if not results:
        raise RuntimeError('无可用测速档位')
    selected = min(results, key=lambda row: row['seconds_per_iteration'])
    small.save_json(folder / 'summary.json', dict(results=results, recommended_mode_a=selected))


def report(root):
    """输入完成的归档；输出统一20m真值口径的误差、底部偏差、谱诊断、历史图和一致性门槛。"""
    data, config = load_data(root)
    truth = data['vp_true']
    cases = [('True 20m', truth), ('40m Stage2 WS', data['vp_start_dip_ws_duot'])]
    with np.load(hd.ROOT / 'runs/dip_ws_duot/final.npz') as archive:
        cases.append(('Previous HD WS', archive['vp']))
    summary = dict(config=config, references={}, runs={})
    for label, velocity in cases[1:]:
        summary['references'][label] = coarse.model_metrics(velocity, data, config)
    histories, recipes = {}, {}
    for source in SOURCES:
        folder = root / 'runs' / source
        if not (folder / 'metrics.json').is_file():
            continue
        with np.load(folder / 'final.npz') as archive:
            velocity = archive['vp']
        cases.append((f'Incremental {source}', velocity))
        metrics = read_json(folder / 'metrics.json')
        metrics['deep_high_wavenumber'] = hd.spectrum_metrics(velocity, truth, data['x_m'], data['z_m'])
        summary['runs'][source] = metrics
        recipe = read_json(folder / 'recipe.json')
        verify_inputs(recipe['inputs'])
        recipes[source] = True
        for high, count in config['schedule']:
            with np.load(folder / f'band_{high}/history.npz') as archive:
                velocities, losses = archive['vp_m_s'], archive['loss_before_update']
                histories[f'{source}_{high}'] = bool(len(losses) == count and np.isfinite(losses).all() and np.isfinite(velocities).all()
                                                  and velocities.min() >= 1399.999 and velocities.max() <= 4800.001)
    center = (data['x_m'] >= 7000.) & (data['x_m'] < 11000.)
    lines = ['# Marmousi-2 incremental refinement', '',
             'Both origins: Stage1 150 + coarse Stage2 150 + fine Stage2 140 updates (smoke budgets excluded).',
             'Previous HD is a historical reference with different budgets and regularization, not a single-factor ablation.', '',
             '| Model | Full RMSE m/s | Center RMSE m/s | Center SSIM | Center deep RMSE m/s |', '|---|---:|---:|---:|---:|']
    summary['subdepth'] = {}
    for label, velocity in cases[1:]:
        metric = coarse.model_metrics(velocity, data, config)
        lines.append(f"| {label} | {metric['full']['rmse_m_s']:.2f} | {metric['center']['rmse_m_s']:.2f} | {metric['center']['ssim']:.5f} | {metric['center']['deep_rmse_m_s']:.2f} |")
        summary['subdepth'][label] = {}
        for low, high in ((500,1500),(1500,2200),(2200,2600),(2600,3000),(3000,3300),(3300,3501)):
            mask = np.ix_((data['z_m'] >= low) & (data['z_m'] < high), center)
            error = velocity[mask] - truth[mask]
            summary['subdepth'][label][f'{low}_{min(high,3500)}'] = dict(rmse_m_s=small.rms(error), bias_m_s=float(error.mean()))
    lines += ['', '| Model | 3000–3300 RMSE / bias m/s | 3300–3500 RMSE / bias m/s |', '|---|---:|---:|']
    for label, rows in summary['subdepth'].items():
        first, last = rows['3000_3300'], rows['3300_3500']
        lines.append(f"| {label} | {first['rmse_m_s']:.2f} / {first['bias_m_s']:.2f} | {last['rmse_m_s']:.2f} / {last['bias_m_s']:.2f} |")
    (root / 'metrics_table.md').write_text('\n'.join(lines) + '\n')
    small.save_json(root / 'summary.json', summary)
    plt = small.plt
    x, z = data['x_m'], data['z_m']
    for filename, zoom in (('velocity_comparison.png', False), ('deep_zoom_comparison.png', True)):
        rows = z >= 2000. if zoom else np.ones(len(z), dtype=bool)
        columns = (x >= 6000.) & (x <= 12000.) if zoom else np.ones(len(x), dtype=bool)
        mask = np.ix_(rows, columns)
        extent = [x[columns][0], x[columns][-1], z[rows][-1], z[rows][0]]
        fig, axes = plt.subplots(2, len(cases), figsize=(3.5 * len(cases), 6), layout='constrained')
        for col, (label, velocity) in enumerate(cases):
            axes[0, col].imshow(velocity[mask], extent=extent, vmin=1400, vmax=4800, cmap='jet', aspect='auto')
            axes[1, col].imshow((velocity - truth)[mask], extent=extent, vmin=-1000, vmax=1000, cmap='seismic', aspect='auto')
            axes[0, col].set_title(label)
            axes[1, col].set_xlabel('x (m)')
        axes[0, 0].set_ylabel('z (m); Vp m/s')
        axes[1, 0].set_ylabel('z (m); error m/s')
        fig.savefig(root / filename, dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), layout='constrained')
    for ax, location in zip(axes, (8000., 9000., 10000.)):
        column = int(np.argmin(abs(x - location)))
        for label, velocity in cases:
            ax.plot(velocity[:, column], z, label=label)
        ax.invert_yaxis()
        ax.set_title(f'x={x[column]:g}m')
        ax.set_xlabel('Vp (m/s)')
    axes[0].legend(fontsize=6)
    fig.savefig(root / 'center_profiles.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout='constrained')
    for source in SOURCES:
        snapshots = [data[f'vp_start_{source}']]
        for high, _ in config['schedule']:
            path = root / 'runs' / source / f'band_{high}/history.npz'
            if path.is_file():
                with np.load(path) as archive:
                    snapshots.extend(archive['vp_m_s'])
        for ax, (low, high) in zip(axes, ((500,1500),(1500,2500),(2500,3501),(3000,3501))):
            mask = np.ix_((z >= low) & (z < high), center)
            errors = [small.rms(velocity[mask] - truth[mask]) for velocity in snapshots]
            ax.plot(np.arange(len(errors)), errors, label=source)
            ax.set_title(f'{low}–{min(high,3500)}m')
            ax.set_xlabel('Fine-grid update')
            ax.set_ylabel('RMSE (m/s)')
            ax.legend()
    fig.savefig(root / 'depth_rmse_history.png', dpi=180)
    plt.close(fig)
    qc = read_json(root / 'fast_qc/summary.json')
    frozen_changes = []
    manifest = ROOT / 'logs/frozen_manifest.json'
    for filename, expected in read_json(manifest).items():
        if small.sha256(Path(filename)) != expected:
            frozen_changes.append(filename)
    gates = dict(both_runs_complete=len(summary['runs']) == 2, histories_complete_finite_bounded=bool(histories) and all(histories.values()),
                 recipes_consistent=len(recipes) == 2 and all(recipes.values()),
                 finite_difference=all(row['relative_error'] < .01 for row in qc['finite_difference'].values()),
                 replay=all(row['replay_relative_error'] < 1.e-4 for row in config['bands'].values()),
                 ppw=all(row['bound_min_points_per_wavelength'] >= 6. for row in config['bands'].values()),
                 boundary=read_json(root / 'boundary_qc.json')['passed'],
                 tv_coefficients_capped=all(0. <= row['final_weight'] <= 1.5 for row in qc['tv_weights'].values()),
                 original_files_unchanged=not frozen_changes,
                 coarse_budget_equal=all(read_json(root / 'coarse40' / source / 'metrics.json')['updates'] == 150 for source in SOURCES) if not config['smoke'] else True)
    small.save_json(root / 'validation.json', dict(gates=gates, histories=histories, frozen_changes=frozen_changes,
                    smoke=config['smoke'], note='Numerical consistency is not evidence of improved model recovery.'))
    if not all(gates.values()):
        raise RuntimeError(f'增量报告门槛失败：{gates}')
    print(f'增量报告完成：{gates}', flush=True)


def main():
    """解析独立实验入口；单卡每源配文件锁，支持模式A双卡各跑一源，禁止写入历史目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('coarse', 'boundary-qc', 'prepare', 'fast-qc', 'bench', 'run', 'report'))
    parser.add_argument('--source', choices=SOURCES, default='dip_ws_duot')
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--checkpoint-segments', type=int, default=8)
    parser.add_argument('--bench-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = (args.out or (ROOT / 'smoke' if args.smoke else ROOT)).resolve()
    if root != ROOT.resolve() and ROOT.resolve() not in root.parents:
        parser.error('输出必须位于独立增量目录内')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('本入口使用模式A：每张卡单进程各跑一源')
    torch.set_num_threads(4)
    if args.stage in ('coarse', 'run'):
        folder = root / ('coarse40' if args.stage == 'coarse' else 'runs') / args.source
    elif args.bench_worker:
        folder = root / 'bench' / f'worker_{args.checkpoint_segments}'
    else:
        folder = root
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage in ('fast-qc', 'bench', 'run', 'report'):
            if read_json(root / 'config.json')['smoke'] != args.smoke:
                raise RuntimeError('--smoke与归档不符')
        if args.stage == 'coarse':
            coarse_stage(root, args.source, args.device, args.smoke, args.checkpoint_segments)
        elif args.stage == 'boundary-qc':
            boundary_qc(root, args.device)
        elif args.stage == 'prepare':
            prepare(root, args.device, args.smoke)
        elif args.stage == 'fast-qc':
            fast_qc(root, args.device, args.checkpoint_segments)
        elif args.stage == 'bench':
            if args.bench_worker:
                bench_worker(root, args.source, args.device, args.checkpoint_segments)
            else:
                bench(root, args.source, args.device, args.smoke)
        elif args.stage == 'run':
            run(root, args.source, args.device, args.checkpoint_segments)
        elif args.stage == 'report':
            report(root)


if __name__ == '__main__':
    main()
