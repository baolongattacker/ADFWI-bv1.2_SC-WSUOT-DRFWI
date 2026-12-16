"""WS-dUOT Step 1 波形级验收，无二维波场求解。"""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

DRFWI = Path(__file__).resolve().parents[1] / "examples" / "DR-FWI"
sys.path.insert(0, str(DRFWI))

from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT, Misfit_WS_dUOT_PerBand
from workflow.config import _validate_hybrid, _validate_ws_config, load_config
from workflow.engine import _first_step
from workflow.model_loss import (
    StageLoss,
    _build_ws_misfit,
    backward_hybrid_start,
    calibrate_hybrid,
    hybrid_gradient_metrics,
    hybrid_multiplier,
    objective,
    resolve_ws_params,
)


DT = 0.005
NT = 211
FREQUENCIES = (3., 5., 7.5)
WS = dict(frequencies=list(FREQUENCIES), J=4, epsilon=0.015, rho=0.28, time_bin=11,
          max_iter=1024, chunk_size=7)


def pressures(dtype=torch.float64):
    t = torch.arange(NT, dtype=dtype)[None, :, None] * DT
    offset = torch.tensor([0., .02, -.03], dtype=dtype)
    center = .39 + offset + torch.arange(2, dtype=dtype)[:, None, None] * .07
    x = t - center
    y = x - .069
    obs = torch.cos(36 * x) * torch.exp(-x.square() / .028)
    syn = torch.cos(36 * y) * torch.exp(-y.square() / .028) * (1 + 5 * offset)
    return syn, obs


def loss_and_gradient(loss, syn, obs):
    x = syn.detach().requires_grad_()
    value = loss(x, obs)
    return value.detach(), torch.autograd.grad(value, x)[0]


def relative_error(value, reference):
    return float((value - reference).norm() / reference.norm())


def check_waveform_fd(fn, syn, obs):
    value, gradient = loss_and_gradient(fn, syn, obs)
    assert bool(torch.isfinite(value))
    direction = gradient / gradient.norm()
    step = 2e-5
    numeric = (fn(syn + step * direction, obs) - fn(syn - step * direction, obs)) / (2 * step)
    analytic = (gradient * direction).sum()
    assert relative_error(numeric, analytic) < 1e-6


@pytest.mark.parametrize("dtype,tolerance", [(torch.float64, 1e-10), (torch.float32, 1e-5)])
def test_symmetric_self_matches_loss_and_gradient_and_converges_faster(dtype, tolerance):
    syn, obs = pressures(dtype)
    cfg = dict(WS, tolerance=tolerance, relative_tolerance=True, cache_observed=True)
    old = _build_ws_misfit(DT, NT, 8.5, None, cfg)
    symmetric = _build_ws_misfit(DT, NT, 8.5, None, dict(cfg, symmetric_self=True))
    old_value, old_gradient = loss_and_gradient(old, syn, obs)
    value, gradient = loss_and_gradient(symmetric, syn, obs)
    assert relative_error(value, old_value) < 1e-6
    assert relative_error(gradient, old_gradient) < 1e-5
    again, again_gradient = loss_and_gradient(symmetric, syn, obs)
    assert torch.equal(again, value)
    assert torch.equal(again_gradient, gradient)
    assert symmetric.observation_cache_hits == 1
    symmetric.symmetric_self = False
    loss_and_gradient(symmetric, syn, obs)
    assert symmetric.observation_cache_misses == 2

    with torch.no_grad():
        times = old._bin_times(NT, obs.device, dtype)
        cost = .5 * (times[:, None] - times[None, :]).square()
        mass = old._prepare_observed(obs)["weights"][:7]
        old.last_iterations = symmetric.last_iterations = None
        expected = old._transport_cost_core(mass, mass, cost, "reference")
        actual = symmetric._transport_cost_symmetric_core(mass, cost, "symmetric")
    assert symmetric.last_iterations < old.last_iterations / 2
    assert relative_error(actual, expected) < 1e-6


def test_symmetric_self_reports_full_residual_and_falls_back_for_asymmetric_cost():
    a = torch.tensor([[.6, .4]], dtype=torch.float64)
    cost = torch.tensor([[0., .01], [.01, 0.]], dtype=a.dtype)
    ws = Misfit_WS_dUOT(DT, epsilon=.015, rho=.28, max_iter=1)
    mapped = -(ws.rho / (ws.rho + ws.epsilon)) * ws.epsilon * torch.logsumexp(
        a.log()[:, None, :] - cost / ws.epsilon, dim=-1,
    )
    residual = float(mapped.abs().max())
    ws.tolerance = residual * .75
    with pytest.raises(RuntimeError, match="Sinkhorn 未收敛"):
        ws._transport_cost_symmetric_core(a, cost, "single step")
    ws.tolerance = residual
    ws._transport_cost_symmetric_core(a, cost, "single step")
    assert ws.last_residual == residual

    cost[0, 1] += .004
    ws.max_iter = 512
    ws.tolerance = 1e-12
    with patch.object(ws, "_transport_cost_core", wraps=ws._transport_cost_core) as fallback:
        ws._transport_cost_symmetric_core(a, cost, "asymmetric", include_mass_product=False)
    fallback.assert_called_once_with(a, a, cost, "asymmetric", include_mass_product=False)


def test_per_band_shared_scales_reproduce_legacy_grouping():
    syn, obs = pressures()
    options = dict(WS, dt=DT, relative_tolerance=True, pre_trace_normalize=True,
                   trace_mask=[[True, False, True], [True, True, True]],
                   trace_weights=[[1., .4, .2], [.4, 1., .5]], total_shots=2,
                   cache_observed=True)
    multi = Misfit_WS_dUOT(**options)
    per_band = Misfit_WS_dUOT_PerBand([dict(options, frequencies=(freq,)) for freq in FREQUENCIES])
    ids = [1, 0]
    expected, expected_grad = loss_and_gradient(lambda a, b: multi(a, b, ids), syn[ids], obs[ids])
    value, grad = loss_and_gradient(lambda a, b: per_band(a, b, ids), syn[ids], obs[ids])
    torch.testing.assert_close(value, expected, rtol=1e-12, atol=0)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=0)
    assert per_band.last_iterations == multi.last_iterations
    assert per_band.last_residual == multi.last_residual
    assert per_band.last_relative_residual == multi.last_relative_residual
    with pytest.raises(ValueError, match="trace_normalize=True"):
        Misfit_WS_dUOT_PerBand([dict(options, frequencies=(3.,), trace_normalize=True)])


def test_per_band_independent_calibration_and_waveform_gradient():
    cfg = dict(per_band_matched=True, frequencies=list(FREQUENCIES), rho_ref=.035,
               epsilon_ref=.004, tolerance=1e-12, relative_tolerance=True,
               symmetric_self=True, cache_observed=True, max_iter=2048)
    params = resolve_ws_params(DT, NT, 8.5, cfg)
    assert json.loads(json.dumps(params))["frequencies"] == list(FREQUENCIES)
    assert len({b["time_bin"] for b in params["bands"]}) == 3
    for freq, band in zip(FREQUENCIES, params["bands"]):
        assert band["frequencies"] == (freq,)
        assert band["rho"] == .035 * (12. / freq) ** 2
        assert band["epsilon"] == .004 * (12. / freq) ** 2
        assert band["time_bin"] == round(.025 * (12. / freq) / DT)

    syn, obs = pressures()
    loss = _build_ws_misfit(DT, NT, 8.5, None, cfg)
    actual = loss.trace_losses(syn, obs)
    expected = torch.stack([Misfit_WS_dUOT(DT, **band).trace_losses(syn, obs)
                            for band in params["bands"]]).mean(dim=0)
    assert torch.equal(actual, expected)
    assert loss.last_iterations == max(b.last_iterations for b in loss.bands)
    assert loss.last_residual == max(b.last_residual for b in loss.bands)
    assert loss.last_relative_residual == max(b.last_relative_residual for b in loss.bands)
    check_waveform_fd(loss, syn, obs)
    assert all(b.observation_cache_hits for b in loss.bands)
    loss.clear_observation_cache(reset_stats=True)
    assert all(not b._observation_cache and b.observation_cache_hits == b.observation_cache_misses == 0
               for b in loss.bands)


@pytest.mark.parametrize("normalize_mass", [False, True])
def test_ws_l2_reuses_exact_ws_duot_features_and_waveform_gradient(normalize_mass):
    syn, obs = pressures()
    taper = np.linspace(.85, 1., NT)
    mask = np.array([[True, True, True], [False, True, True]])
    direct = np.full(syn.shape, .013, dtype=np.float32)
    obs[0, :, 2] = torch.from_numpy(direct[0, :, 2])
    kwargs = dict(dt_s=DT, nt=NT, band=8.5, taper=taper, mask=mask, device="cpu",
                  subtract_direct=True, direct_all=direct,
                  ws_config=dict(WS, normalize_mass=normalize_mass, cache_observed=True))
    l2 = StageLoss("ws_l2", **kwargs)
    duot = StageLoss("ws_duot", **kwargs)
    ids = [1, 0]
    with patch.object(duot.ws, "divergence", wraps=duot.ws.divergence) as transport:
        duot.forward(syn[ids], obs[ids], ids)
    a, b, _ = transport.call_args.args
    trace_values = .5 * (a - b).square().sum(dim=-1).reshape(-1, len(FREQUENCIES)).mean(dim=-1)
    effective_mask = torch.tensor([[False, True, True], [True, True, False]])
    expected = trace_values.new_zeros(effective_mask.shape).masked_scatter(effective_mask, trace_values).sum()
    with patch.object(l2.ws, "divergence", side_effect=AssertionError("WS-L2 不求解传输")):
        value, grad = loss_and_gradient(lambda x, y: l2.forward(x, y, ids), syn[ids], obs[ids])
    assert torch.equal(value, expected)
    assert grad[0, :, 0].count_nonzero() == 0
    assert grad[1, :, 2].count_nonzero() == 0
    assert not l2.sinkhorn
    check_waveform_fd(lambda x, y: l2.forward(x, y, ids), syn[ids], obs[ids])


@pytest.mark.parametrize("key,value", [
    ("relative_tolerance", 1), ("normalize_mass", "true"), ("symmetric_self", None),
    ("per_band_matched", 1), ("rho_ref", 0), ("epsilon_ref", float("inf")), ("bin_dt_ref", True),
])
def test_invalid_new_ws_config_fields(key, value):
    with pytest.raises(ValueError, match=key):
        _validate_ws_config({key: value})


def test_scale_override_conflicts_and_legacy_resolve():
    expected = dict(frequencies=(4.4, 6.4, 8.), J=8, epsilon=.013200543232231781,
                    rho=.3300135808057945, time_bin=69, amplitude_floor=1e-3,
                    mass_floor=1e-6, max_iter=512, tolerance=1e-5, chunk_size=128,
                    cache_observed=False, pre_trace_normalize=True, trace_normalize=False)
    assert resolve_ws_params(.001, 5501, [2.5, 8.5]) == expected
    overrides = dict(tolerance=2e-5, cache_observed=True, time_bin=10, epsilon=.018)
    assert resolve_ws_params(.001, 5501, [2.5, 8.5], overrides) == {**expected, **overrides}
    _validate_ws_config(dict(per_band_matched=True, relative_tolerance=True, normalize_mass=True,
                             symmetric_self=True, rho_ref=.035, epsilon_ref=.004, bin_dt_ref=.02))
    for key in ("J", "epsilon", "rho", "time_bin"):
        cfg = dict(per_band_matched=True, **{key: 1})
        with pytest.raises(ValueError, match="per_band_matched"):
            _validate_ws_config(cfg)
        with pytest.raises(ValueError, match="per_band_matched"):
            resolve_ws_params(DT, NT, 8.5, cfg)


def test_delayed_hybrid_gradient_metrics_and_first_step_without_propagation(tmp_path):
    calibration = dict(mode="grad_norm_ratio", target_ratio=.25, schedule=[0., 2.5])
    stage = dict(hybrid_calibration=calibration, updates=5)
    _validate_hybrid(stage, "hybrid")
    for schedule in ([0., 0.], [-.1, 2.5], [float("nan"), 2.5], [0., float("inf")]):
        with pytest.raises(ValueError, match="schedule"):
            _validate_hybrid(dict(hybrid_calibration=dict(calibration, schedule=schedule)), "hybrid")
    assert hybrid_multiplier(stage, 1) == 0.
    assert hybrid_multiplier(stage, 5) == 2.5
    cfg_path = DRFWI / "configs/marmousi_12p5m_dw/grid_stage1_ws_duot.yaml"
    config = load_config(cfg_path, training=True)
    config["training"].update(loss_type="hybrid", hybrid_calibration=calibration)
    path = tmp_path / "delayed.json"
    path.write_text(json.dumps(config))
    assert load_config(path, training=True)["training"]["hybrid_calibration"] == calibration

    # 用仿射波形代替二维传播器，测试真实的 Hybrid 标定和空 Adam 首步门禁。
    syn, obs = pressures()
    kwargs = dict(dt_s=DT, nt=NT, band=8.5, taper=np.ones(NT), mask=np.ones((2, 3), dtype=bool),
                  device="cpu", ws_config=WS)
    hybrid = StageLoss("hybrid", hybrid_weight=0., **kwargs)
    pure = StageLoss("ws_duot", **kwargs)
    network = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor([[1500.]], dtype=syn.dtype))])
    model = SimpleNamespace()

    def set_velocity():
        model.vp = network[0]
        return model.vp.detach().clone()

    model.forward = set_velocity
    set_velocity()
    tr = dict(batch_size=2, checkpoint_segments=1)

    def make_prop(model):
        def pressure(*, shot_index, checkpoint_segments):
            return {"p": (syn + (model.vp[0, 0] - 1500.) * (obs - syn) / 30.)[shot_index]}
        return SimpleNamespace(model=model, forward=pressure)

    prop = make_prop(model)
    before_pure = objective(prop, pure, obs, tr, backward=True)
    grad_pure = network[0].grad.detach().clone()
    network[0].grad = None
    previous = set_velocity()
    mask = torch.ones_like(previous, dtype=torch.bool)
    independent = SimpleNamespace(vp=previous.clone().requires_grad_())
    with patch("workflow.model_loss.operator", return_value=(make_prop(independent), None)):
        base, terms, gradients = calibrate_hybrid(
            dict(pml=dict(cells=16), training=tr), dict(case=None, pulse=None, bounds=None),
            stage, previous, hybrid, obs, mask, "cpu", 1,
        )
    before = backward_hybrid_start(prop, hybrid, stage, network, 0, base, terms, gradients)
    assert before == before_pure
    assert torch.equal(network[0].grad, grad_pure)
    metrics = dict(hybrid_gradient_metrics(gradients, mask, base), hybrid_lambda_base=base,
                   hybrid_schedule_multiplier=hybrid_multiplier(stage, 1),
                   hybrid_weight_effective=hybrid.hybrid_weight, loss_ws=terms[0],
                   loss_l2_peak_weighted=hybrid.hybrid_weight * terms[1])
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["loss_l2_peak_weighted"] == 0
    assert metrics["weighted_gradient_ratio_l2_over_ws"] == pytest.approx(.25)

    opt = torch.optim.Adam(network.parameters(), lr=.5)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10)
    _, result = _first_step(network, opt, scheduler, set_velocity,
                            lambda: objective(prop, hybrid, obs, tr, backward=False),
                            mask, previous, before, [.5], tmp_path)
    assert result["loss_after"] < before
    assert json.loads((tmp_path / "first_step_gate.json").read_text())["passed"]
