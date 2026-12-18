"""V4 关键数学性质。实际 12.5 m 六炮传播梯度在 prepare CUDA 门禁测量。"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import common as c
from run_v4 import resume_state, save_checkpoint


def test_prolong_synthetic_prevents_water_mixing():
    zc = np.array([0.0, 25.0, 50.0])
    xc = np.array([0.0, 25.0])
    zf = np.arange(0, 50.1, 12.5)
    xf = np.arange(0, 25.1, 12.5)
    old = np.array([[1500, 1500], [1900, 2100], [2300, 2500]], dtype=np.float32)
    water_coarse = old == 1500
    true = np.repeat(np.array([[1500, 1800, 2000, 2200, 2400]], dtype=np.float32).T, 3, axis=1)
    water_fine = c.water_mask(true, np.where(true == 1500, 1000, 2000))
    vp = c.prolong_velocity(old, water_coarse, true, water_fine, (zc, xc), (zf, xf))
    np.testing.assert_array_equal(vp[0], [1500, 1500, 1500])
    np.testing.assert_array_equal(vp[1], [1900, 2000, 2100])
    np.testing.assert_array_equal(vp[::2, ::2], old)


def test_native_model_geometry_and_dct():
    models, report, geom = c.load_models(c.source_paths())
    assert report["water_rows"] == 37 and report["coarse_water_rows"] == 19
    assert report["first_sediment_sample_m"] == [462.5, 462.5]
    assert geom["max_error_m"] == 0.0
    for start in report["starts"].values():
        assert start["water_max_difference_m_s"] == 0.0
        assert abs(start["parseval_difference_m2_s2"]) < 1e-8
    assert set(models["source_x_train"]).isdisjoint(models["source_x_holdout"])


def test_nondivisible_microbatch_loss_and_grad():
    rng = torch.Generator().manual_seed(1234)
    vp = torch.nn.Parameter(torch.randn((4, 7), generator=rng))
    latent = torch.randn((6, 4, 7), generator=rng)
    obs = torch.randn((6, 4, 7), generator=rng)
    obs[1, :, 1] = 0
    direct = torch.randn((6, 4, 7), generator=rng)
    taper = torch.tensor([1, 1, .5, 0]).view(1, -1, 1)
    peak = c.observation_peak(obs)
    assert peak[1, 0, 1] == 1

    class Operator:
        model = SimpleNamespace(vp=vp)

        def forward(self, shot_index, checkpoint_segments):
            return {"p": latent[shot_index] * vp}

    indices = np.array([5, 2, 0, 4, 1, 3])
    j6 = c.training_loss(Operator(), obs, direct, peak, taper, indices, 6, 32, backward=True)
    g6 = vp.grad.detach().clone()
    j4 = c.training_loss(Operator(), obs, direct, peak, taper, indices, 4, 32, backward=True)
    assert abs(j4-j6)/j6 < 1e-5
    assert c.relative_l2(vp.grad.numpy(), g6.numpy()) < 1e-5
    reference = 0.5 * c.DT * (((latent * vp - direct) * taper - obs) / peak).square().sum()
    torch.testing.assert_close(torch.tensor(j6), reference.detach())


def model_fixture():
    truth = torch.full((16, 30), 2000.)
    water = torch.zeros_like(truth, dtype=torch.bool)
    water[:3] = True
    truth[water] = 1500
    initial = truth.clone()
    initial[4:6, 4:8] = 1400
    initial[9:10, 4:8] = 4800
    vp = torch.nn.Parameter(initial)
    masks = dict(sediment=(~water).numpy())
    guard = c.make_guard(masks, torch.device("cpu"))
    gradient = torch.randn(vp.shape, generator=torch.Generator().manual_seed(1234))
    vp.grad = c.smooth_gradient(gradient, 3, (1.6, 2.4))
    return vp, truth, water, guard


def assert_states_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_states_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_states_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("stage", c.STAGES, ids=lambda stage: stage["name"])
def test_calibrate_and_accept_first_physical_update(stage):
    vp, truth, water, guard = model_fixture()
    before = vp.detach().clone()
    vp.grad = c.smooth_gradient(vp.grad, 3, stage["sigma_zx"])
    target = stage["first_rms_m_s"]
    calibration = c.calibrate(vp, truth, water, guard, target)
    assert torch.equal(vp, before)
    adam = c.make_adam(vp, calibration["lr"], calibration["eps"])
    scheduler = c.make_scheduler(adam, stage["steps"])
    delta, attempts = c.guarded_update(vp, truth, water, adam, scheduler, guard, 1, lambda: .9,
                                       first_target=target)
    assert abs(c.rms(delta[~water].numpy())-target) <= 0.05 * target
    assert torch.equal(delta[water], torch.zeros_like(delta[water]))
    assert attempts[-1]["retry"] == 0
    assert scheduler.last_epoch == 1


def test_backoff_full_state_rollback_and_nominal_schedule():
    vp, truth, water, guard = model_fixture()
    adam = c.make_adam(vp, 1, 1e-8)
    schedule = c.make_scheduler(adam, 20)
    c.guarded_update(vp, truth, water, adam, schedule, guard, 1, lambda: .9)

    before = vp.detach().clone()
    gradient = vp.grad.detach().clone()
    adam_state = deepcopy(adam.state_dict())
    schedule_state = deepcopy(schedule.state_dict())
    with pytest.raises(c.StepRejected) as error:
        c.guarded_update(vp, truth, water, adam, schedule, guard, 1, lambda: 2)
    assert len(error.value.attempts) == guard.max_retries + 1
    assert all(row["reasons"] == ["objective"] for row in error.value.attempts)
    assert all(row["objective_candidate"] == 2 for row in error.value.attempts)
    assert torch.equal(vp, before) and torch.equal(vp.grad, gradient)
    assert_states_equal(adam.state_dict(), adam_state)
    assert_states_equal(schedule.state_dict(), schedule_state)

    with pytest.raises(ZeroDivisionError):
        def objective_raises():
            return 1 / 0
        c.guarded_update(vp, truth, water, adam, schedule, guard, 1, objective_raises)
    assert torch.equal(vp, before)
    assert_states_equal(adam.state_dict(), adam_state)
    assert_states_equal(schedule.state_dict(), schedule_state)

    losses = iter([2, .9])
    _, attempts = c.guarded_update(vp, truth, water, adam, schedule, guard, 1, lambda: next(losses))
    assert attempts[-1]["lr"] == attempts[0]["nominal_lr"] * guard.backoff
    assert adam.param_groups[0]["lr"] == pytest.approx(schedule.lr_lambdas[0](2))
    assert int(adam.state[vp]["step"]) == 2


def test_stage_boundary_checkpoint(tmp_path, monkeypatch):
    from run_v4 import __name__ as module_name
    monkeypatch.setattr(module_name + ".rng_state", lambda: {})
    vp, truth, water, guard = model_fixture()
    completed = c.STAGES[0]["steps"]
    first = next(iter(c.ARMS))
    adam = c.make_adam(vp, 1., 1e-8)
    schedule = c.make_scheduler(adam, completed)
    c.guarded_update(vp, truth, water, adam, schedule, guard, 1., lambda: .9)
    config = dict(arm=first, completed=completed, manifest_sha256="qc", config=c.CONFIG,
                  history=[dict(step=step) for step in range(1, completed+1)])
    checkpoint = save_checkpoint(tmp_path, config, 0, vp, adam, schedule, dict(lr=1, eps=1e-8))
    loaded = resume_state(checkpoint, first, "qc")
    assert loaded["stage_name"] == "stage_2a"
    assert c.stage_cursor(loaded["completed"]) == (1, 0)
    assert c.stage_cursor(completed+1) == (1, 1)
    assert c.stage_cursor(completed+40) == (2, 0)
    assert c.stage_cursor(completed+40+60) == (3, 0)
    assert torch.equal(loaded["vp"], vp)
    assert_states_equal(loaded["adam"], adam.state_dict())
    with pytest.raises(ValueError):
        resume_state(checkpoint, first, "changed")


def test_wavelet_generated_by_frozen_recipe():
    result, stats = c.source_wavelets(c.ricker().astype(np.float32))
    for band in result:
        assert result[band][0] == 0
        assert stats[band]["ppw"] >= 6
        assert 1e-4 < stats[band]["untapered_first_over_peak"]
        assert stats[band]["taper_change_relative_l2"] < .004


def test_manifest_hash_matches_written_utf8_bytes(tmp_path):
    import hashlib

    manifest = tmp_path / "manifest.json"
    payload = {"name": "速度", "steps": [20, 40, 60]}
    digest = c.write_manifest(manifest, payload)
    assert manifest.read_bytes().endswith(b"\n")
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == digest == c.sha(manifest)
    assert c.read_json(manifest) == payload


def test_first_step_strict_descent_and_stage_lr_after_backoff():
    vp, truth, water, guard = model_fixture()
    calibration = c.calibrate(vp, truth, water, guard, 2.)
    lr = calibration["lr"]
    adam = c.make_adam(vp, lr, calibration["eps"])
    schedule = c.make_scheduler(adam, 40)
    original = vp.detach().clone()
    with pytest.raises(c.StepRejected):
        c.guarded_update(vp, truth, water, adam, schedule, guard, 1., lambda: 1.01, first_target=2.)
    assert torch.equal(vp, original)
    assert not adam.state and schedule.last_epoch == 0

    losses = iter([1.01, .98])
    delta, attempts = c.guarded_update(vp, truth, water, adam, schedule, guard, 1., lambda: next(losses),
                                       first_target=2., first_backoff=True)
    accepted_lr = lr * guard.backoff
    assert attempts[-1]["accepted_stage_base_lr"] == pytest.approx(accepted_lr)
    assert attempts[-1]["retry"] == 1
    assert c.rms(delta[~water].numpy()) == pytest.approx(1., rel=.05)
    assert torch.equal(delta[water], torch.zeros_like(delta[water]))
    assert schedule.base_lrs == [accepted_lr] and adam.param_groups[0]["initial_lr"] == accepted_lr
    assert adam.param_groups[0]["lr"] == pytest.approx(accepted_lr * schedule.lr_lambdas[0](1))
    assert adam.state[vp]["step"].item() == 1
