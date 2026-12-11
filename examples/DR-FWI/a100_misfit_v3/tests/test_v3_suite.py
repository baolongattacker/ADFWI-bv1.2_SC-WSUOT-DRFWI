"""CPU 单元测试及对独立 GPU 烟雾结果的验收。"""

import json
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.signal import hilbert
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as c
from diagnose_v3 import (EVENT_CODES, evaluate_events, event_summary, historical_alignment, match_event,
                         observed_windows, regional_masks, split_model_error, update_cosine)
from run_v3 import guarded_update


class EventTests(unittest.TestCase):
    dt = .002
    frequency = 6.0
    t = np.arange(2751) * dt

    def ricker(self, center):
        arg = (np.pi * self.frequency * (self.t - center)) ** 2
        return (1 - 2 * arg) * np.exp(-arg)

    def test_two_observed_events(self):
        obs = (self.ricker(1.5) + .75 * self.ricker(3.6))[None, :, None]
        syn = (self.ricker(1.54) + .75 * self.ricker(3.54))[None, :, None]
        env = np.abs(hilbert(obs, axis=1))
        catalog = observed_windows(obs, env, self.dt, self.frequency, [2.5, 8.5])
        self.assertEqual(len(catalog), 2)
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "events.npz"
            summary = evaluate_events(catalog, env, syn, obs, np.array([[5000.]]), 1, self.dt, self.frequency, path)
            with np.load(path) as result:
                np.testing.assert_array_equal(result["status"], [0, 0])
                np.testing.assert_allclose(result["lag_s"], [.040, -.060], rtol=0, atol=self.dt)
                np.testing.assert_allclose(result["chi"], 2 * catalog["f_eff_hz"] * np.abs(result["lag_s"]))
        self.assertEqual(summary[0]["unreliable"], 0)
        self.assertEqual(summary[0]["total"], 2)

    def test_unreliable_events(self):
        center = 2.5
        envelope = np.abs(hilbert(self.ricker(center)))
        half = round(1 / (self.dt * self.frequency))
        left, right = round(center / self.dt) - half, round(center / self.dt) + half + 1

        def match(pred):
            return match_event(envelope, pred, left, right, self.dt, self.frequency, self.frequency)

        zero = match(np.zeros_like(envelope))
        self.assertEqual(zero["reason"], "no_variance")
        self.assertIsNone(zero["chi"])
        noise = np.random.default_rng(1234).uniform(size=len(envelope))
        self.assertEqual(match(noise)["reason"], "low_correlation")
        beyond = np.abs(hilbert(self.ricker(center + .52)))
        self.assertEqual(match(beyond)["reason"], "search_boundary")
        twins = np.abs(hilbert(self.ricker(center - .3) + self.ricker(center + .3)))
        self.assertEqual(match(twins)["reason"], "ambiguous")
        self.assertEqual(match_event(envelope, envelope, -1, right, self.dt, self.frequency, self.frequency)["reason"],
                         "record_boundary")
        result = event_summary(np.array([EVENT_CODES["reliable"], EVENT_CODES["ambiguous"]]), np.array([1.1, np.nan]))
        self.assertEqual((result["R_low"], result["R_upper"]), (.5, 1.0))


class ModelTests(unittest.TestCase):
    def test_regions_partition_sediment(self):
        x, z = np.arange(301) * 25, np.arange(111) * 25
        sediment = np.broadcast_to((z >= 475)[:, None], (111, 301))
        masks = regional_masks(x, z, sediment)
        self.assertEqual(len(masks), 12)
        np.testing.assert_array_equal(np.sum(list(masks.values()), axis=0), sediment)

    def test_low_high_reconstruction_excludes_water(self):
        truth = np.full((111, 301), 1500.)
        velocity = truth + np.random.default_rng(1234).normal(size=truth.shape)
        low, high, details = split_model_error(velocity, truth, 19, 25., 25., 150.)
        err = velocity[19:] - truth[19:]
        np.testing.assert_allclose(low + high, err, rtol=0, atol=np.finfo(np.float64).eps)
        velocity[:19] = 3000.
        low_new, high_new, _ = split_model_error(velocity, truth, 19, 25., 25., 150.)
        np.testing.assert_array_equal(low, low_new)
        np.testing.assert_array_equal(high, high_new)
        power = np.mean(err**2)
        fraction = (details["low_rmse_m_s"]**2 + details["high_rmse_m_s"]**2) / power
        self.assertAlmostEqual(fraction + details["cross_energy_fraction"], 1.0)

    def test_update_alignment(self):
        target = np.array([8., -2., 4., 1.])
        delta = np.array([1.5, -1., 3., -.5])
        rms = lambda a: np.sqrt(np.mean(a ** 2))
        observed = update_cosine(rms(target), rms(target - delta), rms(delta))
        expected = np.dot(target, delta) / (np.linalg.norm(target) * np.linalg.norm(delta))
        self.assertAlmostEqual(observed, expected)
        self.assertIsNone(update_cosine(1., 1., 0.))
        history = historical_alignment()
        self.assertEqual(len(history[c.HYBRID]), 120)
        self.assertTrue(all(abs(row["deep_cosine"]) <= 1 for row in history[c.HYBRID]))


class GuardTests(unittest.TestCase):
    def test_rejected_trial_does_not_leak_metrics(self):
        vp = torch.nn.Parameter(torch.tensor([[1500., 1500.], [2000., 2000.]]))
        parameters = torch.nn.ParameterList([vp])
        adam = torch.optim.Adam(parameters, lr=1.)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=3)
        vp.grad = torch.tensor([[0., 0.], [1., 1.]])
        sediment = torch.tensor([[False, False], [True, True]])
        bounds = (1400., 4800.)
        guard = c.make_guard(sediment, sediment, bounds)
        initial = vp.detach().clone()
        pre = dict(j_ws=.1, j_l2=.5, loss=.15)
        evaluate = Mock(return_value=dict(j_ws=9., j_l2=8., loss=10.))
        age = schedule.last_epoch
        accepted, post, delta, attempts = guarded_update(
            guard, parameters, vp, adam, schedule, pre, evaluate, bounds, first_step=False
        )
        self.assertFalse(accepted)
        self.assertEqual(post, pre)
        self.assertEqual(float(delta.abs().max()), 0.)
        self.assertEqual(evaluate.call_count, 6)
        self.assertEqual(attempts[-1]["objective_candidate"], 10.)
        self.assertTrue(torch.equal(vp, initial))
        self.assertFalse(adam.state)
        self.assertEqual(schedule.last_epoch, age)
        self.assertEqual(adam.param_groups[0]["lr"], 1.)


@unittest.skipUnless(os.environ.get("V3_QA_DIR"), "设置 V3_QA_DIR 后验收 GPU 产物")
class GPUArtifactTests(unittest.TestCase):
    def test_v3_gpu_artifacts(self):
        out = Path(os.environ["V3_QA_DIR"])
        validation = c.read_json(out / "p0" / "input_validation.json")
        self.assertTrue(validation["passed"])
        self.assertLess(validation["gradient_relative_l2"], 1e-4)
        continuous = c.read_json(out / "continuous" / "summary.json")
        resumed = c.read_json(out / "resumed" / "summary.json")
        steps = continuous["history"][1:]
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[0]["lr"], continuous["calibration"]["lr_cal_m_s"])
        self.assertAlmostEqual(steps[0]["delta_v_rms"], 5., delta=.25)
        self.assertEqual([row["model_step"] if "model_step" in row else row["step"]
                          for row in continuous["gradient_diagnostics"]], [0, 1, 2])
        for row, gradient in zip(steps, continuous["gradient_diagnostics"]):
            self.assertTrue(row["accepted"])
            self.assertEqual(row["frozen_water_max_abs_delta_m_s"], 0.)
            self.assertGreaterEqual(row["velocity_min_m_s"], 1400.)
            self.assertLessEqual(row["velocity_max_m_s"], 4800.)
            for source in ("pre", "post", "delta"):
                self.assertTrue(all(np.isfinite(row[source][key]) for key in ("j_ws", "j_l2", "loss")))
            self.assertTrue(all(np.isfinite(gradient[key]) for key in ("D_W", "D_L", "D_total")))
            self.assertAlmostEqual(gradient["D_total"], gradient["D_W"] + c.WEIGHT * gradient["D_L"])
        a, b = (np.load(out / label / "vp_final.npy").astype(np.float64) for label in ("continuous", "resumed"))
        losses_a, losses_b = continuous["final_objective"], resumed["final_objective"]
        metrics = dict(vp_max_abs_m_s=float(np.max(np.abs(a - b))),
                       vp_relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(a)),
                       loss_absolute_error=abs(losses_a["loss"] - losses_b["loss"]),
                       loss_relative_error=abs(losses_b["loss"] / losses_a["loss"] - 1))
        self.assertLessEqual(metrics["vp_max_abs_m_s"], .002)
        self.assertLessEqual(metrics["loss_relative_error"], 1e-5)
        self.assertEqual(steps[-1]["lr"], resumed["history"][-1]["lr"])
        self.assertEqual(len(list((out / "figures").glob("*.png"))), 7)
        self.assertEqual((out / "v2-before.sha256").read_bytes(), (out / "v2-after.sha256").read_bytes())
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    unittest.main()
