"""M4 原生 Marmousi 单步回归，显式开启时在独占 NVIDIA A10 运行。"""

from importlib.util import find_spec
import os
from time import perf_counter
import unittest

import numpy as np
import torch

from test_m3_workflow_dual_backend import DRFWI, V4_DW, _load_v4_dw_common
from workflow.config import load_config, resolve_stages
from workflow.data_io import load_data, read_json
from workflow.engine import _make_optimizer_and_scheduler, _velocity
from workflow.model_loss import build_stage, objective


@unittest.skipUnless(os.environ.get("RUN_SLOW_GPU_TESTS") == "1", "set RUN_SLOW_GPU_TESTS=1")
class M4DeepwaveRegression(unittest.TestCase):
    def test_native_grid_one_step(self):
        from importlib.metadata import version

        self.assertTrue(torch.cuda.is_available())
        self.assertEqual(torch.cuda.device_count(), 1, "需显式绑定独占 A10")
        self.assertEqual(torch.cuda.get_device_name(0), "NVIDIA A10")
        self.assertEqual(version("deepwave"), "0.1.0")

        device = "cuda:0"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        c = _load_v4_dw_common()
        cfg = load_config(DRFWI / "configs/marmousi_12p5m_dw/grid_stage1_l2_peak.yaml", training=True)
        tr = cfg["training"]
        stage = resolve_stages(cfg)[0]
        bundle = load_data(cfg, stage=stage)
        models = c.read_npz(c.FROZEN / "models_and_geometry.npz")
        start = models["hybrid_to_multiscale_l2"]
        with torch.no_grad():
            baseline = c.make_operator(models, start, bundle["pulse"], 20, device)
        frozen_pressure = c.pressure(baseline, np.arange(24), 12)
        del baseline

        obs = torch.as_tensor(bundle["obs"], device=device)
        direct = torch.as_tensor(bundle["direct"], device=device)
        taper = torch.as_tensor(bundle["taper"], device=device)
        peak = c.observation_peak(obs)
        baseline = c.make_operator(models, start, bundle["pulse"], 20, device, trainable=True)
        expected_before = c.training_loss(baseline, obs, direct, peak, taper, np.arange(24), 12, 16, backward=True)
        reference_vp = baseline.model.vp
        gradient = c.smooth_gradient(reference_vp.grad, bundle["water_rows"], stage["grad_sigma_zx"])
        reference_vp.grad = gradient.clone()
        c.make_adam(reference_vp, stage["lr"], stage["adam_eps"]).step()
        water = torch.as_tensor(models["water"], device=device)
        c.project(reference_vp, torch.as_tensor(models["vp_true"], device=device), water)
        expected_vp = reference_vp.detach().clone()
        expected_after = c.training_loss(baseline, obs, direct, peak, taper, np.arange(24), 12, 16, backward=False)
        del baseline, reference_vp
        torch.cuda.empty_cache()

        prop, network, loss = build_stage(cfg, bundle, start, device, stage=stage)
        adam, _ = _make_optimizer_and_scheduler(network, stage, tr)
        np.testing.assert_array_equal(c.pressure(prop, np.arange(24), 12), frozen_pressure)

        def value(backward):
            return objective(prop, loss, obs, tr, backward=backward, grad_sigma_zx=stage["grad_sigma_zx"],
                             water_rows=bundle["water_rows"], network=network)

        self.assertEqual(value(True), expected_before)
        self.assertTrue(torch.equal(next(network.parameters()).grad, gradient))
        adam.step()
        self.assertTrue(torch.equal(_velocity(prop), expected_vp))
        self.assertEqual(value(False), expected_after)

        # 固定候选上的两轮稳态梯度 + 一次护栏前向，与已验收基线计时定义一致。
        durations, allocated = [], []
        for _ in range(2):
            adam.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start_s = perf_counter()
            value(True)
            value(False)
            torch.cuda.synchronize()
            durations.append(perf_counter() - start_s)
            allocated.append(torch.cuda.memory_allocated())
        drift = max(allocated) - min(allocated)
        reference_report = read_json(DRFWI / "deepwave_backend/reports/eval_report.json")
        published = next(item["step_seconds"] for item in reference_report["stages"]["DW-S5"]["candidates"]
                         if item["width"] == 20 and item["batch_size"] == 12
                         and item["checkpoint_segments"] == 16 and item["status"] == "measured")
        measured = float(np.median(durations))
        print(f"M4 bitwise pressure/gradient/step: {measured:.3f} s vs {published:.3f} s; drift {drift} B")
        self.assertEqual(drift, 0)
        self.assertLess(measured, 1.35 * published)


if find_spec("pytest"):
    import pytest
    M4DeepwaveRegression = pytest.mark.slow(M4DeepwaveRegression)
