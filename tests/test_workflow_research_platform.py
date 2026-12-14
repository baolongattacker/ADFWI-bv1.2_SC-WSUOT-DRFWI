"""平台验收，覆盖物理标定、同权重护栏、续跑和冻结指标复算。"""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_m3_workflow_dual_backend import DRFWI, V4_DW, _build_tiny_dual_bundle
from cli.step1_line_search import line_search
from workflow.config import load_config, resolve_stages
from workflow.data_io import load_data, read_checkpoint, read_json
from workflow.engine import run
from workflow.evaluate import compare_runs
from workflow.model_loss import build_stage, objective


def tiny_config(folder, loss="hybrid", method="grid"):
    base, _, _ = _build_tiny_dual_bundle(folder / "obs", backend="adfwi")
    training = dict(loss_type=loss, parameterization=method, center_sediment=False, updates=3,
                    batch_size=2, checkpoint_segments=2, lr=0.5 if method == "grid" else .001,
                    adam_eps=1e-12, decay_every=10, decay=1., subsequent_guard=True,
                    cnn_channels=[4, 8, 4], cnn_unit=50., cnn_random_state_num=8)
    if loss == "hybrid":
        training.update(hybrid_calibration=dict(mode="grad_norm_ratio", target_ratio=.25, schedule=[.5, 2.5]),
                        ws_config=dict(frequencies=[10., 14.], J=2, epsilon=.005, rho=.1,
                                       time_bin=4, chunk_size=32, max_iter=256))
    cfg = dict(base, observations=str(folder / "obs"), band_hz=10,
               preprocessing=dict(subtract_direct=True, record_taper_s=.04), training=training)
    path = folder / "tiny.yaml"
    path.write_text(json.dumps(cfg))
    return load_config(path, training=True)


class ResearchPlatformTest(unittest.TestCase):
    def test_templates(self):
        templates = sorted((DRFWI / "configs/marmousi_12p5m_dw").glob("*.yaml"))
        self.assertEqual(len(templates), 7)
        for path in templates:
            with self.subTest(path=path.name):
                cfg = load_config(path, training=True)
                self.assertEqual(cfg["backend"], "deepwave")
                self.assertEqual(cfg["pml"]["cells"], 20)
                self.assertEqual(cfg["training"]["batch_size"], 12)
                self.assertEqual(cfg["training"]["checkpoint_segments"], 16)

    def test_hybrid_calibration_schedule_guard_and_resume(self):
        with tempfile.TemporaryDirectory() as directory, patch("workflow.engine.evaluate"):
            folder = Path(directory)
            cfg = tiny_config(folder)
            out = folder / "grid"
            run(cfg, 1234, out, device="cpu", max_updates=1)
            cnn_cfg = dict(cfg, training=dict(cfg["training"], parameterization="deep_cnn", lr=.001))
            cnn = folder / "cnn"
            run(cnn_cfg, 1234, cnn, device="cpu", max_updates=1)
            checkpoint = out / "artifacts/checkpoint.pt"
            saved = read_checkpoint(checkpoint)
            first = saved["history"][0]
            self.assertEqual(first["hybrid_lambda_base"],
                             read_checkpoint(cnn / "artifacts/checkpoint.pt")["history"][0]["hybrid_lambda_base"])
            self.assertAlmostEqual(first["hybrid_step0"]["weighted_gradient_ratio_l2_over_ws"], .25)
            self.assertEqual(first["hybrid_schedule_multiplier"], .5)

            resumed = folder / "resumed"
            with patch("workflow.engine.calibrate_hybrid", side_effect=AssertionError("续跑重新标定")):
                run(cfg, 1234, resumed, device="cpu", resume=checkpoint, max_updates=2)
                resumed_checkpoint = resumed / "artifacts/checkpoint.pt"
                run(cfg, 1234, folder / "finished", device="cpu", resume=resumed_checkpoint)
            candidate = read_checkpoint(resumed_checkpoint)
            result = read_checkpoint(folder / "finished/artifacts/checkpoint.pt")
            row = candidate["history"][1]
            self.assertGreater(row["rms_update_m_s"], 0.)
            self.assertEqual(row["hybrid_lambda_base"], first["hybrid_lambda_base"])
            self.assertEqual(row["hybrid_schedule_multiplier"], 1.5)
            self.assertEqual(result["history"][2]["hybrid_schedule_multiplier"], 2.5)
            self.assertIn("gradient_cosine", result["history"][2]["hybrid_final"])

            stage = resolve_stages(cfg)[0]
            bundle = load_data(cfg, stage=stage)
            prop, net, loss = build_stage(cfg, bundle, saved["initial_vp"].numpy(), "cpu", stage=stage)
            net.load_state_dict(saved["network"])
            obs = torch.from_numpy(bundle["obs"])
            loss.hybrid_weight = row["hybrid_weight_effective"]
            before = objective(prop, loss, obs, cfg["training"], backward=False)
            self.assertAlmostEqual(row["objective_before_update"], before, delta=abs(before) * 1.e-5)
            loss.hybrid_weight = first["hybrid_weight_effective"]
            old = objective(prop, loss, obs, cfg["training"], backward=False)
            self.assertGreater(abs(before - old), abs(before) * .001)
            loss.hybrid_weight = row["hybrid_weight_effective"]
            net.load_state_dict(candidate["network"])
            after = objective(prop, loss, obs, cfg["training"], backward=False)
            self.assertEqual(row["guard_attempts"][-1]["objective_candidate"], after)
            run(cfg, 1234, folder / "full", device="cpu")
            np.testing.assert_array_equal(result["vp"], read_checkpoint(folder / "full/artifacts/checkpoint.pt")["vp"])

    def test_step1_line_search_closed_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = tiny_config(Path(directory), loss="l2_peak", method="deep_cnn")
            with patch("cli.step1_line_search.objective", wraps=objective) as cost:
                result = line_search(cfg, [.25, .5, .25], "cpu")
            self.assertEqual(sum(call.kwargs["backward"] for call in cost.call_args_list), 1)
            first, second, repeat = result["candidates"]
            self.assertEqual(first, repeat)
            for row in (first, second):
                self.assertTrue(row["within_target_tolerance"])
                self.assertEqual(row["water_max_delta_m_s"], 0.)
                self.assertLess(row["training_loss_ratio"], 1.)
                self.assertGreater(row["holdout_relative_l2"], 0.)
                self.assertIsNotNone(row["rmse_change_m_s"]["sediment"])

    @unittest.skipUnless(find_spec("scipy") and find_spec("matplotlib"), "comparison requires scipy and matplotlib")
    def test_v4_dw_frozen_comparison(self):
        archived = V4_DW / "results"
        if not (archived / "formal_memory_fix/ws_to_multiscale_l2/vp_final.npy").exists():
            self.skipTest("V4-DW bulk model fixtures unavailable")
        expected = read_json(archived / "comparison_summary.json")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "comparison"
            actual = compare_runs([archived], out)
            self.assertEqual(len(list(out.glob("*.png"))), 11)
            self.assertTrue((out / "velocity_update_delta.png").exists())
            models = [(actual["start_metrics"][key], ref) for key, ref in expected["start_metrics"].items()]
            for key, expected_arm in expected["arms"].items():
                arm = actual["arms"][key]
                models.append((arm["terminal_model"], expected_arm["terminal_model"]))
                models += [(arm["completed_model_metrics"][k], v)
                           for k, v in expected_arm["completed_model_metrics"].items()]
                for boundary in arm["boundaries"]:
                    event = boundary["event_matching"]
                    self.assertAlmostEqual(event["matched_fraction"] + event["unmatched_fraction"], 1.)
                    self.assertAlmostEqual(event["matched_fraction"] * event["reliable_skip_fraction_of_matched"],
                                           event["reliable_skip_fraction"])
            for actual_model, ref in models:
                self.assertLess(abs(actual_model["parseval_difference_m2_s2"]), 1.e-8)
                for region, values in ref["regions"].items():
                    np.testing.assert_allclose(actual_model["regions"][region]["rmse_m_s"], values["rmse_m_s"], rtol=1.e-6)
                np.testing.assert_allclose(list(actual_model["wavelength_rmse_m_s"].values()),
                                           list(ref["wavelength_rmse_m_s"].values()), rtol=1.e-6)
