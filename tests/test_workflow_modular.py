"""通用声学工作流 CPU 回归，所有数据及产物均写入临时目录。"""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

DR = Path(__file__).resolve().parents[1] / "examples/DR-FWI"
sys.path.insert(0, str(DR))
from cli.eval_run import evaluation_stage
from evaluation.workflow_adapter import load_workflow
from fwi_eval import evaluate, EvaluationConfig, PlotStyle
from workflow.config import load_config, read_yaml
from workflow.data_io import load_data
from workflow.data_prepare import acquisition, build_models, prepare
from workflow.engine import _make_guard, _first_step, guarded_step, run, StepRejected
from workflow.experiment_checks import build_matrix, check_controls, verify_matrix
from workflow.model_loss import _build_ws_misfit, resolve_ws_params, StageLoss


class ModularWorkflow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = load_config(DR / "configs/layered/grid_l2.yaml", training=True)
        self.cfg["observations"] = str(self.root / "obs")
        self.spec = read_yaml(DR / "configs/layered/prepare.yaml")

    def test_ws_only_named_overrides(self):
        args = (.001, 5501, [2.5, 8.5])
        base = resolve_ws_params(*args)
        self.assertEqual(base["frequencies"], (4.4, 6.4, 8.))
        for key, value in (("rho", .4), ("epsilon", .005), ("J", 5), ("time_bin", 7)):
            options = {key: value}
            ws = _build_ws_misfit(*args, torch.ones(1, 1, dtype=torch.bool), options)
            self.assertEqual(getattr(ws, key), value)
            self.assertEqual(resolve_ws_params(*args, options), dict(base, **options))
            options["frequencies"] = list(base["frequencies"])
            self.assertEqual(resolve_ws_params(*args, options), dict(base, **{key: value}))

    def test_multistage_resolution(self):
        cfg = read_yaml(DR / "configs/marmousi_12p5m_dw/multiscale_stage2_l2_peak.yaml")
        del cfg["training"]["updates"]
        cfg["training"].update(loss_type="ws_duot", ws_config={"rho": .2})
        cfg["stages"][1]["ws_config"] = {"epsilon": .003}
        path = self.root / "config.yaml"
        path.write_text(json.dumps(cfg))
        resolved = load_config(path, training=True)
        self.assertEqual(resolved["training"]["updates"], 120)
        stage = evaluation_stage(resolved, dict(stage_name="band_11"))
        self.assertEqual(stage["ws_config"], dict(rho=.2, epsilon=.003))
        self.assertEqual(evaluation_stage(resolved, {}, "band_15")["band_hz"], [2.5, 15])
        with self.assertRaisesRegex(ValueError, "stage"):
            evaluation_stage(resolved, {})
        cfg["stages"][0]["pml_freq_hz"] = 9
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "pml_freq_hz"):
            load_config(path, training=True)

    def test_raw_and_processed_pressure(self):
        raw = torch.arange(1., 13.).reshape(2, 3, 2)
        direct = torch.ones_like(raw)
        taper = torch.tensor([[[1.], [.5], [0.]], [[1.], [.25], [0.]]])
        effective = (raw - direct) * taper
        for processed, obs in ((False, raw), (True, effective)):
            loss = StageLoss("l2_peak", dt_s=.001, nt=3, band=10, taper=taper.numpy(),
                             mask=np.ones((2, 2), bool), device="cpu", obs_all=obs.numpy(),
                             direct_all=direct.numpy(), subtract_direct=True, obs_preprocessed=processed)
            self.assertEqual(float(loss.forward(raw[1:], obs[1:], [1])), 0.)
            torch.testing.assert_close(loss.obs_peak, effective.amax(1, keepdim=True))
            self.assertAlmostEqual(float(loss.forward(raw[1:] + 1, obs[1:], [1])),
                                   float(.0005 * ((taper[1:] / loss.obs_peak[1:]) ** 2).sum()))

    def test_exact_guard_limit_and_first_step_rollback(self):
        mask = np.ones((2, 2), dtype=bool)
        bundle = dict(sediment=mask, bounds=(1400, 3500), coords=(np.arange(2), np.arange(2), None))
        self.cfg["training"]["guard_config"] = dict(max_p99=.5, max_retries=0, max_loss_multiple=1.05)
        guard = _make_guard(self.cfg, bundle, "cpu")
        net = torch.nn.Linear(2, 2, bias=False)
        net.weight.data.fill_(2000.)
        net.weight.grad = torch.ones_like(net.weight)
        opt = torch.optim.Adam(net.parameters(), lr=1.)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
        velocity = lambda: net.weight.detach().clone()
        old = velocity()
        with self.assertRaisesRegex(RuntimeError, "首步"):
            _first_step(net, opt, sch, velocity, lambda: .9, torch.from_numpy(mask),
                        old, 1., [1.], self.root, guard=guard)
        np.testing.assert_array_equal(old, velocity())
        self.assertFalse(opt.state)
        self.assertEqual(sch.last_epoch, 0)
        guard.max_p99 = 2.
        with self.assertRaises(StepRejected) as exc:
            guarded_step(guard, net, opt, sch, old, velocity, evaluate=lambda: 1.05, current_loss=1.)
        self.assertEqual(exc.exception.attempts[0]["reasons"], ["objective"])
        self.assertEqual(sch.last_epoch, 0)
        guarded_step(guard, net, opt, sch, old, velocity, evaluate=lambda: 1.049, current_loss=1.)
        self.assertEqual(sch.last_epoch, 1)

    def test_geometry_and_array_model(self):
        vp, start, rho = build_models(self.spec["model"], 12.5, [1400, 3500], 6)
        self.assertEqual(vp[18, 0], 2450)
        path = self.root / "arrays.npz"
        np.savez(path, vp_true=vp, vp_start=start, rho=rho)
        actual = build_models(dict(type="npz", file=str(path)), 12.5, [1400, 3500], 6)
        for given, loaded in zip((vp, start, rho), actual):
            np.testing.assert_array_equal(given, loaded)
        geometry = self.spec["acquisition"]
        for ids in ([0], [-1], [5], [3.5]):
            with self.assertRaises(RuntimeError):
                acquisition(dict(geometry, holdout_indices=ids), vp.shape)
        with self.assertRaises(FileExistsError):
            prepare(self.spec, self.root)

    def test_matrix_and_tamper(self):
        template = DR / "configs/ablation/marmousi_six.yaml"
        output = self.root / "suite"
        with patch("workflow.experiment_checks.load_data", return_value=dict(
                ids=np.arange(1, 5), holdout_ids=np.array([5]), fingerprints={"manifest.json": "test"})):
            report = build_matrix(template, output)
            self.assertEqual(len(report["jobs"]), 6)
            audit = output / "controls.json"
            verify_matrix(audit, report["jobs"])
            configs = {f.stem: load_config(f, training=True) for f in output.glob("*.yaml")}
            for key, value in (("batch_size", 3), ("lr", 4.), ("grad_sigma_zx", [1., 2.])):
                changed = deepcopy(configs)
                changed["b_grid_ws"]["training"][key] = value
                with self.assertRaises(RuntimeError):
                    check_controls(changed)
            Path(report["jobs"][0]["config"]).write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "已修改"):
                verify_matrix(audit, report["jobs"])

    @unittest.skipUnless(find_spec("scipy"), "diagnostic spectrum requires scipy")
    def test_layered_engine_to_report(self):
        self.spec.update(backend="adfwi", pml=dict(type="split_pml", cells=16))
        self.cfg.update(backend="adfwi", pml=self.spec["pml"])
        prepare(self.spec, self.root / "obs")
        bundle = load_data(self.cfg)
        self.assertEqual(bundle["obs"].shape, (4, 380, 9))
        settings = read_yaml(DR / "evaluation/layered.json")
        folder = self.root / "grid"
        with patch("workflow.evaluate.model_figure"):
            first = self.root / "first"
            run(self.cfg, 1234, first, device="cpu", max_updates=1)
            with self.assertRaisesRegex(RuntimeError, "partial"):
                load_workflow([first], settings)
            run(self.cfg, 1234, folder, device="cpu", resume=first / "artifacts/checkpoint.pt")
        with patch("workflow.evaluate.pressure", side_effect=AssertionError("离线报告不得重新正演")):
            reference, results, sources = load_workflow([folder], settings)
        result = results[0]
        self.assertEqual(len(result.history), 3)
        self.assertIsNone(result.history[-1].broadband_holdout_rel_l2)
        self.assertTrue(all(p.stage_band_rel_l2 is not None for p in result.history))
        self.assertEqual(result.waveforms.observed.shape, (1, 380, 9))
        np.testing.assert_array_equal(result.vp_start, result.gradient_snapshot.vp_before)
        self.assertGreater(np.linalg.norm(result.gradient_snapshot.gradient_vp), 0)
        report = evaluate(reference, results, EvaluationConfig(**settings["evaluation"]),
                          PlotStyle(**settings["style"]), self.root / "report", figures=[], sources=sources)
        self.assertAlmostEqual(report["methods"]["grid"]["waveform"]["relative_l2"],
                               result.history[-1].stage_band_rel_l2)
        with (folder / "report/holdout_prediction.npz").open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(RuntimeError, "指纹"):
            load_workflow([folder], settings)
