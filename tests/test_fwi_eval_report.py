"""独立评价包的只读输出、档案回归及可迁移性验证，测试写入临时目录。"""

import csv
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from test_fwi_eval import ROOT, reference, waveforms
import fwi_eval as fw
from fwi_eval.report import COLUMNS, check_output, sha256


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.ref = reference()
        self.cfg = fw.EvaluationConfig([1100, 1400])
        self.style = fw.PlotStyle((1400, 3000), (-100, 100), dpi=70)
        self.run = fw.InversionResult("l2", "L2", self.ref.vp_true + 1,
                                      self.ref.vp_true - 20, waveforms=waveforms())

    def test_protected_directories(self):
        protected = [self.tmp / "input", self.tmp / "frozen"]
        for path in protected:
            path.mkdir()
            alias = self.tmp / (path.name + "-alias")
            alias.symlink_to(path)
            for dest in (path, alias / "output", path / "sub" / ".."):
                with self.assertRaises(ValueError):
                    check_output(dest, protected, True)
        out = self.tmp / "report"
        args = (self.ref, [self.run], self.cfg, self.style, out)
        fw.evaluate(*args, figures=[])
        with self.assertRaises(FileExistsError):
            fw.evaluate(*args, figures=[])
        fw.evaluate(*args, figures=[], overwrite=True)
        with (out / "summary_metrics.csv").open() as file:
            reader = csv.DictReader(file)
            self.assertEqual(tuple(reader.fieldnames), COLUMNS)
            self.assertEqual({r["state"] for r in reader}, {"initial", "start", "final"})
        (out / "summary_metrics.csv").write_text("user edit")
        with self.assertRaises(FileExistsError):
            fw.evaluate(*args, figures=[], overwrite=True)

    @unittest.skipUnless(find_spec("matplotlib"), "requires Matplotlib")
    def test_waveform_scale_and_roi(self):
        second = replace(self.run, method_id="ws_duot", label="WS",
                         waveforms=replace(waveforms(), predicted=20 * waveforms().observed))
        cfg = replace(self.cfg, trace_window_s=(.001, .004))
        style = replace(self.style, residual_gain=4.)
        first = fw.plot_waveform_comparison(self.ref, [self.run], cfg, style)
        other = fw.plot_waveform_comparison(self.ref, [second, self.run], cfg, style)
        a = first.fwi_metadata["observed_limit"]
        for fig in (first, other):
            self.assertEqual(fig.fwi_metadata["residual_limit"], a / 4)
            self.assertEqual(fig.fwi_metadata["trace_window_s"], [.001, .004])
        self.assertEqual(first.axes[-3].get_ylim(), other.axes[-3].get_ylim())
        fixed = fw.plot_waveform_comparison(self.ref, [self.run], cfg, replace(style, residual_limit=2))
        self.assertEqual(fixed.fwi_metadata["residual_limit"], 2)
        with self.assertRaises(ValueError):
            fw.plot_waveform_comparison(self.ref, [self.run, replace(second, waveforms=replace(
                waveforms(), observed=waveforms().observed * 2))], cfg, style)
        zoom = fw.plot_regional_zoom(self.ref, [self.run], replace(
            cfg, roi_x_m=[1100, 1500], roi_z_m=[1750, 2000]), style)
        np.testing.assert_allclose(zoom.axes[0].get_xlim(), [1.1, 1.5])
        np.testing.assert_allclose(zoom.axes[0].get_ylim(), [2, 1.75])

    @unittest.skipUnless(find_spec("matplotlib"), "requires Matplotlib")
    def test_history_no_band_bridging(self):
        history = [fw.HistoryPoint(0, "a", .5, .3), fw.HistoryPoint(4, "a", .4, .2),
                   fw.HistoryPoint(4, "b", .4, .55), fw.HistoryPoint(9, "b", .2, .21)]
        run = replace(self.run, history=history)
        fig = fw.plot_convergence(self.ref, [run], self.cfg, self.style)
        self.assertEqual(list(fig.axes[2].lines[0].get_xdata()), [0, 4, 9])
        self.assertEqual(fig.axes[0].lines[0].get_ydata()[0], 80)
        self.assertEqual(fig.axes[0].lines[1].get_ydata()[0], 20)
        fig = fw.plot_convergence(self.ref, [run], replace(self.cfg, history_band="stage"), self.style)
        self.assertEqual([list(l.get_xdata()) for l in fig.axes[2].lines[:2]], [[0, 4], [4, 9]])

    @unittest.skipUnless(find_spec("matplotlib"), "requires Matplotlib")
    def test_v4_read_only(self):
        root = ROOT / "examples/DR-FWI"
        base = root / "a100_multiscale_v4_dw"
        archive = base / "results"
        if not (archive / "formal_memory_fix/ws_to_multiscale_l2/vp_final.npy").is_file():
            self.skipTest("V4-DW bulk data unavailable")
        expected = json.loads((archive / "comparison_summary.json").read_text())
        out = self.tmp / "report"
        subprocess.run([sys.executable, "-B", str(root / "evaluation/evaluate_v4_dw.py"),
                        "--input-dir", str(archive), "--frozen-dir", str(base / "frozen"),
                        "--output-dir", str(out)], cwd=self.tmp, check=True)
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual(len(list(out.glob("*.png"))), 5)
        for path, digest in report["sources"]["files"].items():
            self.assertEqual(sha256(path), digest)
        for row in report["models"]:
            name = row["method_id"]
            if row["state"] == "final":
                model = expected["arms"][name]["terminal_model"]
            else:
                key = "init_linear_fine" if name == "initial" else name
                model = expected["start_metrics"][key]
            region = "sediment" if row["region"] == "effective" else row["region"]
            saved = model["regions"][region]
            self.assertEqual(row["nodes"], saved["nodes"])
            for key in ("rmse_m_s", "bias_m_s"):
                np.testing.assert_allclose(row[key], saved[key], rtol=1e-6, atol=1e-8)
        for name, data in report["methods"].items():
            saved = expected["arms"][name]["boundaries"][-1]
            self.assertLess(abs(data["waveform"]["relative_l2"] - saved["broadband_holdout_relative_l2"]), 1e-10)
            points = report["figures"]["convergence"]["series"][name]
            self.assertEqual(list(points["broadband"]), ["0", "20", "60", "120"])
        if find_spec("scipy"):
            with np.load(base / "frozen/models_and_geometry.npz", allow_pickle=False) as src:
                ref = fw.ModelReference(src["vp_true"], src["init_linear_fine"],
                                        src["x_m"], src["z_m"], ~src["water"])
            for name, data in report["methods"].items():
                terminal = Path(data["metadata"]["source"]) / "vp_final.npy"
                meta, _ = fw.wavenumber_error(ref, np.load(terminal, allow_pickle=False))
                target = expected["arms"][name]["terminal_model"]["wavelength_rmse_m_s"]
                for band, value in target.items():
                    np.testing.assert_allclose(meta["wavelength_rmse_m_s"][band], value, rtol=1e-6)
                self.assertLess(abs(meta["parseval_difference_m2_s2"]), 1e-8)


class DiagnosticTests(unittest.TestCase):
    def test_depth_consistency(self):
        ref = reference()
        mask = ref.eval_mask.copy()
        mask[-1, :3] = False
        ref = replace(ref, eval_mask=mask)
        model = ref.vp_true + np.arange(mask.size).reshape(mask.shape)
        depth = fw.depth_error(ref, model)
        self.assertIsNone(depth["bias_m_s"][0])
        weights = np.array(depth["nodes"][1:])
        total = np.average(np.square(depth["rmse_m_s"][1:]), weights=weights)
        self.assertAlmostEqual(total, fw.model_metrics(model, ref.vp_true, mask)["rmse_m_s"] ** 2)

    @unittest.skipUnless(find_spec("scipy"), "DCT requires SciPy")
    def test_dct_crop(self):
        ref = reference()
        model = ref.vp_true + 30
        model[~ref.eval_mask] += 1000
        meta, power = fw.wavenumber_error(ref, model)
        self.assertAlmostEqual(power[0, 0], 900)
        self.assertAlmostEqual(meta["wavelength_rmse_m_s"][">800"], 30.)
        self.assertEqual(meta["row_range_inclusive"], [1, 4])
        self.assertFalse(meta["water_zero_filled"])
        mask = ref.eval_mask.copy()
        mask[-1, 1] = False
        with self.assertRaises(ValueError):
            fw.wavenumber_error(replace(ref, eval_mask=mask), model)

    @unittest.skipUnless(find_spec("matplotlib"), "requires Matplotlib")
    def test_physical_gradient(self):
        ref = reference()
        grad = np.arange(35).reshape(5, 7) - 15
        snap = fw.GradientSnapshot(2, grad, ref.vp_true, ref.vp_true + 3, "s/m")
        run = fw.InversionResult("l2", "L2", snap.vp_after, gradient_snapshot=snap)
        style = fw.PlotStyle((1400, 3000), (-100, 100), dpi=70)
        for normalized in (True, False):
            fig = fw.plot_gradient_update(ref, [run], fw.EvaluationConfig(),
                                          replace(style, normalize_gradient_panels=normalized))
            np.testing.assert_allclose(fig.axes[0].images[0].get_array(), grad / 19 if normalized else grad)
            np.testing.assert_allclose(fig.axes[1].images[0].get_array(), 1 if normalized else 3)
        other = replace(run, method_id="ws_duot", gradient_snapshot=replace(snap, step=3))
        with self.assertRaises(ValueError):
            fw.plot_gradient_update(ref, [run, other], fw.EvaluationConfig(), style)

    @unittest.skipUnless(find_spec("matplotlib") and find_spec("scipy"), "requires plotting and DCT")
    def test_migrated_package(self):
        import os
        import shutil

        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            shutil.copytree(ROOT / "fwi_eval", dest / "fwi_eval", ignore=shutil.ignore_patterns("__pycache__"))
            ref = reference()
            np.savez(dest / "ref.npz", vp_true=ref.vp_true, vp_initial=ref.vp_initial,
                     x_m=ref.x_m, z_m=ref.z_m, eval_mask=ref.eval_mask)
            np.savez(dest / "new_method.npz", vp_final=ref.vp_true + 10,
                     snap_step=1, snap_gradient_vp=np.ones_like(ref.vp_true),
                     snap_vp_before=ref.vp_initial, snap_vp_after=ref.vp_true + 10,
                     snap_gradient_unit="s/m")
            style = fw.PlotStyle([1400, 3200], [-100, 100])
            methods = dict(style.methods, new_method=dict(color="purple", linestyle=":", linewidth=1))
            config = dict(evaluation=dict(profiles_x_m=[1000, 1400]),
                          style=dict(vp_limits_m_s=[1400, 3200], error_limits_m_s=[-100, 100],
                                     methods=methods, dpi=70, formats=["png", "pdf"]))
            (dest / "config.json").write_text(json.dumps(config))
            env = dict(os.environ, PYTHONPATH="", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
            cmd = [sys.executable, "-B", "-m", "fwi_eval", "--reference", "ref.npz", "--results",
                   "new_method.npz", "--config", "config.json", "--output-dir", "report"]
            subprocess.run(cmd, cwd=tmp, env=env, check=True, capture_output=True)
            report = json.loads((dest / "report/metrics.json").read_text())
            self.assertEqual(set(report["skipped"]), {"waveform", "convergence"})
            self.assertEqual(set(report["figures"]), {"velocity", "error", "profiles"})
            cmd[cmd.index("report")] = "diagnostics"
            subprocess.run(cmd + ["--figures", "depth_error", "wavenumber", "gradient"],
                           cwd=tmp, env=env, check=True, capture_output=True)
            for fmt in ("png", "pdf"):
                self.assertEqual(len(list((dest / "diagnostics").glob("*." + fmt))), 3)
