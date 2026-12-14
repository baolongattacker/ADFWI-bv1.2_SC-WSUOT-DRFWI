"""独立 CPU 小数组测试，不载入任何实验归档或反演框架。"""

from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fwi_eval as fwi


def reference():
    """构造原点非零、dx 和 dz 不同、首行冻结的 [5,7] 合成模型。"""
    x = np.arange(1000., 1700., 100.)
    z = np.arange(1500., 2750., 250.)
    vp = 1800 + np.arange(35, dtype=np.float32).reshape(5, 7) * 30
    mask = np.ones_like(vp, dtype=bool)
    mask[0] = False
    return fwi.ModelReference(vp, vp - 80, x, z, mask)


def waveforms():
    """构造两炮，各含反相、极低能量、零能量三道。"""
    t = np.arange(6) * .001
    obs = np.tile(np.arange(6)[None, :, None] * [1., 1e-14, 0.], (2, 1, 1))
    state = ("bandpass:2.5-15Hz", "taper:0.01s")
    return fwi.WaveformData(obs, -obs, t, t, [0, 100], [0, 50, 100], [7, 8], [7, 8],
                            state, state)


class DataTests(unittest.TestCase):
    def test_grid_and_mask(self):
        ref = reference()
        invalid = [
            dict(x_m=ref.x_m[::-1]), dict(x_m=ref.x_m ** 2), dict(z_m=ref.z_m[1:]),
            dict(vp_true=ref.vp_true.T), dict(vp_initial=ref.vp_initial * np.nan),
            dict(vp_true=np.full((5, 7), np.inf)), dict(velocity_unit="km/s"),
            dict(coordinate_unit="km"), dict(eval_mask=ref.eval_mask.astype(int)),
            dict(eval_mask=~np.ones_like(ref.eval_mask)), dict(eval_mask=ref.eval_mask.T),
            dict(regions={"frozen": ~ref.eval_mask}),
        ]
        for kwargs in invalid:
            with self.subTest(key=list(kwargs)), self.assertRaises(ValueError):
                replace(ref, **kwargs)

    def test_matching_grid_and_methods(self):
        ref = reference()
        run = fwi.InversionResult("l2", "L2", ref.vp_true, x_m=ref.x_m, z_m=ref.z_m)
        self.assertEqual(fwi.validate_results(ref, [run]), (run,))
        for runs in ([], [run, run], [replace(run, x_m=ref.x_m + 12.5)],
                     [fwi.InversionResult("l2", "L2", ref.vp_true.T)]):
            with self.assertRaises(ValueError):
                fwi.validate_results(ref, runs)
        for kwargs in (dict(vp_start=ref.vp_true.T), dict(vp_final=ref.vp_true * np.nan),
                       dict(velocity_unit="km/s"), dict(z_m=None), dict(method_id="initial")):
            with self.assertRaises(ValueError):
                replace(run, **kwargs)

    def test_closed_regions_share_boundary(self):
        # 对齐 workflow.paper_masks 的闭区间，中心区与深部不能当作互斥分层求和。
        x = np.arange(0., 7501., 1500.)
        z = np.arange(0., 2751., 25.)
        vp = np.full((z.size, x.size), 2000.)
        ref = fwi.ModelReference(vp, vp, x, z, np.ones_like(vp, dtype=bool))
        core = ref.closed_region(x_m=(1500, 6000), z_m=(475, 2000))
        deep = ref.closed_region(z_m=(2000, 2750))
        np.testing.assert_array_equal(core & deep, (z[:, None] == 2000)
                                      & (x[None, :] >= 1500) & (x[None, :] <= 6000))
        self.assertEqual(core.sum(), 4 * 62)
        self.assertEqual(deep.sum(), 6 * 31)
        with self.assertRaises(ValueError):
            ref.closed_region(z_m=(3000, 3500))

    def test_waveform_pair(self):
        data = waveforms()
        moving = replace(data, receiver_x_m=[[0, 50, 100], [50, 100, 150]],
                         source_z_m=[2, 2], receiver_z_m=[5, 5, 5])
        self.assertEqual(moving.receiver_x_m.shape, (2, 3))
        for kwargs in (dict(predicted=data.predicted[:, :, :-1]),
                       dict(predicted_shot_ids=[8, 7]), dict(shot_ids=[8, 8]),
                       dict(predicted_time_s=data.time_s + .001),
                       dict(receiver_x_m=np.ones((3, 2))), dict(receiver_z_m=[5]),
                       dict(predicted_preprocessing_state=()),
                       dict(preprocessing_state=("taper", "taper"),
                            predicted_preprocessing_state=("taper", "taper"))):
            with self.assertRaises(ValueError):
                replace(data, **kwargs)

    def test_float32_time_axis(self):
        t = np.arange(5501, dtype=np.float32) * .001
        p = np.ones((1, t.size, 1))
        pair = fwi.WaveformData(p, p, t, t, [0], [50], [1], [1], (), ())
        np.testing.assert_array_equal(pair.time_s, t)
        t[2000] += .0002
        with self.assertRaises(ValueError):
            replace(pair, time_s=t, predicted_time_s=t)

    def test_config_history(self):
        point = fwi.HistoryPoint(20, "stage_2a", 0.13, 0.09, 52.)
        self.assertNotEqual(point.broadband_holdout_rel_l2, point.stage_band_rel_l2)
        with self.assertRaises(ValueError):
            replace(point, elapsed_s=-1.)
        cfg = fwi.EvaluationConfig([1100, 1400], trace_window_s=(1., 1.8))
        with self.assertRaises(ValueError):
            replace(cfg, trace_window_s=(2., 1.))
        style = fwi.PlotStyle([1400, 4800], [-800, 800], formats=["png", "pdf"])
        self.assertEqual(style.residual_gain, 1.)
        for kwargs in (dict(error_limits_m_s=(-300, 800)), dict(residual_gain=0),
                       dict(formats=["svg"]), dict(methods={})):
            with self.assertRaises(ValueError):
                replace(style, **kwargs)


class MetricTests(unittest.TestCase):
    def test_analytic_errors(self):
        ref = reference()
        truth = ref.vp_true
        for bias in (0., -50., 50.):
            vp = truth + bias
            vp[~ref.eval_mask] = 4000.
            m = fwi.model_metrics(vp, truth, ref.eval_mask, pcc=True, snr=True)
            self.assertEqual(m["nodes"], 28)
            self.assertEqual(m["bias_m_s"], bias)
            self.assertEqual(m["rmse_m_s"], abs(bias))
            expected = abs(bias) / np.sqrt(np.mean(truth[ref.eval_mask].astype(float)**2))
            self.assertAlmostEqual(m["relative_l2_pct"], 100 * expected)
            self.assertAlmostEqual(m["pcc"], 1.)
            if bias:
                self.assertAlmostEqual(m["snr_db"], -20 * np.log10(expected))
            else:
                self.assertTrue(np.isposinf(m["snr_db"]))
        self.assertIsNone(fwi.model_metrics(truth, np.full_like(truth, 2000),
                                            ref.eval_mask, pcc=True)["pcc"])
        with self.assertRaises(ValueError):
            fwi.model_metrics(truth, np.zeros_like(truth), ref.eval_mask)

    def test_state_and_region(self):
        ref = reference()
        ref = replace(ref, regions={"deep": ref.closed_region(z_m=(2000., 2500.))})
        a = fwi.InversionResult("l2", "L2", ref.vp_true + 10, ref.vp_true - 30)
        b = fwi.InversionResult("ws_duot", "WS", ref.vp_true)
        rows = fwi.evaluate_models(ref, [a, b])
        self.assertEqual(len(rows), 8)
        self.assertEqual([(r["state"], r["bias_m_s"]) for r in rows if r["region"] == "deep"],
                         [("initial", -80), ("start", -30), ("final", 10), ("final", 0)])
        self.assertTrue(all(r["nodes"] == 21 for r in rows if r["region"] == "deep"))

    def test_low_energy_traces(self):
        data = waveforms()
        m = fwi.mean_cc(data)
        self.assertEqual((m["n_valid"], m["n_excluded"]), (2, 4))
        self.assertAlmostEqual(m["mean_cc"], -1)
        self.assertGreater(m["observed_std_threshold"], 0.)
        pred = np.zeros_like(data.predicted)
        self.assertIsNone(fwi.mean_cc(replace(data, predicted=pred))["mean_cc"])
        pred[:, :, 1] = data.observed[:, :, 0]
        self.assertEqual(fwi.mean_cc(replace(data, predicted=pred))["n_valid"], 0)
        self.assertIsNone(fwi.mean_cc(replace(data, predicted=np.full_like(pred, 0.1)))["mean_cc"])

    def test_independent_import(self):
        code = """
import sys
import fwi_eval
assert not set(('matplotlib', 'torch', 'ADFWI', 'workflow', 'deepwave', 'scipy')) & set(sys.modules)
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)


@unittest.skipUnless(find_spec("matplotlib"), "plotting requires Matplotlib")
class PlotTests(unittest.TestCase):
    def setUp(self):
        self.ref = reference()
        self.a = fwi.InversionResult("l2", "L2", self.ref.vp_true + 10, self.ref.vp_true - 20)
        self.b = fwi.InversionResult("ws_duot", "WS", self.ref.vp_true - 5)
        self.style = fwi.PlotStyle((1400, 3000), (-100, 100), dpi=80)
        self.cfg = fwi.EvaluationConfig((1101, 1400))

    def test_pixel_centers(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        fig = fwi.plot_velocity_comparison(self.ref, [self.a, self.b], self.cfg, self.style)
        FigureCanvasAgg(fig).draw()
        self.assertEqual(fig.fwi_metadata["profiles_x_m"], [1100, 1400])
        self.assertEqual(len(fig.axes), 5)
        for ax in fig.axes[:4]:
            im = ax.images[0]
            left, right, bottom, top = im.get_extent()
            nz, nx = im.get_array().shape
            centers = left + (np.arange(nx) + .5) * (right - left) / nx
            depths = top + (np.arange(nz) + .5) * (bottom - top) / nz
            np.testing.assert_allclose(centers, self.ref.x_m / 1000, rtol=0, atol=1e-14)
            np.testing.assert_allclose(depths, self.ref.z_m / 1000, rtol=0, atol=1e-14)
            for line, j in zip(ax.lines, [1, 4]):
                np.testing.assert_allclose(line.get_xdata(), centers[j], rtol=0, atol=1e-14)
            self.assertEqual(im.get_clim(), (1400, 3000))
            self.assertEqual(im.get_interpolation(), "nearest")
            self.assertTrue(ax.yaxis_inverted())
            self.assertEqual(ax.get_aspect(), 1.)
        self.assertEqual(fig.axes[3].images[0].colorbar.extend, "neither")

    def test_start_and_clipping(self):
        fig = fwi.plot_velocity_error(self.ref, [self.a], self.cfg, self.style)
        meta = fig.fwi_metadata
        self.assertEqual([p["state"] for p in meta["panels"]], ["initial", "final"])
        self.assertTrue(meta["start_differs_from_initial"]["l2"])
        first = fig.axes[0].images[0].get_array()
        np.testing.assert_array_equal(first.mask, ~self.ref.eval_mask)
        np.testing.assert_array_equal(first.compressed(), -80)
        self.assertEqual(fig.axes[1].images[0].colorbar.extend, "both")
        style = replace(self.style, show_method_starts=True, error_limits_m_s=(-50, 50),
                        vp_limits_m_s=(1800, 2500))
        fig = fwi.plot_velocity_error(self.ref, [self.a], self.cfg, style)
        self.assertEqual([p["state"] for p in fig.fwi_metadata["panels"]],
                         ["initial", "start", "final"])
        self.assertEqual(fig.fwi_metadata["panels"][0]["clipped_fraction"], 1.)
        np.testing.assert_array_equal(fig.axes[1].images[0].get_array().compressed(), -20)
        fig = fwi.plot_velocity_comparison(self.ref, [self.a], self.cfg, style)
        self.assertEqual(fig.axes[3].images[0].colorbar.extend, "both")

    def test_profiles_and_export(self):
        import matplotlib as mpl

        before = mpl.rcParams["font.size"]
        figures = [fwi.plot_velocity_profiles(self.ref, order, self.cfg, self.style)
                   for order in ([self.a, self.b], [self.b, self.a])]
        self.assertEqual(before, mpl.rcParams["font.size"])
        styles = []
        for fig in figures:
            lines = fig.axes[0].lines
            styles.append({l.get_label(): (l.get_color(), l.get_linestyle(), l.get_linewidth())
                           for l in lines})
            np.testing.assert_array_equal(lines[0].get_xdata(), self.ref.vp_true[:, 1])
            self.assertTrue(fig.axes[0].yaxis_inverted())
            self.assertEqual(fig.get_figwidth(), 7.)
        self.assertEqual(styles[0], styles[1])
        for fmt in ("png", "pdf"):
            stream = BytesIO()
            figures[0].savefig(stream, format=fmt)
            self.assertGreater(stream.tell(), 100)
        for positions in ((), (800, 1100), (1100, 1101)):
            with self.assertRaises(ValueError):
                fwi.plot_velocity_profiles(self.ref, [self.a],
                                           fwi.EvaluationConfig(positions), self.style)


if __name__ == "__main__":
    unittest.main()
