"""M1 验收单测：核心包懒加载解耦、无 SciPy 平滑兜底跨环境逐点等价与历史清单保护。"""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ADFWI.propagator import gradient_process as gp


PUBLIC_NO_SCIPY_PYTHON = Path("/opt/apps/anaconda3/envs/deepwave/bin/python")
OPTIONAL_MODULES = (
    "matplotlib",
    "scipy",
    "torchinfo",
    "tqdm",
    "obspy",
    "h5py",
    "segyio",
    "geomloss",
    "ot",
    "pysdtw",
    "FyeldGenerator",
    "ncg_optimizer",
    "skimage",
)


def _relative_l2(a, b):
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(b64))
    if denom == 0.0:
        return float(np.linalg.norm(a64 - b64))
    return float(np.linalg.norm(a64 - b64)) / denom


class M1LazyImportTests(unittest.TestCase):
    def test_core_imports_do_not_eagerly_load_optional_dependencies(self):
        probe = """
import sys
import numpy
import torch

baseline = set(sys.modules)

from ADFWI.model import AbstractModel, AcousticModel, IsotropicElasticModel
from ADFWI.survey import Source, Receiver, Survey, SeismicData
from ADFWI.propagator import AcousticPropagator, ElasticPropagator, GradProcessor
from ADFWI.fwi import AcousticFWI, ElasticFWI
from ADFWI.fwi.misfit import (
    Misfit, Misfit_waveform_L1, Misfit_waveform_L2, Misfit_envelope,
    Misfit_global_correlation, Misfit_WS_dUOT,
)
from ADFWI.fwi.regularization import tikhonov_1order, tv_1order
from ADFWI.fwi.optimizer import Adam, SGD
from ADFWI.dip import DIP_AcousticModel, DIP_AcousticFWI, DIP_CNN, DIP_Unet, DIP_MLP
from ADFWI.utils import numpy2tensor, tensor2numpy, wavelet
from ADFWI.utils._compat import tqdm_progress, model_summary

# 导入 ADFWI 核心模块阶段不得新增任何可选重依赖
added = set(sys.modules) - baseline
loaded = sorted(
    name for name in {optional!r}
    if name in added or any(m.startswith(name + ".") for m in added)
)
assert not loaded, f"Eagerly imported optional modules: {{loaded}}"

# 确认进度条封装（安装或兜底）均可用
items = []
bar = tqdm_progress(range(3), colour="green")
for idx in bar:
    bar.set_description(f"iter {{idx}}")
    items.append(idx)
assert items == [0, 1, 2]
print("OK")
""".format(optional=OPTIONAL_MODULES)
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(REPO),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"stdout={result.stdout}\nstderr={result.stderr}")
        self.assertEqual(result.stdout.strip(), "OK")

    def test_optional_misfit_missing_dependency_message(self):
        import ADFWI.fwi.misfit as misfit_pkg

        self.assertTrue(hasattr(misfit_pkg, "Misfit_WS_dUOT"))
        self.assertTrue(hasattr(misfit_pkg, "Misfit_waveform_L2"))
        with self.assertRaises(AttributeError):
            getattr(misfit_pkg, "NonExistentMisfitClass")

    def test_dip_acoustic_model_repr_works_without_torchinfo(self):
        import torch
        from ADFWI.dip import DIP_AcousticModel, DIP_CNN

        cnn = DIP_CNN((16, 20), in_channels=[4, 4], unit=1000.0, random_state_num=8, device="cpu")
        model = DIP_AcousticModel(
            ox=0.0, oz=0.0, nx=20, nz=16, dx=12.5, dz=12.5,
            DIP_model_vp=cnn,
            vp_init=np.full((16, 20), 2000.0, dtype=np.float32),
            rho_init=np.full((16, 20), 2000.0, dtype=np.float32),
            auto_update_rho=False,
            device="cpu",
            dtype=torch.float32,
        )
        text = repr(model)
        self.assertIn("Model dims", text)
        self.assertIn("CNN", text)


class M1Smooth2dFallbackEquivalenceTests(unittest.TestCase):
    def _has_scipy(self):
        return importlib.util.find_spec("scipy") is not None

    def test_smooth2d_fallback_matches_scipy_pointwise_including_corners(self):
        if not self._has_scipy():
            self.skipTest("scipy not installed in current interpreter")

        rng = np.random.default_rng(1234)
        cases = [
            ((221, 601), 40),
            ((64, 96), 10),
            ((37, 60), 1),
            ((20, 20), 20),
            ((5, 7), 10),   # 核宽大于数组尺寸的极端边界情况
            ((1, 1), 4),
        ]
        for shape, span in cases:
            with self.subTest(shape=shape, span=span):
                arr = rng.normal(size=shape)
                arr[0, 0] = 50.0
                arr[0, -1] = -35.0
                arr[-1, 0] = 25.0
                arr[-1, -1] = -50.0
                ref = gp._smooth2d_scipy(arr, span)
                got = gp._smooth2d_torch(arr, span)
                self.assertEqual(got.shape, ref.shape)
                self.assertEqual(got.dtype, np.float64)
                rel = _relative_l2(got, ref)
                max_abs = float(np.max(np.abs(got - ref)))
                self.assertLess(rel, 1e-6, f"rel={rel}, max_abs={max_abs}")
                self.assertLess(max_abs, 1e-10)
                # 显式检查四个边角逐点一致性
                for corner in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
                    self.assertAlmostEqual(float(got[corner]), float(ref[corner]), places=11)

        # 非正或小于 1 的 span 应原样返回副本
        tiny = np.array([[1.0, 2.0], [3.0, 4.0]])
        for noop_span in (None, 0, -3, 0.5):
            np.testing.assert_array_equal(gp.smooth2d(tiny, span=noop_span), tiny)

    def test_grad_processor_and_taper_match_with_and_without_scipy(self):
        if not self._has_scipy():
            self.skipTest("scipy not installed in current interpreter")

        rng = np.random.default_rng(2026)
        nz, nx = 48, 64
        grad = rng.normal(size=(nz, nx))
        grad[0, 0] = 100.0
        grad[-1, -1] = -100.0
        forw = np.abs(rng.normal(size=(nz, nx))) + 0.1

        for mode in ("marine", "land"):
            for bounded in (False, True):
                with self.subTest(mode=mode, bounded=bounded):
                    proc = gp.GradProcessor(
                        grad_mute=8,
                        grad_smooth=5,
                        norm_grad=True,
                        forw_illumination=True,
                        marine_or_land=mode,
                        bounded_illumination=bounded,
                    )
                    gp._ndimage = gp._NDIMAGE_UNSET
                    ref = proc.forward(nx=nx, nz=nz, vmax=4800.0, grad=grad.copy(), forw=forw.copy())
                    ref_taper = gp.grad_taper(nz, nx, tapersize=8, thred=0.001, marine_or_land=mode)

                    saved = gp._ndimage
                    try:
                        gp._ndimage = None
                        got = proc.forward(nx=nx, nz=nz, vmax=4800.0, grad=grad.copy(), forw=forw.copy())
                        got_taper = gp.grad_taper(nz, nx, tapersize=8, thred=0.001, marine_or_land=mode)
                    finally:
                        gp._ndimage = saved

                    self.assertLess(_relative_l2(got_taper, ref_taper), 1e-6)
                    self.assertLess(_relative_l2(got, ref), 1e-6)

    def test_cross_environment_no_scipy_public_deepwave_equivalence(self):
        if not self._has_scipy() or not PUBLIC_NO_SCIPY_PYTHON.is_file():
            self.skipTest("requires both scipy-enabled env and public no-scipy deepwave python")

        rng = np.random.default_rng(777)
        nz, nx = 45, 70
        grad = rng.normal(size=(nz, nx))
        grad[0, 0], grad[0, -1], grad[-1, 0], grad[-1, -1] = 80.0, -60.0, 45.0, -90.0
        forw = np.abs(rng.normal(size=(nz, nx))) + 0.05

        with tempfile.TemporaryDirectory() as tmp:
            req = Path(tmp) / "req.npz"
            out = Path(tmp) / "out.npz"
            np.savez(req, grad=grad, forw=forw)
            script = f"""
import importlib.util, numpy as np
assert importlib.util.find_spec("scipy") is None
assert importlib.util.find_spec("matplotlib") is None
from ADFWI.model import AcousticModel
from ADFWI.survey import Source, Receiver, Survey, SeismicData
from ADFWI.propagator import AcousticPropagator, GradProcessor
from ADFWI.propagator.gradient_process import smooth2d, grad_taper
from ADFWI.fwi import AcousticFWI
from ADFWI.fwi.misfit import Misfit_WS_dUOT, Misfit_waveform_L2
from ADFWI.dip import DIP_AcousticModel, DIP_AcousticFWI, DIP_CNN

data = np.load({str(req)!r})
g, f = data["grad"], data["forw"]
s10 = smooth2d(g, span=10)
s_big = smooth2d(g[:5, :7], span=10)
t_land = grad_taper(g.shape[0], g.shape[1], tapersize=10, thred=0.001, marine_or_land="land")
proc = GradProcessor(grad_mute=10, grad_smooth=6, norm_grad=True, forw_illumination=True, marine_or_land="land")
g_out = proc.forward(nx=g.shape[1], nz=g.shape[0], vmax=4800.0, grad=g.copy(), forw=f.copy())
np.savez({str(out)!r}, s10=s10, s_big=s_big, t_land=t_land, g_out=g_out)
"""
            env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
            res = subprocess.run(
                [str(PUBLIC_NO_SCIPY_PYTHON), "-B", "-c", script],
                cwd=str(REPO),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            got = np.load(out)

            gp._ndimage = gp._NDIMAGE_UNSET
            ref_s10 = gp.smooth2d(grad, span=10)
            ref_s_big = gp.smooth2d(grad[:5, :7], span=10)
            ref_t_land = gp.grad_taper(nz, nx, tapersize=10, thred=0.001, marine_or_land="land")
            proc = gp.GradProcessor(
                grad_mute=10, grad_smooth=6, norm_grad=True, forw_illumination=True, marine_or_land="land"
            )
            ref_g_out = proc.forward(nx=nx, nz=nz, vmax=4800.0, grad=grad.copy(), forw=forw.copy())

            self.assertLess(_relative_l2(got["s10"], ref_s10), 1e-6)
            self.assertLess(_relative_l2(got["s_big"], ref_s_big), 1e-6)
            self.assertLess(_relative_l2(got["t_land"], ref_t_land), 1e-6)
            self.assertLess(_relative_l2(got["g_out"], ref_g_out), 1e-6)


class M1FrozenArchiveProtectionTests(unittest.TestCase):
    def test_v4_dw_frozen_manifest_remains_intact(self):
        v4_dw = REPO / "examples/DR-FWI/a100_multiscale_v4_dw"
        if not (v4_dw / "frozen/manifest.json").is_file():
            self.skipTest("v4_dw frozen manifest not present")
        script = f"""
import sys
sys.path.insert(0, {str(v4_dw)!r})
import common as c
manifest, fp, settings = c.validated_manifest()
assert fp and settings["deepwave_version"] == "0.1.0"
print("VALIDATED")
"""
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        res = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(REPO),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertEqual(res.stdout.strip(), "VALIDATED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
