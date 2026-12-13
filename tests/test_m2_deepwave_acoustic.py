"""M2 验收单测：Deepwave 声学后端物理对齐、联合伴随精度、显存补丁、照明回调与 FWI/DIP 端到端。"""

import importlib.util
import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HAS_DEEPWAVE = importlib.util.find_spec("deepwave") is not None

from ADFWI.dip import DIP_AcousticFWI, DIP_AcousticModel, DIP_CNN
from ADFWI.fwi import AcousticFWI
from ADFWI.fwi.misfit import Misfit_WS_dUOT, Misfit_waveform_L2
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator, GradProcessor
from ADFWI.propagator import acoustic_deepwave as dw_mod
from ADFWI.propagator import acoustic_kernels as ak
from ADFWI.propagator import acoustic_split_pml as sp
from ADFWI.propagator import boundary_condition as bc
from ADFWI.survey import Receiver, SeismicData, Source, Survey
from ADFWI.utils import wavelet as _adfwi_wavelet


def make_ricker(nt, dt, f0, t0=None):
    _, w = _adfwi_wavelet(nt, dt, f0, t0=t0)
    return w


def _rel_l2(a, b):
    a64 = torch.as_tensor(a, dtype=torch.float64)
    b64 = torch.as_tensor(b, dtype=torch.float64)
    denom = float(torch.linalg.vector_norm(b64))
    if denom == 0.0:
        return float(torch.linalg.vector_norm(a64 - b64))
    return float(torch.linalg.vector_norm(a64 - b64)) / denom


def _make_survey(nt=80, dt=0.001, f0=15.0, src_x=(12, 24), src_z=(4, 4), rcv_x=None, rcv_z=None, pulse=None):
    if rcv_x is None:
        rcv_x = np.arange(8, 29, 4)
    if rcv_z is None:
        rcv_z = np.full_like(rcv_x, 4)
    if pulse is None:
        pulse = make_ricker(nt, dt, f0, t0=0.03)
    src = Source(nt=nt, dt=dt, f0=f0)
    src.add_sources(np.asarray(src_x), np.asarray(src_z), np.asarray(pulse, dtype=np.float32))
    rcv = Receiver(nt=nt, dt=dt)
    rcv.add_receivers(np.asarray(rcv_x), np.asarray(rcv_z), rcv_type="pr")
    return Survey(source=src, receiver=rcv)


def _directional_derivative_check(objective, center, steps, *, seed=1234, mask=None):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(center.shape, generator=gen, dtype=torch.float64)
    noise = F.avg_pool2d(noise[None, None], 5, stride=1, padding=2)[0, 0]
    direction = noise.to(device=center.device, dtype=center.dtype)
    if mask is not None:
        direction = direction.masked_fill(mask, 0.0)
    direction = direction / direction.double().square().mean().sqrt().to(direction.dtype)

    x = center.detach().clone().requires_grad_(True)
    loss = objective(x)
    (grad,) = torch.autograd.grad(loss, x)
    adjoint = float((grad.double() * direction.double()).sum())
    if not math.isfinite(adjoint) or adjoint == 0.0:
        raise AssertionError(f"Invalid adjoint directional derivative: {adjoint}")
    errs = []
    with torch.no_grad():
        for h in steps:
            plus = float(objective(center + h * direction))
            minus = float(objective(center - h * direction))
            fd = (plus - minus) / (2.0 * h)
            errs.append(abs(fd - adjoint) / abs(adjoint))
    return min(errs), adjoint, grad


class M2CnnBufferCompatTests(unittest.TestCase):
    def test_cnn_non_persistent_buffer_preserves_state_dict_and_moves_device_dtype(self):
        cnn = DIP_CNN((24, 32), in_channels=[4, 8, 4], unit=100.0, random_state_num=16, device="cpu")
        sd = cnn.state_dict()
        self.assertNotIn("random_latent_vector", sd)
        self.assertIn("random_latent_vector", cnn._buffers)
        self.assertIn("random_latent_vector", cnn._non_persistent_buffers_set)

        # 严格模式加载不含 random_latent_vector 的历史权重应成功
        cnn2 = DIP_CNN((24, 32), in_channels=[4, 8, 4], unit=100.0, random_state_num=16, device="cpu")
        cnn2.load_state_dict(sd, strict=True)
        torch.testing.assert_close(cnn(), cnn2())

        # .to(dtype=float64) 应自动转换 latent buffer 而不报错
        cnn.to(dtype=torch.float64)
        self.assertEqual(cnn.random_latent_vector.dtype, torch.float64)
        out = cnn()
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(tuple(out.shape), (24, 32))

        if torch.cuda.is_available():
            cnn.to(device="cuda:0", dtype=torch.float32)
            self.assertEqual(cnn.random_latent_vector.device.type, "cuda")
            self.assertEqual(cnn.random_latent_vector.dtype, torch.float32)
            self.assertEqual(cnn().device.type, "cuda")

        # 兼容旧 workflow/model_loss.py 中 del cnn.random_latent_vector; cnn.register_buffer(...)
        latent = cnn.random_latent_vector
        del cnn.random_latent_vector
        cnn.register_buffer("random_latent_vector", latent)
        self.assertIn("random_latent_vector", cnn._buffers)


@unittest.skipUnless(HAS_DEEPWAVE, "deepwave not installed")
class M2BoundsAndValidationTests(unittest.TestCase):
    def test_max_vel_and_pml_freq_explicit_locking_and_errors(self):
        nz, nx = 24, 32
        vp = np.full((nz, nx), 2000.0, dtype=np.float32)
        rho = np.full((nz, nx), 1800.0, dtype=np.float32)
        survey = _make_survey(nt=30, dt=0.001, f0=12.5)

        # 默认从 model.vp_bound[1] 与 survey.source.f0 锁定
        model_bounded = AcousticModel(
            0.0, 0.0, nx, nz, 12.5, 12.5, vp=vp, rho=rho,
            vp_bound=(1400.0, 4500.0), auto_update_rho=False, nabc=12,
        )
        prop = AcousticPropagator(model_bounded, survey, backend="deepwave")
        self.assertEqual(prop.max_vel, 4500.0)
        self.assertEqual(prop.pml_freq, 12.5)
        self.assertTrue(prop.strict_step_ratio_one)

        # 缺失 vp_bound 且未显式传入 max_vel -> 必须报错
        model_unbounded = AcousticModel(
            0.0, 0.0, nx, nz, 12.5, 12.5, vp=vp, rho=rho,
            vp_bound=None, auto_update_rho=False, nabc=12,
        )
        with self.assertRaisesRegex(ValueError, "max_vel"):
            AcousticPropagator(model_unbounded, survey, backend="deepwave")

        # 显式传入 max_vel 覆盖
        prop_override = AcousticPropagator(model_unbounded, survey, backend="deepwave", max_vel=3800.0, pml_freq=10.0)
        self.assertEqual(prop_override.max_vel, 3800.0)
        self.assertEqual(prop_override.pml_freq, 10.0)

        # 缺失/非法 source.f0 且未显式传入 pml_freq -> 必须报错
        bad_survey = _make_survey(nt=30, dt=0.001, f0=0.0, pulse=np.zeros(30, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "pml_freq"):
            AcousticPropagator(model_bounded, bad_survey, backend="deepwave")

    def test_strict_step_ratio_one_intercepts_substepping(self):
        nz, nx = 24, 32
        vp = np.full((nz, nx), 3000.0, dtype=np.float32)
        rho = np.full((nz, nx), 2000.0, dtype=np.float32)
        model = AcousticModel(
            0.0, 0.0, nx, nz, 10.0, 10.0, vp=vp, rho=rho,
            vp_bound=(1500.0, 4000.0), auto_update_rho=False, nabc=10,
        )
        # dt=0.01s 远超 CFL（dx=10m, vmax=4000m/s），Deepwave 将产生 step_ratio > 1
        survey = _make_survey(nt=10, dt=0.01, f0=5.0, src_x=(16,), src_z=(8,), rcv_x=np.array([20]), rcv_z=np.array([8]))
        prop = AcousticPropagator(model, survey, backend="deepwave")
        with self.assertRaisesRegex(RuntimeError, "step_ratio"):
            prop.forward(checkpoint_segments=0)

    def test_free_surface_rejects_z0_sources_and_receivers(self):
        nz, nx = 24, 32
        vp = np.full((nz, nx), 1500.0, dtype=np.float32)
        rho = np.full((nz, nx), 1000.0, dtype=np.float32)
        model = AcousticModel(
            0.0, 0.0, nx, nz, 12.5, 12.5, vp=vp, rho=rho,
            vp_bound=(1400.0, 3000.0), free_surface=True, auto_update_rho=False, nabc=10,
        )
        survey_bad_src = _make_survey(nt=20, src_x=(16,), src_z=(0,), rcv_x=np.array([20]), rcv_z=np.array([2]))
        with self.assertRaisesRegex(ValueError, "src_z >= 1"):
            AcousticPropagator(model, survey_bad_src, backend="deepwave")

        survey_bad_rcv = _make_survey(nt=20, src_x=(16,), src_z=(2,), rcv_x=np.array([20]), rcv_z=np.array([0]))
        with self.assertRaisesRegex(ValueError, "rcv_z >= 1"):
            AcousticPropagator(model, survey_bad_rcv, backend="deepwave")

    def test_checkpoint_memory_patch_raises_on_source_mismatch(self):
        from deepwave import checkpointing

        dw_mod.install_deepwave_checkpoint_memory_patch(strict=True)
        self.assertTrue(getattr(checkpointing.run_segments, dw_mod._PATCH_ATTR, False))

        # 模拟未修补函数 + SHA256 不匹配：必须显式报错，不得静默通过
        def _fake_unpatched():
            return None

        orig_fn = checkpointing.run_segments
        orig_sha = dw_mod.DEEPWAVE_010_CHECKPOINT_SOURCE_SHA256
        try:
            checkpointing.run_segments = _fake_unpatched
            dw_mod.DEEPWAVE_010_CHECKPOINT_SOURCE_SHA256 = "0" * 64
            with self.assertRaises(RuntimeError):
                dw_mod.install_deepwave_checkpoint_memory_patch(strict=True)
        finally:
            checkpointing.run_segments = orig_fn
            dw_mod.DEEPWAVE_010_CHECKPOINT_SOURCE_SHA256 = orig_sha

        from deepwave import _engine

        def _fake_unpatched_bwd(*args, **kwargs):
            return None

        orig_bwd = _engine.run_backward_core
        orig_eng_sha = dw_mod.DEEPWAVE_010_ENGINE_SOURCE_SHA256
        try:
            _engine.run_backward_core = _fake_unpatched_bwd
            dw_mod.DEEPWAVE_010_ENGINE_SOURCE_SHA256 = "0" * 64
            with self.assertRaises(RuntimeError):
                dw_mod.install_deepwave_free_surface_adjoint_patch(strict=True)
        finally:
            _engine.run_backward_core = orig_bwd
            dw_mod.DEEPWAVE_010_ENGINE_SOURCE_SHA256 = orig_eng_sha


@unittest.skipUnless(HAS_DEEPWAVE, "deepwave not installed")
class M2PhysicsAndAlignmentTests(unittest.TestCase):
    def test_p_u_w_and_illumination_alignment_against_adfwi_split_pml(self):
        dtype = torch.float64
        nz, nx, nt, nabc = 40, 48, 30, 20
        dx, dt = 12.5, 0.001
        vp = np.full((nz, nx), 2000.0, dtype=np.float64)
        rho = np.full((nz, nx), 1800.0, dtype=np.float64)
        pulse = np.zeros(nt, dtype=np.float64)
        pulse[0] = 1.0
        pulse[3] = -0.5
        rcv_x = np.array([20, 23, 20, 17, 24])
        rcv_z = np.array([16, 16, 19, 13, 19])
        survey = _make_survey(nt=nt, dt=dt, f0=10.0, src_x=(20,), src_z=(16,), rcv_x=rcv_x, rcv_z=rcv_z, pulse=pulse)
        model = AcousticModel(
            0.0, 0.0, nx, nz, dx, dx, vp=vp, rho=rho,
            vp_bound=(1400.0, 3000.0), auto_update_rho=False,
            free_surface=False, abc_type="split_pml", nabc=nabc, device="cpu", dtype=dtype,
        )
        prop_ad = AcousticPropagator(model, survey, device="cpu", dtype=dtype, backend="adfwi", record_velocity=True)
        prop_dw = AcousticPropagator(
            model, survey, device="cpu", dtype=dtype, backend="deepwave",
            record_velocity=True, record_illumination=True, illumination_callback_frequency=1,
        )
        # 用精确双精度子波覆盖
        prop_ad.wavelet = torch.as_tensor(pulse[None, :], dtype=dtype)
        prop_dw.wavelet = torch.as_tensor(pulse[None, :], dtype=dtype)

        out_ad = prop_ad.forward(checkpoint_segments=0)
        out_dw = prop_dw.forward(checkpoint_segments=0)

        for key in ("p", "u", "w", "forward_wavefield_p", "forward_wavefield_u", "forward_wavefield_w"):
            err = _rel_l2(out_dw[key], out_ad[key])
            self.assertLess(err, 1e-12, f"{key} alignment error {err}")

    def test_encoded_sources_alignment_against_adfwi_split_pml(self):
        dtype = torch.float64
        nz, nx, nt, nabc = 36, 44, 24, 16
        dx, dt = 12.5, 0.001
        vp = np.full((nz, nx), 2000.0, dtype=np.float64)
        rho = np.full((nz, nx), 1800.0, dtype=np.float64)
        src = Source(nt=nt, dt=dt, f0=10.0)
        w_enc = np.zeros((2, 2, nt), dtype=np.float64)
        w_enc[0, 0, 0] = 1.0
        w_enc[0, 1, 2] = -0.8
        w_enc[1, 0, 1] = 0.6
        w_enc[1, 1, 0] = 0.4
        src.add_encoded_sources(
            np.array([[16, 26], [18, 28]]),
            np.array([[14, 14], [16, 16]]),
            w_enc,
        )
        rcv = Receiver(nt=nt, dt=dt)
        rcv.add_receivers(np.array([18, 22, 26]), np.array([14, 18, 14]), rcv_type="pr")
        survey = Survey(src, rcv)
        model = AcousticModel(
            0.0, 0.0, nx, nz, dx, dx, vp=vp, rho=rho,
            vp_bound=(1400.0, 3000.0), auto_update_rho=False,
            free_surface=False, abc_type="split_pml", nabc=nabc, device="cpu", dtype=dtype,
        )
        prop_ad = AcousticPropagator(model, survey, device="cpu", dtype=dtype, backend="adfwi", record_velocity=False)
        prop_dw = AcousticPropagator(model, survey, device="cpu", dtype=dtype, backend="deepwave", record_velocity=False)
        out_ad = prop_ad.forward(checkpoint_segments=0)
        out_dw = prop_dw.forward(checkpoint_segments=0)
        self.assertLess(_rel_l2(out_dw["p"], out_ad["p"]), 1e-12)

    def test_free_surface_waveform_and_checkpoint_adjoint_accuracy(self):
        nz, nx, nt, nabc = 40, 48, 80, 18
        dx, dt = 12.5, 0.001
        vp = np.full((nz, nx), 1500.0, dtype=np.float32)
        rho = np.full((nz, nx), 1000.0, dtype=np.float32)
        pulse = make_ricker(nt, dt, 20.0, t0=0.03)
        survey = _make_survey(
            nt=nt, dt=dt, f0=20.0, src_x=(24,), src_z=(3,),
            rcv_x=np.array([24, 24, 24]), rcv_z=np.array([1, 2, 6]), pulse=pulse,
        )
        model = AcousticModel(
            0.0, 0.0, nx, nz, dx, dx, vp=vp, rho=rho,
            vp_bound=(1400.0, 3000.0), auto_update_rho=False,
            free_surface=True, abc_type="pml", nabc=nabc, device="cpu", dtype=torch.float32,
        )
        prop_ad = AcousticPropagator(model, survey, device="cpu", dtype=torch.float32, backend="adfwi", record_velocity=True)
        prop_dw = AcousticPropagator(model, survey, device="cpu", dtype=torch.float32, backend="deepwave", record_velocity=True)
        out_ad = prop_ad.forward(checkpoint_segments=0)
        out_dw = prop_dw.forward(checkpoint_segments=0)
        self.assertLess(_rel_l2(out_dw["p"], out_ad["p"]), 1e-5)
        self.assertLess(_rel_l2(out_dw["w"], out_ad["w"]), 1e-5)

        # FP64 free_surface=True + checkpoint_segments=4 伴随精度与非分段等价性（vp 与 rho）
        nt_adj = 240
        pulse_adj = make_ricker(nt_adj, dt, 15.0, t0=0.04)
        z = np.arange(nz)[:, None]
        x = np.arange(nx)[None, :]
        vp64 = np.broadcast_to(np.where(z < 12, 1500.0, 2100.0), (nz, nx)).astype(np.float64).copy()
        rho64 = np.broadcast_to(np.where(z < 12, 1000.0, 1800.0), (nz, nx)).astype(np.float64).copy()
        vp_true = vp64 + 180.0 * np.exp(-((z - 12.0) / 3.5) ** 2 - ((x - 24.0) / 8.0) ** 2)
        rho_true = rho64 + 120.0 * np.exp(-((z - 12.0) / 3.5) ** 2 - ((x - 24.0) / 8.0) ** 2)
        src_x = torch.tensor([20, 28])
        src_z = torch.tensor([2, 2])
        rcv_x = torch.arange(12, 37, 4)
        rcv_z = torch.full_like(rcv_x, 2)
        wave = torch.as_tensor(pulse_adj, dtype=torch.float64)[None, :].expand(2, -1)
        obs = dw_mod.forward_deepwave_acoustic(
            nx, nz, dx, dx, dt, nabc, True, src_x, src_z, wave, rcv_x, rcv_z,
            torch.as_tensor(vp_true), torch.as_tensor(rho_true),
            pml_freq=15.0, max_vel=3000.0, checkpoint_segments=0,
            device="cpu", dtype=torch.float64, record_velocity=False,
        )["p"].detach()

        def obj(v_tensor, r_tensor, segs=0):
            pred = dw_mod.forward_deepwave_acoustic(
                nx, nz, dx, dx, dt, nabc, True, src_x, src_z, wave, rcv_x, rcv_z,
                v_tensor, r_tensor,
                pml_freq=15.0, max_vel=3000.0, checkpoint_segments=segs,
                device="cpu", dtype=torch.float64, record_velocity=False,
            )["p"]
            return 0.5 * dt * (pred - obs).square().sum()

        vp0 = torch.as_tensor(vp64)
        rho0 = torch.as_tensor(rho64)
        err_fd_vp, _, grad_vp_ref = _directional_derivative_check(
            lambda v: obj(v, rho0, 0), vp0, (1e-2, 2e-3)
        )
        self.assertLess(err_fd_vp, 1e-7)

        v_ref = vp0.clone().requires_grad_(True)
        r_ref = rho0.clone().requires_grad_(True)
        obj(v_ref, r_ref, 0).backward()

        v_ck = vp0.clone().requires_grad_(True)
        r_ck = rho0.clone().requires_grad_(True)
        obj(v_ck, r_ck, 4).backward()
        self.assertLess(_rel_l2(v_ck.grad, v_ref.grad), 1e-12)
        self.assertLess(_rel_l2(r_ck.grad, r_ref.grad), 1e-12)

    def test_joint_vp_rho_adjoint_including_nonfrozen_source_cell_fp64_and_fp32(self):
        nz, nx, nt, nabc = 36, 44, 60, 16
        dx, dt = 12.5, 0.001
        z = np.arange(nz)[:, None]
        x = np.arange(nx)[None, :]
        # 炮点 (z=8, x=18/26) 位于非冻结变速变密度区域内
        vp_bg = (1800.0 + 18.0 * z + 60.0 * np.sin(x / 6.0)).astype(np.float64)
        rho_bg = (1600.0 + 10.0 * z + 40.0 * np.cos(x / 7.0)).astype(np.float64)
        vp_true = vp_bg + 150.0 * np.exp(-((z - 16.0) / 4.0) ** 2 - ((x - 22.0) / 7.0) ** 2)
        rho_true = rho_bg + 110.0 * np.exp(-((z - 16.0) / 4.0) ** 2 - ((x - 22.0) / 7.0) ** 2)
        pulse = make_ricker(nt, dt, 18.0, t0=0.025)
        src_x = torch.tensor([18, 26])
        src_z = torch.tensor([8, 8])
        rcv_x = torch.arange(10, 35, 4)
        rcv_z = torch.full_like(rcv_x, 8)

        for dtype, steps, limit in (
            (torch.float64, (1e-2, 2e-3), 1e-6),
            (torch.float32, (2.0, 0.5, 0.25), 2e-3),
        ):
            with self.subTest(dtype=str(dtype)):
                wave = torch.as_tensor(pulse, dtype=dtype)[None, :].expand(2, -1)
                vp_t = torch.as_tensor(vp_bg, dtype=dtype)
                rho_t = torch.as_tensor(rho_bg, dtype=dtype)
                obs = dw_mod.forward_deepwave_acoustic(
                    nx, nz, dx, dx, dt, nabc, False, src_x, src_z, wave, rcv_x, rcv_z,
                    torch.as_tensor(vp_true, dtype=dtype), torch.as_tensor(rho_true, dtype=dtype),
                    pml_freq=18.0, max_vel=3500.0, checkpoint_segments=0,
                    device="cpu", dtype=dtype, record_velocity=False,
                )["p"].detach()

                def loss_vp(v_in, segs=0):
                    p = dw_mod.forward_deepwave_acoustic(
                        nx, nz, dx, dx, dt, nabc, False, src_x, src_z, wave, rcv_x, rcv_z,
                        v_in, rho_t, pml_freq=18.0, max_vel=3500.0, checkpoint_segments=segs,
                        device="cpu", dtype=dtype, record_velocity=False,
                    )["p"]
                    return 0.5 * dt * (p - obs).square().sum()

                def loss_rho(r_in, segs=0):
                    p = dw_mod.forward_deepwave_acoustic(
                        nx, nz, dx, dx, dt, nabc, False, src_x, src_z, wave, rcv_x, rcv_z,
                        vp_t, r_in, pml_freq=18.0, max_vel=3500.0, checkpoint_segments=segs,
                        device="cpu", dtype=dtype, record_velocity=False,
                    )["p"]
                    return 0.5 * dt * (p - obs).square().sum()

                err_vp, _, g_vp = _directional_derivative_check(loss_vp, vp_t, steps, seed=101)
                err_rho, _, g_rho = _directional_derivative_check(loss_rho, rho_t, steps, seed=202)
                self.assertLess(err_vp, limit, f"{dtype} vp rel_err={err_vp}")
                self.assertLess(err_rho, limit, f"{dtype} rho rel_err={err_rho}")

                # 联合反传 + checkpoint_segments=4 等价校验
                v_ck = vp_t.clone().requires_grad_(True)
                r_ck = rho_t.clone().requires_grad_(True)
                p_ck = dw_mod.forward_deepwave_acoustic(
                    nx, nz, dx, dx, dt, nabc, False, src_x, src_z, wave, rcv_x, rcv_z,
                    v_ck, r_ck, pml_freq=18.0, max_vel=3500.0, checkpoint_segments=4,
                    device="cpu", dtype=dtype, record_velocity=False,
                )["p"]
                (0.5 * dt * (p_ck - obs).square().sum()).backward()
                self.assertLess(_rel_l2(v_ck.grad, g_vp), 1e-5)
                self.assertLess(_rel_l2(r_ck.grad, g_rho), 1e-5)

        # 单独检验炮点单元处 s = a / (rho * vp^2) 与 ADFWI 压力率源在 vp 梯度上的精确一致
        vp_h = torch.full((32, 40), 2000.0, dtype=torch.float64)
        rho_h = torch.full((32, 40), 1800.0, dtype=torch.float64)
        sx1, sz1 = torch.tensor([18]), torch.tensor([14])
        rx1, rz1 = torch.tensor([22, 20]), torch.tensor([14, 17])
        rate1 = torch.zeros((1, 25), dtype=torch.float64)
        rate1[0, 0] = 1.0
        rate1[0, 2] = -0.6
        profiles = tuple(torch.as_tensor(p, dtype=torch.float64) for p in sp.split_pml_profiles(40, 32, dx, dx, 16, 3000.0))

        v_ad = vp_h.clone().requires_grad_(True)
        out_ad = sp.forward_split_pml(40, 32, dx, dx, dt, 16, sx1, sz1, rate1, rx1, rz1, profiles, v_ad, rho_h,
                                      checkpoint_segments=0, device="cpu", dtype=torch.float64, record_velocity=False)
        (0.5 * out_ad["p"].square().sum()).backward()

        v_dw = vp_h.clone().requires_grad_(True)
        r_dw = rho_h.clone().requires_grad_(True)
        out_dw = dw_mod.forward_deepwave_acoustic(
            40, 32, dx, dx, dt, 16, False, sx1, sz1, rate1, rx1, rz1, v_dw, r_dw,
            pml_freq=10.0, max_vel=3000.0, checkpoint_segments=3,
            device="cpu", dtype=torch.float64, record_velocity=False,
        )
        (0.5 * out_dw["p"].square().sum()).backward()
        self.assertLess(_rel_l2(v_dw.grad, v_ad.grad), 1e-12)
        src_err = abs(float(v_dw.grad[14, 18] - v_ad.grad[14, 18])) / abs(float(v_ad.grad[14, 18]))
        self.assertLess(src_err, 1e-12)

        # 检验炮点单点 rho 偏导与有限差分严格一致
        eps = 1e-3
        dr = torch.zeros_like(rho_h)
        dr[14, 18] = 1.0
        with torch.no_grad():
            lp = float(0.5 * dw_mod.forward_deepwave_acoustic(
                40, 32, dx, dx, dt, 16, False, sx1, sz1, rate1, rx1, rz1, vp_h, rho_h + eps * dr,
                pml_freq=10.0, max_vel=3000.0, checkpoint_segments=0,
                device="cpu", dtype=torch.float64, record_velocity=False,
            )["p"].square().sum())
            lm = float(0.5 * dw_mod.forward_deepwave_acoustic(
                40, 32, dx, dx, dt, 16, False, sx1, sz1, rate1, rx1, rz1, vp_h, rho_h - eps * dr,
                pml_freq=10.0, max_vel=3000.0, checkpoint_segments=0,
                device="cpu", dtype=torch.float64, record_velocity=False,
            )["p"].square().sum())
        fd_src_rho = (lp - lm) / (2.0 * eps)
        self.assertLess(abs(float(r_dw.grad[14, 18]) - fd_src_rho) / abs(fd_src_rho), 1e-8)

    def test_illumination_callback_no_recompute_double_count_and_pad_exclusion(self):
        dtype = torch.float64
        nz, nx, nt, nabc = 36, 44, 30, 16
        dx, dt = 12.5, 0.001
        vp = torch.full((nz, nx), 2000.0, dtype=dtype)
        rho = torch.full((nz, nx), 1800.0, dtype=dtype)
        sx, sz = torch.tensor([16, 26]), torch.tensor([12, 12])
        rx, rz = torch.arange(10, 35, 4), torch.full((7,), 12)
        wave = torch.zeros((2, nt), dtype=dtype)
        wave[:, 0] = 1.0
        wave[:, 4] = -0.5

        # 1. 无分段照明场（含 record_velocity=True 以测试补零步 nt+1 排除）
        v0 = vp.clone().requires_grad_(True)
        out0 = dw_mod.forward_deepwave_acoustic(
            nx, nz, dx, dx, dt, nabc, False, sx, sz, wave, rx, rz, v0, rho,
            pml_freq=10.0, max_vel=3000.0, checkpoint_segments=0,
            device="cpu", dtype=dtype, record_velocity=True,
            record_illumination=True, illumination_callback_frequency=1,
        )
        e0_before = out0["forward_wavefield_p"].clone()
        (0.5 * out0["p"].square().sum()).backward()
        torch.testing.assert_close(out0["forward_wavefield_p"], e0_before)

        # 2. checkpoint_segments=4：验证 backward() 重计算期间不双倍叠加照明场，且与无分段严格一致
        v4 = vp.clone().requires_grad_(True)
        out4 = dw_mod.forward_deepwave_acoustic(
            nx, nz, dx, dx, dt, nabc, False, sx, sz, wave, rx, rz, v4, rho,
            pml_freq=10.0, max_vel=3000.0, checkpoint_segments=4,
            device="cpu", dtype=dtype, record_velocity=True,
            record_illumination=True, illumination_callback_frequency=1,
        )
        e4_before = out4["forward_wavefield_p"].clone()
        (0.5 * out4["p"].square().sum()).backward()
        torch.testing.assert_close(out4["forward_wavefield_p"], e4_before)
        self.assertLess(_rel_l2(out4["forward_wavefield_p"], out0["forward_wavefield_p"]), 1e-12)
        self.assertLess(_rel_l2(out4["forward_wavefield_u"], out0["forward_wavefield_u"]), 1e-12)
        self.assertLess(_rel_l2(out4["forward_wavefield_w"], out0["forward_wavefield_w"]), 1e-12)
        self.assertLess(_rel_l2(v4.grad, v0.grad), 1e-10)

        # 3. callback_frequency > 1 与分段兼容且反传不重复叠加
        vf = vp.clone().requires_grad_(True)
        outf = dw_mod.forward_deepwave_acoustic(
            nx, nz, dx, dx, dt, nabc, False, sx, sz, wave, rx, rz, vf, rho,
            pml_freq=10.0, max_vel=3000.0, checkpoint_segments=3,
            device="cpu", dtype=dtype, record_velocity=False,
            record_illumination=True, illumination_callback_frequency=3,
        )
        ef_before = outf["forward_wavefield_p"].clone()
        (0.5 * outf["p"].square().sum()).backward()
        torch.testing.assert_close(outf["forward_wavefield_p"], ef_before)
        self.assertGreater(float(ef_before.sum()), 0.0)


@unittest.skipUnless(HAS_DEEPWAVE and torch.cuda.is_available(), "requires deepwave + CUDA GPU")
class M2CudaMemoryAndEndToEndTests(unittest.TestCase):
    def test_cuda_zero_leak_both_checkpoint_paths_and_free_surface_memory(self):
        device = torch.device("cuda:0")
        nz, nx, nt, nabc = 96, 160, 240, 20
        dx, dt = 12.5, 0.001
        vp_base = torch.full((nz, nx), 2200.0, device=device, dtype=torch.float32)
        rho_base = torch.full((nz, nx), 1900.0, device=device, dtype=torch.float32)
        sx = torch.tensor([30, 60, 100, 130], device=device)
        sz = torch.full_like(sx, 4)
        rx = torch.arange(20, 141, 4, device=device)
        rz = torch.full_like(rx, 4)
        wave = torch.as_tensor(make_ricker(nt, dt, 12.0, t0=0.06), device=device, dtype=torch.float32)[None, :].expand(4, -1)

        # 路径 1 (checkpoint_segments=4, record_illumination=False) 与 路径 2 (run_segments, record_illumination=True)
        for label, free_surf, rec_illum in (
            ("all_pml_ckpt4_no_illum", False, False),
            ("all_pml_ckpt4_with_illum", False, True),
            ("free_surface_ckpt4_no_illum", True, False),
            ("free_surface_ckpt4_with_illum", True, True),
        ):
            with self.subTest(path=label):
                dw_mod.release_cuda_cache()
                torch.cuda.reset_peak_memory_stats(device)
                vp = vp_base.clone().requires_grad_(True)
                allocated_after = []
                for _ in range(5):
                    vp.grad = None
                    out = dw_mod.forward_deepwave_acoustic(
                        nx, nz, dx, dx, dt, nabc, free_surf, sx, sz, wave, rx, rz, vp, rho_base,
                        pml_freq=12.0, max_vel=4000.0, checkpoint_segments=4,
                        device=device, dtype=torch.float32, record_velocity=False,
                        record_illumination=rec_illum, illumination_callback_frequency=1,
                    )
                    loss = 0.5 * dt * out["p"].square().sum()
                    loss.backward()
                    del out, loss
                    torch.cuda.synchronize(device)
                    allocated_after.append(torch.cuda.memory_allocated(device))
                # 第 2 步起活动分配必须平稳（零 CPML 缓冲区泄漏，漂移 < 2 MiB）
                drift = max(allocated_after[1:]) - min(allocated_after[1:])
                self.assertLess(drift, 2 * 1024 * 1024, f"{label} live allocated drift={drift} bytes")

    def test_end_to_end_acoustic_fwi_and_dip_fwi_l2_and_ws_duot(self):
        device = "cuda:0"
        nz, nx, nt, nabc = 48, 64, 280, 16
        dx, dt, f0 = 12.5, 0.001, 14.0
        z = np.arange(nz)[:, None]
        x = np.arange(nx)[None, :]
        water = (z < 8).repeat(nx, axis=1)
        vp_init = np.where(water, 1500.0, np.where(z < 24, 2000.0, 2350.0)).astype(np.float32)
        rho = np.where(water, 1000.0, np.where(z < 24, 1800.0, 2050.0)).astype(np.float32)
        anomaly = (180.0 * np.exp(-((z - 14.0) / 4.0) ** 2 - ((x - 32.0) / 10.0) ** 2)).astype(np.float32)
        vp_true = vp_init + np.where(water, 0.0, anomaly)

        pulse = make_ricker(nt, dt, f0, t0=0.05)
        survey = _make_survey(
            nt=nt, dt=dt, f0=f0,
            src_x=(14, 26, 38, 50), src_z=(3, 3, 3, 3),
            rcv_x=np.arange(10, 55, 4), rcv_z=np.full(12, 3),
            pulse=pulse,
        )

        # 生成同后端 Deepwave 合成观测
        true_model = AcousticModel(
            0.0, 0.0, nx, nz, dx, dx, vp=vp_true, rho=rho,
            vp_bound=(1400.0, 3500.0), water_layer_mask=water,
            auto_update_rho=False, free_surface=False, nabc=nabc, device=device,
        )
        obs_prop = AcousticPropagator(true_model, survey, device=device, backend="deepwave", record_velocity=False)
        obs_data = SeismicData(survey)
        with torch.no_grad():
            obs_data.record_data(obs_prop.forward(checkpoint_segments=0))

        ws_loss = Misfit_WS_dUOT(
            dt=dt, frequencies=(10.0, 14.0, 18.0), J=2, epsilon=0.002, rho=0.05,
            time_bin=4, chunk_size=32, tolerance=1e-6, max_iter=512,
        )
        l2_loss = Misfit_waveform_L2(dt=dt)

        # 1. AcousticFWI + L2（开启照明预条件，自动触发 record_illumination=True）
        m_l2 = AcousticModel(
            0.0, 0.0, nx, nz, dx, dx, vp=vp_init, rho=rho,
            vp_bound=(1400.0, 3500.0), vp_grad=True, water_layer_mask=water,
            auto_update_rho=False, free_surface=False, nabc=nabc, device=device,
        )
        p_l2 = AcousticPropagator(m_l2, survey, device=device, backend="deepwave", record_velocity=False)
        gp_l2 = GradProcessor(grad_mute=8, grad_smooth=1, forw_illumination=True, marine_or_land="marine", norm_grad=True)
        opt_l2 = torch.optim.Adam(m_l2.parameters(), lr=15.0)
        sch_l2 = torch.optim.lr_scheduler.StepLR(opt_l2, step_size=10, gamma=1.0)
        fwi_l2 = AcousticFWI(
            propagator=p_l2, model=m_l2, optimizer=opt_l2, scheduler=sch_l2,
            loss_fn=l2_loss, obs_data=obs_data, gradient_processor=gp_l2,
            waveform_normalize=False, cache_result=True,
        )
        self.assertTrue(p_l2.record_illumination)
        fwi_l2.forward(iteration=4, batch_size=2, checkpoint_segments=2)
        self.assertLess(fwi_l2.iter_loss[-1], fwi_l2.iter_loss[0])
        np.testing.assert_array_equal(m_l2.get_model("vp")[water], vp_init[water])

        # 2. AcousticFWI + WS-dUOT（无 gradient_processor 走快速无照明路径）
        m_ws = AcousticModel(
            0.0, 0.0, nx, nz, dx, dx, vp=vp_init, rho=rho,
            vp_bound=(1400.0, 3500.0), vp_grad=True, water_layer_mask=water,
            auto_update_rho=False, free_surface=False, nabc=nabc, device=device,
        )
        p_ws = AcousticPropagator(m_ws, survey, device=device, backend="deepwave", record_velocity=False)
        opt_ws = torch.optim.Adam(m_ws.parameters(), lr=12.0)
        sch_ws = torch.optim.lr_scheduler.StepLR(opt_ws, step_size=10, gamma=1.0)
        gp_ws = GradProcessor(grad_mute=8, grad_smooth=1, forw_illumination=False, marine_or_land="marine", norm_grad=True)
        fwi_ws = AcousticFWI(
            propagator=p_ws, model=m_ws, optimizer=opt_ws, scheduler=sch_ws,
            loss_fn=ws_loss, obs_data=obs_data, gradient_processor=gp_ws,
            waveform_normalize=False, cache_result=True,
        )
        self.assertFalse(p_ws.record_illumination)
        fwi_ws.forward(iteration=4, batch_size=2, checkpoint_segments=2)
        self.assertLess(fwi_ws.iter_loss[-1], fwi_ws.iter_loss[0])
        np.testing.assert_array_equal(m_ws.get_model("vp")[water], vp_init[water])

        # 3 & 4. DIP_AcousticFWI (CNN) + L2 和 WS-dUOT（冻结水层增量，与 DR-FWI SedimentDelta 一致）
        class _WaterFrozenDelta(torch.nn.Module):
            def __init__(self, net, water_rows):
                super().__init__()
                self.net = net
                self.water_rows = water_rows

            def forward(self):
                delta = self.net()[self.water_rows:]
                return torch.nn.functional.pad(delta, (0, 0, self.water_rows, 0))

        for tag, loss_fn, lr in (("dip_l2", l2_loss, 5e-3), ("dip_ws", ws_loss, 5e-3)):
            with self.subTest(case=tag):
                torch.manual_seed(1234)
                cnn = DIP_CNN(
                    (nz, nx), in_channels=[8, 16, 8], unit=50.0,
                    dropout_prob=0.0, random_state_num=16, device=device,
                ).to(device)
                with torch.no_grad():
                    cnn.CNN_out[0].weight.zero_()
                dip_net = _WaterFrozenDelta(cnn, water_rows=8)
                dip_model = DIP_AcousticModel(
                    0.0, 0.0, nx, nz, dx, dx,
                    DIP_model_vp=dip_net, reparameterization_strategy="vel_diff",
                    vp_init=vp_init, rho_init=rho, vp_bound=(1400.0, 3500.0),
                    water_layer_mask=water, auto_update_rho=False,
                    free_surface=False, nabc=nabc, device=device,
                )
                dip_prop = AcousticPropagator(dip_model, survey, device=device, backend="deepwave", record_velocity=False)
                gp_dip = GradProcessor(grad_mute=8, grad_smooth=0, forw_illumination=False, marine_or_land="marine", norm_grad=False)
                opt_dip = torch.optim.Adam(dip_model.DIP_model_vp.parameters(), lr=lr)
                sch_dip = torch.optim.lr_scheduler.StepLR(opt_dip, step_size=10, gamma=1.0)
                dip_fwi = DIP_AcousticFWI(
                    propagator=dip_prop, model=dip_model, optimizer=opt_dip, scheduler=sch_dip,
                    loss_fn=loss_fn, obs_data=obs_data, gradient_processor=gp_dip,
                    waveform_normalize=False, cache_result=True,
                )
                dip_fwi.forward(iteration=4, batch_size=2, checkpoint_segments=2)
                self.assertLess(dip_fwi.iter_loss[-1], dip_fwi.iter_loss[0])
                np.testing.assert_array_equal(dip_model.get_model("vp")[water], vp_init[water])


if __name__ == "__main__":
    unittest.main(verbosity=2)
