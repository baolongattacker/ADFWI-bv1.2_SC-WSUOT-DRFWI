"""M3 双后端 DR-FWI 工作流验收单测（零 skimage 依赖，兼容 deepwave01 / 公共 deepwave / 旧 adfwi）。

覆盖：
1. 双后端配置 schema（deepwave_cpml 显式锁定、4 种已验证失配、拒绝未实现占位配置、旧 YAML 兼容）；
2. 观测归档后端与边界指纹锁定，强制拦截跨后端混用；
3. l2_peak / hybrid / 直达波扣除 / 末端余弦渐灭窗 / 梯度平滑与 V4-DW 定义逐点数值等价；
4. deep_cnn 首步输出空间真实 FP32 物理标定与护栏强制拒步/异常后的完整权重/优化器/调度器/梯度回滚；
5. 多阶段升频接力、同阶段与跨阶段无损 --resume、以及 A10 GPU 显存双口径治理（70% 应急降级日志与 75% 硬上限）。
"""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
DRFWI = REPO / "examples/DR-FWI"
V4_DW = DRFWI / "a100_multiscale_v4_dw"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(DRFWI) not in sys.path:
    sys.path.insert(0, str(DRFWI))

from ADFWI.utils import wavelet as _adfwi_wavelet
from workflow._step_guard import PhysicalStepGuard, StepRejected
from workflow.config import load_config
from workflow.data_io import (
    backend_fingerprint,
    cosine_record_taper,
    load_data,
    read_json,
    verify_observation_backend,
    write_observation_bundle,
)
from workflow.engine import _first_step, guarded_step, run as run_workflow
from workflow.model_loss import (
    StageLoss,
    make_network,
    observation_peak,
    operator,
    peak_normalized_l2,
    pressure,
    smooth_sediment_gradient,
)

HAS_DEEPWAVE = importlib.util.find_spec("deepwave") is not None


def _make_ricker(nt, dt, f0, t0):
    _, w = _adfwi_wavelet(nt, dt, f0, t0=t0, amp0=1.0, type="ricker")
    return np.asarray(w, dtype=np.float32)


def _load_v4_dw_common():
    spec = importlib.util.spec_from_file_location("_v4_dw_common_ro", V4_DW / "common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_tiny_dual_bundle(root, *, backend="deepwave", device="cpu"):
    """构造小型双阶段（低频 -> 高频）自包含合成观测归档，含直达波与末端余弦窗。"""
    nz, nx, nt = 36, 48, 220
    dx, dz, dt = 12.5, 12.5, 0.001
    water_rows = 6
    bounds = (1400.0, 3500.0)
    z = np.arange(nz)[:, None]
    x = np.arange(nx)[None, :]
    water = (z < water_rows).repeat(nx, axis=1)

    vp_start = np.where(water, 1500.0, np.where(z < 18, 2000.0, 2350.0)).astype(np.float32)
    rho = np.where(water, 1000.0, np.where(z < 18, 1800.0, 2050.0)).astype(np.float32)
    anomaly = (180.0 * np.exp(-((z - 12.0) / 3.5) ** 2 - ((x - 24.0) / 8.0) ** 2)).astype(np.float32)
    vp_true = vp_start + np.where(water, 0.0, anomaly)
    vp_hom = np.full((nz, nx), 1500.0, dtype=np.float32)
    rho_hom = np.full((nz, nx), 1000.0, dtype=np.float32)

    source_x = np.array([12, 20, 28, 36, 24], dtype=np.int64)
    source_z = np.full(5, 2, dtype=np.int64)
    receiver_x = np.arange(8, 41, 4, dtype=np.int64)
    receiver_z = np.full(receiver_x.size, 2, dtype=np.int64)
    train_idx = np.array([0, 1, 2, 3], dtype=np.int64)
    holdout_idx = np.array([4], dtype=np.int64)

    if backend == "deepwave":
        pml = dict(
            type="deepwave_cpml",
            cells=16,
            max_vel_m_s=3500.0,
            pml_freq_hz=12.0,
            accuracy=4,
            strict_step_ratio_one=True,
            free_surface=False,
        )
    else:
        pml = dict(type="split_pml", cells=16, free_surface=False)

    base_cfg = dict(dataset="custom_acoustic", backend=backend, pml=pml)
    full_case = dict(
        source_x=source_x, source_z=source_z, receiver_x=receiver_x, receiver_z=receiver_z,
        rho=rho, dx_m=dx, dz_m=dz, dt_s=dt, water_rows=water_rows,
    )
    hom_case = dict(full_case, rho=rho_hom)
    taper_1d = cosine_record_taper(nt, dt, 0.04)
    taper_3d = taper_1d[None, :, None]

    bands = {}
    for key, f0 in (("band_10hz", 10.0), ("band_14hz", 14.0)):
        pulse = _make_ricker(nt, dt, f0, t0=0.05)
        p_true = pressure(full_case, vp_true, pulse, pml["cells"], device, cfg=base_cfg, bounds=bounds)
        p_direct = pressure(hom_case, vp_hom, pulse, pml["cells"], device, cfg=base_cfg, bounds=bounds)
        obs_pre = ((p_true - p_direct) * taper_3d).astype(np.float32)
        bands[key] = dict(
            obs=obs_pre,
            direct=p_direct.astype(np.float32),
            wavelet=pulse,
            taper=taper_1d,
            mask=np.ones((source_x.size, receiver_x.size), dtype=bool),
            obs_preprocessed=True,
        )

    manifest = write_observation_bundle(
        root,
        backend_fp=backend_fingerprint(base_cfg),
        vp_true=vp_true,
        vp_start=vp_start,
        rho=rho,
        dx_m=dx,
        dz_m=dz,
        dt_s=dt,
        water_rows=water_rows,
        bounds=bounds,
        source_x=source_x,
        source_z=source_z,
        receiver_x=receiver_x,
        receiver_z=receiver_z,
        train_indices=train_idx,
        holdout_indices=holdout_idx,
        bands=bands,
    )
    return base_cfg, manifest, (nz, nx, nt, water_rows)


class M3ConfigSchemaTests(unittest.TestCase):
    def _base_dw_cfg(self):
        return dict(
            dataset="custom_acoustic",
            backend="deepwave",
            observations="dummy/obs",
            band_hz=[2.5, 8.5],
            pml=dict(
                type="deepwave_cpml",
                cells=20,
                max_vel_m_s=4800.0,
                pml_freq_hz=10.0,
                accuracy=4,
                strict_step_ratio_one=True,
                free_surface=False,
            ),
            preprocessing=dict(subtract_direct=True, record_taper_s=0.25),
            training=dict(
                loss_type="l2_peak",
                parameterization="grid",
                center_sediment=False,
                updates=4,
                batch_size=2,
                checkpoint_segments=2,
                lr=5.0,
                adam_eps=1e-8,
                decay_every=10,
                decay=1.0,
                first_step_rms_targets_m_s=[2.0, 1.0],
                subsequent_guard=True,
            ),
        )

    def test_legacy_configs_remain_valid(self):
        templates = DRFWI / "configs"
        legacy = [*templates.glob("marmousi_221x601/*.yaml"), *templates.glob("marmousi_25m/*.yaml")]
        for path in sorted(legacy):
            with self.subTest(config=path.name):
                cfg = load_config(path, training=True)
                self.assertEqual(cfg.get("backend", "adfwi"), "adfwi")

    def test_deepwave_cpml_requires_explicit_locks_and_rejects_placeholders(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.yaml"
            valid = self._base_dw_cfg()
            p.write_text(json.dumps(valid), encoding="utf-8")
            self.assertEqual(load_config(p, training=True)["backend"], "deepwave")

            # 缺失显式锁定字段必须报错
            for missing_key in ("max_vel_m_s", "pml_freq_hz", "accuracy", "strict_step_ratio_one"):
                with self.subTest(missing=missing_key):
                    bad = deepcopy(valid)
                    del bad["pml"][missing_key]
                    p.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(p, training=True)

            # 后端与 PML 类型交叉错配必须报错
            bad_pair = deepcopy(valid)
            bad_pair["pml"] = {"type": "split_pml", "cells": 20}
            p.write_text(json.dumps(bad_pair), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(p, training=True)

            # 拒绝未实现的占位失配与加噪字段
            for bad_loss in ("envelope", "ot_1d", "1d_ot", "noisy_l2"):
                with self.subTest(bad_loss=bad_loss):
                    bad = deepcopy(valid)
                    bad["training"]["loss_type"] = bad_loss
                    p.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(p, training=True)

            bad_noise = deepcopy(valid)
            bad_noise["preprocessing"]["add_noise_snr_db"] = 20.0
            p.write_text(json.dumps(bad_noise), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(p, training=True)

            # hybrid 必须提供正 hybrid_weight
            hyb = deepcopy(valid)
            hyb["training"]["loss_type"] = "hybrid"
            p.write_text(json.dumps(hyb), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(p, training=True)
            hyb["training"]["hybrid_weight"] = 0.25
            p.write_text(json.dumps(hyb), encoding="utf-8")
            self.assertEqual(load_config(p, training=True)["training"]["loss_type"], "hybrid")


class M3BackendFingerprintTests(unittest.TestCase):
    def test_cross_backend_and_boundary_fingerprint_blocked(self):
        dw_cfg = dict(
            dataset="custom_acoustic",
            backend="deepwave",
            pml=dict(
                type="deepwave_cpml",
                cells=20,
                max_vel_m_s=4800.0,
                pml_freq_hz=10.0,
                accuracy=4,
                strict_step_ratio_one=True,
                free_surface=False,
            ),
        )
        ad_cfg = dict(
            dataset="custom_acoustic",
            backend="adfwi",
            pml=dict(type="split_pml", cells=64, free_surface=False),
        )
        dw_manifest = {"backend_fingerprint": backend_fingerprint(dw_cfg)}
        ad_manifest = {"backend_fingerprint": backend_fingerprint(ad_cfg)}
        legacy_manifest = {"training_shot_ids": [1, 2, 3]}  # 旧 Split-PML 归档无 backend_fingerprint

        # 同后端匹配通过
        verify_observation_backend(dw_manifest, dw_cfg)
        verify_observation_backend(ad_manifest, ad_cfg)
        verify_observation_backend(legacy_manifest, ad_cfg)

        # 跨后端混用必须拦截
        with self.assertRaisesRegex(ValueError, "跨后端"):
            verify_observation_backend(ad_manifest, dw_cfg)
        with self.assertRaisesRegex(ValueError, "跨后端"):
            verify_observation_backend(legacy_manifest, dw_cfg)
        with self.assertRaisesRegex(ValueError, "跨后端"):
            verify_observation_backend(dw_manifest, ad_cfg)

        # 同后端但关键边界参数（max_vel / pml_freq / accuracy / free_surface / cells）不一致必须拦截
        for field, bad_val in (
            ("max_vel_m_s", 4500.0),
            ("pml_freq_hz", 15.0),
            ("accuracy", 2),
            ("strict_step_ratio_one", False),
            ("free_surface", True),
            ("cells", 30),
        ):
            with self.subTest(field=field):
                mut = deepcopy(dw_cfg)
                mut["pml"][field] = bad_val
                with self.assertRaises(ValueError):
                    verify_observation_backend(dw_manifest, mut)


class M3LossAndPreprocessEquivalenceTests(unittest.TestCase):
    def test_v4_dw_record_taper_peak_l2_and_gradient_smoothing_equivalence(self):
        v4 = _load_v4_dw_common()
        # 1. 末端余弦渐灭窗与 V4-DW 完全一致
        taper_wf = cosine_record_taper(v4.NT, v4.DT, v4.CONFIG["wavelet"]["record_taper_s"])
        taper_v4 = v4.record_taper()
        np.testing.assert_array_equal(taper_wf, taper_v4)

        # 2. l2_peak（含零峰值道置 1）与 V4-DW observation_peak / peak_l2 完全等价
        rng = np.random.default_rng(2026)
        obs = torch.as_tensor(rng.standard_normal((2, 64, 5)), dtype=torch.float64)
        obs[0, :, 2] = 0.0  # 零峰值道
        direct = torch.as_tensor(rng.standard_normal((2, 64, 5)), dtype=torch.float64)
        pred_raw = torch.tensor(rng.standard_normal((2, 64, 5)), dtype=torch.float64, requires_grad=True)
        taper_1d = cosine_record_taper(64, 0.001, 0.02)
        taper_t = torch.as_tensor(taper_1d, dtype=torch.float64)[None, :, None]
        obs_pre = obs * taper_t

        peak_wf = observation_peak(obs_pre)
        peak_v4 = v4.observation_peak(obs_pre)
        torch.testing.assert_close(peak_wf, peak_v4, rtol=0.0, atol=0.0)
        self.assertEqual(float(peak_wf[0, 0, 2]), 1.0)

        syn_v4 = (pred_raw - direct) * taper_t
        loss_v4 = v4.peak_l2(syn_v4, obs_pre, peak_v4, dt=0.001)
        g_v4, = torch.autograd.grad(loss_v4, pred_raw)

        pred_wf = pred_raw.detach().clone().float().requires_grad_(True)
        stage_loss = StageLoss(
            "l2_peak",
            dt_s=0.001,
            nt=64,
            band=10,
            taper=taper_1d,
            mask=np.ones((2, 5), dtype=bool),
            device="cpu",
            obs_all=obs_pre.float().numpy(),
            direct_all=direct.float().numpy(),
            subtract_direct=True,
            obs_preprocessed=True,
        )
        loss_wf = stage_loss.forward(pred_wf, obs_pre.float(), np.array([0, 1]))
        g_wf, = torch.autograd.grad(loss_wf, pred_wf)
        torch.testing.assert_close(loss_wf.double(), loss_v4, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(g_wf.double(), g_v4, rtol=1e-5, atol=1e-7)

        # 3. 沉积层梯度反射高斯平滑与 V4-DW 完全一致且水层严格为零
        grad = torch.as_tensor(rng.standard_normal((40, 48)), dtype=torch.float64)
        s_wf = smooth_sediment_gradient(grad, water_rows=8, sigma_zx=[1.6, 2.4])
        s_v4 = v4.smooth_gradient(grad, water_rows=8, sigma_zx=[1.6, 2.4])
        torch.testing.assert_close(s_wf, s_v4, rtol=1e-14, atol=1e-14)
        self.assertEqual(float(s_wf[:8].abs().max()), 0.0)

        # 4. hybrid 失配严格等于 j_ws + w * j_l2_peak（值与梯度）
        ws_cfg = dict(frequencies=[8.0, 12.0], J=2, epsilon=0.005, rho=0.1,
                      time_bin=4, chunk_size=16, tolerance=1e-6, max_iter=256)
        w_l2 = 0.35
        obs_h = obs_pre.float()
        obs_h[0, :, 2] = 0.0
        p1 = pred_raw.detach().clone().float().requires_grad_(True)
        p2 = pred_raw.detach().clone().float().requires_grad_(True)
        p3 = pred_raw.detach().clone().float().requires_grad_(True)
        loss_ws = StageLoss("ws_duot", dt_s=0.001, nt=64, band=10, taper=taper_1d,
                            mask=np.ones((2, 5), dtype=bool), device="cpu",
                            obs_all=obs_h.numpy(), direct_all=direct.float().numpy(),
                            subtract_direct=True, obs_preprocessed=True, ws_config=ws_cfg)
        loss_l2 = StageLoss("l2_peak", dt_s=0.001, nt=64, band=10, taper=taper_1d,
                            mask=np.ones((2, 5), dtype=bool), device="cpu",
                            obs_all=obs_h.numpy(), direct_all=direct.float().numpy(),
                            subtract_direct=True, obs_preprocessed=True)
        loss_hyb = StageLoss("hybrid", dt_s=0.001, nt=64, band=10, taper=taper_1d,
                             mask=np.ones((2, 5), dtype=bool), device="cpu",
                             obs_all=obs_h.numpy(), direct_all=direct.float().numpy(),
                             subtract_direct=True, obs_preprocessed=True,
                             hybrid_weight=w_l2, ws_config=ws_cfg)
        ids = np.array([0, 1])
        v_ws = loss_ws.forward(p1, obs_h, ids)
        v_l2 = loss_l2.forward(p2, obs_h, ids)
        v_hyb = loss_hyb.forward(p3, obs_h, ids)
        torch.testing.assert_close(v_hyb, v_ws + w_l2 * v_l2, rtol=1e-6, atol=1e-8)
        g_ws, = torch.autograd.grad(v_ws, p1)
        g_l2, = torch.autograd.grad(v_l2, p2)
        g_hyb, = torch.autograd.grad(v_hyb, p3)
        torch.testing.assert_close(g_hyb, g_ws + w_l2 * g_l2, rtol=1e-5, atol=1e-6)
        self.assertEqual(len(loss_hyb.components), 1)
        self.assertIsNotNone(loss_hyb.components[0]["j_ws"])
        self.assertIsNotNone(loss_hyb.components[0]["j_l2"])


class M3CnnCalibrationAndRollbackTests(unittest.TestCase):
    def test_deep_cnn_first_step_calibration_and_full_guard_rollback(self):
        nz, nx, water_rows = 32, 40, 6
        vp_init = torch.full((nz, nx), 2000.0, dtype=torch.float32)
        vp_init[:water_rows] = 1500.0
        vp_target = vp_init.clone()
        vp_target[water_rows:] += 40.0
        sediment = torch.zeros((nz, nx), dtype=torch.bool)
        sediment[water_rows:] = True

        net = make_network(
            "deep_cnn", "cpu", shape=(nz, nx), water_rows=water_rows,
            center_sediment=False, cnn_channels=(8, 16, 8), cnn_unit=100.0, cnn_random_state_num=16,
        )
        # 零起步增量严格为零
        self.assertEqual(float(net().detach().abs().max()), 0.0)

        def velocity():
            return (vp_init + net()).clamp(1400.0, 3500.0)

        def cost(backward=False):
            v = vp_init + net()
            loss = 0.5 * (v[sediment] - vp_target[sediment]).square().mean()
            if backward:
                loss.backward()
            return float(loss.detach())

        opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-8)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=1.0)
        previous = velocity().detach().clone()
        opt.zero_grad(set_to_none=True)
        before = cost(backward=True)

        with tempfile.TemporaryDirectory() as tmp:
            candidate, cal = _first_step(
                net, opt, sch, lambda: velocity().detach().clone(), lambda: cost(backward=False),
                sediment, previous, before, [2.0, 1.0], Path(tmp),
            )
            self.assertTrue(abs(cal["measured_rms_m_s"] - 2.0) / 2.0 <= 0.05)
            self.assertLess(cal["loss_after"], before)
            self.assertEqual(float((candidate - previous)[~sediment].abs().max()), 0.0)
            self.assertEqual(sch.last_epoch, 1)

        # 第 2 步计算梯度后，构造必然拒步的护栏，验证完整权重/优化器/调度器/梯度回滚
        previous2 = candidate.detach().clone()
        opt.zero_grad(set_to_none=True)
        before2 = cost(backward=True)

        snap_weights = deepcopy(net.state_dict())
        snap_opt = deepcopy(opt.state_dict())
        snap_sch = deepcopy(sch.state_dict())
        snap_grads = [p.grad.detach().clone() for p in net.parameters()]

        # 强迫候选损失高于 1.25 * before2，从而在耗尽 max_retries 后抛出 StepRejected
        guard = PhysicalStepGuard(sediment, {"sediment": sediment}, (1400.0, 3500.0), max_rms=15.0, max_retries=2)
        with self.assertRaises(StepRejected) as ctx:
            guarded_step(
                guard, net, opt, sch, previous2, lambda: velocity().detach().clone(),
                evaluate=lambda: before2 * 2.0, current_loss=before2,
            )
        self.assertEqual(len(ctx.exception.attempts), 3)

        # 验证回滚后每一项状态与快照完全一致
        for key, ref_val in snap_weights.items():
            torch.testing.assert_close(net.state_dict()[key], ref_val, rtol=0.0, atol=0.0)
        self.assertEqual(sch.state_dict(), snap_sch)
        self.assertEqual(opt.state_dict()["param_groups"], snap_opt["param_groups"])
        for pid, st_ref in snap_opt["state"].items():
            for k, v_ref in st_ref.items():
                if torch.is_tensor(v_ref):
                    torch.testing.assert_close(opt.state_dict()["state"][pid][k], v_ref, rtol=0.0, atol=0.0)
                else:
                    self.assertEqual(opt.state_dict()["state"][pid][k], v_ref)
        for p, g_ref in zip(net.parameters(), snap_grads):
            torch.testing.assert_close(p.grad, g_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(velocity().detach(), previous2, rtol=0.0, atol=0.0)

        # 确认只读 _step_guard.py 未被修改（V4-DW 冻结清单仍完整）
        v4 = _load_v4_dw_common()
        manifest, fingerprint, settings = v4.validated_manifest()
        self.assertIsInstance(manifest, dict)
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(settings["deepwave_version"], "0.1.0")


@unittest.skipUnless(HAS_DEEPWAVE, "deepwave not installed")
class M3EngineMultiStageAndMemoryTests(unittest.TestCase):
    def _make_multistage_cfg(self, obs_dir, *, parameterization="grid", checkpoint_segments=2,
                             soft_limit=0.70, hard_limit=0.75, allow_fallback=True):
        return dict(
            dataset="custom_acoustic",
            backend="deepwave",
            observations=str(obs_dir),
            pml=dict(
                type="deepwave_cpml",
                cells=16,
                max_vel_m_s=3500.0,
                pml_freq_hz=12.0,
                accuracy=4,
                strict_step_ratio_one=True,
                free_surface=False,
            ),
            preprocessing=dict(subtract_direct=True, record_taper_s=0.04),
            stages=[
                dict(
                    name="stage_10hz",
                    band_hz=10,
                    file="band_10hz",
                    updates=2,
                    loss_type="l2_peak",
                    first_step_rms_targets_m_s=[2.0, 1.0],
                    grad_sigma_zx=[1.0, 1.0],
                ),
                dict(
                    name="stage_14hz",
                    band_hz=14,
                    file="band_14hz",
                    updates=2,
                    loss_type="hybrid",
                    hybrid_weight=1.0,
                    ws_config=dict(
                        frequencies=[10.0, 14.0],
                        J=2,
                        epsilon=0.005,
                        rho=0.1,
                        time_bin=4,
                        chunk_size=32,
                        tolerance=1e-5,
                        max_iter=256,
                    ),
                    first_step_rms_targets_m_s=[2.0, 1.0],
                ),
            ],
            training=dict(
                loss_type="l2_peak",
                parameterization=parameterization,
                center_sediment=False,
                updates=4,
                batch_size=2,
                checkpoint_segments=checkpoint_segments,
                lr=2.0 if parameterization == "grid" else 1e-3,
                adam_eps=1e-8,
                decay_every=10,
                decay=1.0,
                subsequent_guard=True,
                cnn_channels=[8, 16, 8],
                cnn_unit=50.0,
                cnn_random_state_num=16,
                memory_soft_limit_fraction=soft_limit,
                memory_hard_limit_fraction=hard_limit,
                allow_segment_fallback=allow_fallback,
            ),
        )

    def test_multistage_relay_and_cross_stage_resume_on_deepwave(self):
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            obs_dir = Path(tmp) / "obs_dw"
            _build_tiny_dual_bundle(obs_dir, backend="deepwave", device=dev)
            cfg = self._make_multistage_cfg(obs_dir, parameterization="grid")

            # 跨后端配置加载同一 Deepwave 观测归档必须被拦截
            ad_cfg = deepcopy(cfg)
            ad_cfg["backend"] = "adfwi"
            ad_cfg["pml"] = dict(type="split_pml", cells=16, free_surface=False)
            with self.assertRaisesRegex(ValueError, "跨后端"):
                load_data(ad_cfg, stage=cfg["stages"][0])

            # 1. 连续 2 阶段（l2_peak -> hybrid）完整 4 步
            out_full = Path(tmp) / "run_full"
            run_workflow(cfg, 1234, out_full, device=dev)
            self.assertTrue((out_full / "artifacts/stage_models/stage_10hz.npz").is_file())
            self.assertTrue((out_full / "artifacts/stage_models/stage_14hz.npz").is_file())
            self.assertTrue((out_full / "report/first_step_gate_stage_10hz.json").is_file())
            self.assertTrue((out_full / "report/first_step_gate_stage_14hz.json").is_file())
            self.assertEqual(read_json(out_full / "report/continuity_stage_14hz.json")["max_absolute_m_s"], 0.0)
            eval_doc = read_json(out_full / "report/evaluation.json")
            self.assertIn("holdout", eval_doc)

            # 2. 跨阶段断点续跑（先跑前 2 步停在 stage_10hz 末，再 --resume 跑完 stage_14hz）
            out_p1 = Path(tmp) / "run_part1"
            out_p2 = Path(tmp) / "run_part2"
            run_workflow(cfg, 1234, out_p1, device=dev, max_updates=2)
            run_workflow(cfg, 1234, out_p2, resume=out_p1 / "artifacts/checkpoint.pt", device=dev, max_updates=4)
            vp_full = np.load(out_full / "artifacts/final_model.npz")["vp"]
            vp_resumed = np.load(out_p2 / "artifacts/final_model.npz")["vp"]
            self.assertLess(float(np.abs(vp_full - vp_resumed).max()), 1e-4)
            recipe_p2 = read_json(out_p2 / "artifacts/recipe.json")
            self.assertTrue(recipe_p2["optimizer_reset"])

            # 3. 阶段内断点续跑（先跑 1 步停在 stage_10hz 中途，再 --resume 跑完第 2 步）
            out_mid1 = Path(tmp) / "run_mid1"
            out_mid2 = Path(tmp) / "run_mid2"
            run_workflow(cfg, 1234, out_mid1, device=dev, max_updates=1)
            run_workflow(cfg, 1234, out_mid2, resume=out_mid1 / "artifacts/checkpoint.pt", device=dev, max_updates=2)
            vp_s1_full = np.load(out_full / "artifacts/stage_models/stage_10hz.npz")["vp"]
            vp_s1_mid = np.load(out_mid2 / "artifacts/stage_models/stage_10hz.npz")["vp"]
            self.assertLess(float(np.abs(vp_s1_full - vp_s1_mid).max()), 1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA GPU")
    def test_cuda_memory_governance_soft_fallback_and_hard_gate(self):
        dev = "cuda:0"
        with tempfile.TemporaryDirectory() as tmp:
            obs_dir = Path(tmp) / "obs_dw_mem"
            _build_tiny_dual_bundle(obs_dir, backend="deepwave", device=dev)

            # A. 正常 70%/75% 阈值运行，核验 metrics.jsonl 记录双口径 allocated/reserved
            cfg_ok = self._make_multistage_cfg(obs_dir, parameterization="deep_cnn", checkpoint_segments=2)
            out_ok = Path(tmp) / "mem_ok"
            run_workflow(cfg_ok, 1234, out_ok, device=dev, max_updates=2)
            lines = [json.loads(line) for line in (out_ok / "report/metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            for row in lines:
                mem = row["memory"]
                self.assertGreater(mem["peak_allocated_bytes"], 0)
                self.assertGreaterEqual(mem["peak_reserved_bytes"], mem["peak_allocated_bytes"])
                self.assertGreater(mem["peak_memory_fraction"], 0.0)
                self.assertLess(mem["peak_memory_fraction"], 0.75)

            # B. 极低软阈值触发应急分段降级，验证显式写入 memory_events.jsonl 与 history
            cfg_soft = self._make_multistage_cfg(
                obs_dir, parameterization="grid", checkpoint_segments=2,
                soft_limit=1e-6, hard_limit=0.75, allow_fallback=True,
            )
            out_soft = Path(tmp) / "mem_soft"
            run_workflow(cfg_soft, 1234, out_soft, device=dev, max_updates=2)
            events = [
                json.loads(line)
                for line in (out_soft / "report/memory_events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(any(ev["trigger"] == "soft_limit_70pct" and ev["new_segments"] == 4 for ev in events))
            rows_soft = [
                json.loads(line)
                for line in (out_soft / "report/metrics.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(rows_soft[0]["memory"]["effective_checkpoint_segments"], 2)
            self.assertEqual(rows_soft[1]["memory"]["effective_checkpoint_segments"], 4)

            # C. 硬上限触发必须显式报错拦截
            cfg_hard = self._make_multistage_cfg(
                obs_dir, parameterization="grid", checkpoint_segments=2,
                soft_limit=1e-7, hard_limit=1e-6, allow_fallback=True,
            )
            out_hard = Path(tmp) / "mem_hard"
            with self.assertRaisesRegex(RuntimeError, "硬上限"):
                run_workflow(cfg_hard, 1234, out_hard, device=dev, max_updates=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
