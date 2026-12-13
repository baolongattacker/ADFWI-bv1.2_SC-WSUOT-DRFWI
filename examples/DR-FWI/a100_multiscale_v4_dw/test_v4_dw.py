"""V4-DW 离线门禁，使用 unittest，跨环境验证 SciPy 平滑参考。"""

from copy import deepcopy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import common as c


class EntryChecks(unittest.TestCase):

    def test_smoothing_against_scipy(self):
        # SciPy mirror 与 PyTorch reflect 都围绕边界样点中心反射。
        gradient = np.random.default_rng(1234).normal(size=(60, 54)).astype(np.float32)
        water = 37
        with TemporaryDirectory(dir=c.ROOT) as directory:
            job = Path(directory)
            c.save_npz(job / "request.npz", gradient=gradient, water_rows=np.array(water))
            c.aux_run("smooth-reference", job)
            expected = c.read_npz(job / "result.npz")
            for stage in c.STAGES:
                actual = c.smooth_gradient(torch.from_numpy(gradient), water, stage["sigma_zx"]).numpy()
                error = c.relative_l2(actual, expected[stage["name"]])
                print(f"平滑 {stage['name']} 相对误差 {error:.3g}")
                self.assertLess(error, 1e-6)
                self.assertTrue((actual[:water] == 0).all())

    def test_manifest_actual_bytes(self):
        with TemporaryDirectory() as location:
            path = Path(location) / "manifest.json"
            doc = {"字段": [20, 160]}
            digest = c.write_manifest(path, doc)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(c.read_json(path), doc)
            path.write_bytes(path.read_bytes().rstrip(b"\n"))
            self.assertNotEqual(digest, c.sha(path))

    def test_microbatch(self):
        generator = torch.Generator().manual_seed(1234)
        z = np.arange(36)[:, None]
        x = np.arange(52)[None, :]
        base = np.broadcast_to(np.where(z < 12, 1500., 2100.), (36, 52)).astype(np.float64).copy()
        rho = np.broadcast_to(np.where(z < 12, 1000., 1840.), base.shape).copy()
        vp_true = base + 85 * np.exp(-((z - 15.) / 4)**2 - ((x - 23.) / 8)**2)
        source_x = np.arange(13, 37, 4)
        nr, nt = 5, 200
        models = dict(source_x=source_x, source_z=np.full(6, 5), receiver_x=np.arange(16, 31, 3),
                      receiver_z=np.full(nr, 5), rho=rho)
        t = np.arange(nt) * c.DT
        pulse = np.exp(-((t - .04) / .012)**2)
        truth = c.make_operator(models, vp_true, pulse, 12, "cpu")
        obs = torch.from_numpy(c.pressure(truth, np.arange(6), 4)).double()
        amp = obs.abs().max()
        obs += .001 * amp * torch.randn(obs.shape, generator=generator, dtype=obs.dtype)
        op = c.make_operator(models, base, pulse, 12, "cpu", trainable=True)
        direct = torch.zeros_like(obs)
        taper = torch.ones((1, nt, 1), dtype=torch.float64)
        peak = c.observation_peak(obs)
        # 与 V4 相同，逐批累加样点平方和，不除以批次炮数。
        common = (op, obs, direct, peak, taper, np.arange(6))
        full = c.training_loss(*common, 6, 3, backward=True)
        gradient = op.model.vp.grad.clone()
        split = c.training_loss(*common, 4, 3, backward=True)
        grad_error = c.relative_l2(op.model.vp.grad.numpy(), gradient.numpy())
        loss_error = abs(split - full) / full
        print(f"微批 6 vs 4+2，梯度相对误差 {grad_error:.3g}，损失 {loss_error:.3g}")
        self.assertLess(grad_error, 1e-5)
        self.assertLess(loss_error, 1e-5)

    def test_adam_rollback(self):
        truth = torch.full((20, 12), 1800.)
        water = torch.zeros_like(truth, dtype=torch.bool)
        water[:3] = True
        vp = truth.clone().requires_grad_(True)
        vp.grad = (~water).float()
        guard = c.make_guard({"sediment": (~water).numpy()}, "cpu")
        adam = c.make_adam(vp, 2., 1e-8)
        scheduler = c.make_scheduler(adam, 20)
        c.guarded_update(vp, truth, water, adam, scheduler, guard, 1., lambda: .9)
        old_vp, old_grad = vp.detach().clone(), vp.grad.clone()
        before, schedule = deepcopy(adam.state_dict()), deepcopy(scheduler.state_dict())
        with self.assertRaises(c.StepRejected):
            c.guarded_update(vp, truth, water, adam, scheduler, guard, 1., lambda: 2.)
        self.assertTrue(torch.equal(vp, old_vp) and torch.equal(vp.grad, old_grad))
        after = adam.state_dict()
        self.assertEqual(after["param_groups"], before["param_groups"])
        self.assertEqual(scheduler.state_dict(), schedule)
        self.assertEqual(after["state"].keys(), before["state"].keys())
        for key, state in before["state"].items():
            for label, value in state.items():
                self.assertTrue(torch.equal(value, after["state"][key][label]), label)


if __name__ == "__main__":
    unittest.main(verbosity=2)
