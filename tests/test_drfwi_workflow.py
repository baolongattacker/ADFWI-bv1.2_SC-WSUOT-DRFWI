"""CPU 工作流契约，覆盖配置、目标求导、接力及历史目录边界。"""

from copy import deepcopy
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

DRFWI = Path(__file__).resolve().parents[1] / "examples/DR-FWI"
sys.path.insert(0, str(DRFWI))
from workflow.config import load_config
from workflow.data_io import atomic_checkpoint
from workflow.engine import _load_start
from workflow.model_loss import DT, ScaledLoss


class WorkflowContractTest(unittest.TestCase):
    def test_cli_help_from_another_directory(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as temp:
            for script, option in (("run_stage.py", "--resume"),
                                   ("eval_run.py", "--ckpt"), ("run_batch.py", "--jobs")):
                with self.subTest(script=script):
                    result = subprocess.run([sys.executable, str(DRFWI / "cli" / script), "--help"],
                                            cwd=temp, env=env, capture_output=True, text=True, check=True)
                    self.assertIn(option, result.stdout)

    def test_launcher_records_relocated_stage_and_workflow_sources(self):
        stage = DRFWI / "cli/run_stage.py"
        template = DRFWI / "configs/marmousi_221x601/stage1_6hz_l2.yaml"
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "cli_help"
            subprocess.run(
                [sys.executable, str(DRFWI / "cli/launch_experiment.py"), "--out", str(out),
                 "--config", str(template), "--seed", "1234",
                 "--", "examples/DR-FWI/cli/run_stage.py", "--help"],
                cwd=temp, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                capture_output=True, text=True, check=True,
            )
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["command"][2], str(stage))
            expected = [DRFWI / "launch_experiment.py", stage, *sorted((DRFWI / "workflow").glob("*.py"))]
            self.assertEqual(manifest["workflow_source_sha256"], {
                str(path.relative_to(DRFWI.parents[1])): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in expected
            })
            self.assertIn("--relay-from", (out / "logs/run.log").read_text(encoding="utf-8"))

    def test_required_scientific_parameters(self):
        template = DRFWI / "configs/marmousi_221x601/stage1_6hz_l2.yaml"
        valid = load_config(template, training=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.yaml"
            for section, key in ((None, "pml"), ("training", "center_sediment"),
                                 ("training", "loss_type")):
                with self.subTest(key=key):
                    incomplete = deepcopy(valid)
                    del (incomplete if section is None else incomplete[section])[key]
                    path.write_text(json.dumps(incomplete), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, key):
                        load_config(path, training=True)

    def test_squared_and_trace_norm_gradients(self):
        taper = np.ones((1, 2, 1), dtype=np.float32)
        mask = np.array([[True, False, True]])
        case = dict(config={"dt_s": DT}, taper=taper, mask=mask,
                    weight=np.ones_like(mask, dtype=np.float32), support_nt=2)
        quadratic = ScaledLoss("l2", 6, taper, mask, "cpu", 1.)
        syn = torch.tensor([[[3., 100., 0.], [4., 100., 0.]]], dtype=torch.float64, requires_grad=True)
        obs = torch.zeros_like(syn)
        ids = np.array([0])
        squared = quadratic.forward(syn, obs, ids)
        gradient_squared, = torch.autograd.grad(squared, syn)
        active = syn.detach() * torch.from_numpy(mask[:, None, :])
        torch.testing.assert_close(squared, torch.tensor(.5 * DT * 25, dtype=syn.dtype))
        torch.testing.assert_close(gradient_squared, DT * active)
        if all(find_spec(module) for module in ("scipy", "matplotlib", "skimage")):
            from run_marmousi_working_inversion import WindowedMisfit

            norm = WindowedMisfit(case, 3, "l2", "cpu").forward(syn, obs, ids)
            gradient_norm, = torch.autograd.grad(norm, syn)
            torch.testing.assert_close(norm, torch.tensor((DT * 25)**.5, dtype=syn.dtype))
            torch.testing.assert_close(gradient_norm, DT * active / norm.detach())

    def test_resume_keeps_state_and_relay_only_inherits_vp(self):
        start, vp = torch.tensor([[1500.], [2000.]]), torch.tensor([[1500.], [2005.]])
        bundle = dict(data={"start": start.numpy(), "rho": np.full((2, 1), 1000.)},
                      bounds=(1400., 4800.), sediment=np.array([[False], [True]]))
        parent = dict(dataset="marmousi_221x601", band_hz=6, training={"loss_type": "l2_squared"},
                      training_shots=[1], holdout_shots=[2], fingerprints={"manifest.json": "fixed"})
        cfg = {"training": {"first_step_rms_targets_m_s": [2.]}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pt"
            atomic_checkpoint(path, format=1, recipe=parent, initial_vp=start, vp=vp, update=3,
                              network={"weight": vp}, adam={"step": 3}, scheduler={"last_epoch": 3})
            initial, state, expected, provenance = _load_start(cfg, bundle, parent, path, None)
            np.testing.assert_array_equal(initial, start.numpy())
            np.testing.assert_array_equal(expected, vp.numpy())
            self.assertEqual((state["adam"]["step"], state["scheduler"]["last_epoch"]), (3, 3))
            self.assertEqual(provenance["source_update"], 3)
            target = dict(parent, band_hz=10)
            with self.assertRaisesRegex(ValueError, "续跑"):
                _load_start(cfg, bundle, target, path, None)
            with self.assertRaisesRegex(ValueError, "同频同目标"):
                _load_start(cfg, bundle, parent, None, path)
            initial, state, expected, _ = _load_start(cfg, bundle, target, None, path)
            self.assertIsNone(state)
            np.testing.assert_array_equal(initial, vp.numpy())
            np.testing.assert_array_equal(expected, vp.numpy())

    def test_archive_contains_only_historical_python_paths(self):
        root = DRFWI / "data"
        frozen = Path(__file__).with_name("drfwi_archived_python.txt").read_text(encoding="utf-8")
        paths = {path.relative_to(root).as_posix() for path in root.rglob("*.py")}
        self.assertEqual(sorted(paths - set(frozen.splitlines())), [])


if __name__ == "__main__":
    unittest.main()
