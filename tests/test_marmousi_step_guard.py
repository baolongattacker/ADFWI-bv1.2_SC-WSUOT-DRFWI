"""CPU 回归验证，覆盖物理步保护的完整回退及固定切频分母。"""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/DR-FWI/validation_next"))
from step_guard import PhysicalStepGuard, StepRejected


class ParameterGrid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vp = torch.nn.Parameter(torch.full((10, 10), 2000., dtype=torch.float64))


class RecordingAdam(torch.optim.Adam):
    def __init__(self, model, **kwargs):
        super().__init__(model.parameters(), **kwargs)
        self.model = model
        self.calls = []
        self.pollute_grad = False

    def step(self, closure=None):
        self.calls.append((self.model.vp.detach().clone(), self.model.vp.grad.clone(), deepcopy(self.state_dict())))
        result = super().step(closure)
        if self.pollute_grad:
            self.model.vp.grad = None
            self.pollute_grad = False
        return result


class StepGuardTest(unittest.TestCase):
    def setUp(self):
        self.model = ParameterGrid()
        self.adam = RecordingAdam(self.model, lr=30.)
        self.schedule = torch.optim.lr_scheduler.StepLR(self.adam, step_size=1, gamma=1.)
        self.sediment = torch.ones_like(self.model.vp, dtype=torch.bool)
        self.model.vp.grad = torch.ones_like(self.model.vp)
        self.adam.step()
        self.schedule.step()
        self.adam.calls.clear()
        self.previous = self.model.vp.detach().clone()

    def guard(self, **options):
        return PhysicalStepGuard(self.sediment, {"region": self.sediment}, (1400., 4800.), **options)

    def assert_adam_moments_equal(self, left, right):
        self.assertEqual(left["state"].keys(), right["state"].keys())
        for key in left["state"]:
            self.assertEqual(left["state"][key].keys(), right["state"][key].keys())
            for item in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(left["state"][key][item], right["state"][key][item], rtol=0, atol=0)

    def test_retries_restore_grad_moments_and_lrs(self):
        original_gradient = self.model.vp.grad.clone()
        original_state = deepcopy(self.adam.state_dict())
        self.adam.pollute_grad = True
        candidate, attempts = self.guard(max_rms=10.).step(
            self.model, self.adam, self.schedule, self.previous, lambda: self.model.vp)
        self.assertEqual([row["lr"][0] for row in attempts], [30., 15., 7.5])
        self.assertEqual([row["reasons"] for row in attempts], [["rms"], ["rms"], []])
        for weights, gradient, state in self.adam.calls:
            torch.testing.assert_close(weights, self.previous, rtol=0, atol=0)
            torch.testing.assert_close(gradient, original_gradient, rtol=0, atol=0)
            self.assert_adam_moments_equal(state, original_state)
        torch.testing.assert_close(self.model.vp.grad, original_gradient, rtol=0, atol=0)
        self.assertEqual(int(self.adam.state[self.model.vp]["step"]), 2)
        self.assertEqual(self.schedule.base_lrs, [7.5])
        self.assertEqual(self.schedule.get_last_lr(), [7.5])
        self.assertEqual(self.schedule.last_epoch, 2)
        self.assertLess(float((candidate - self.previous).abs().max()), 7.51)

    def test_nan_gradient_and_velocity(self):
        self.model.vp.grad[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "非有限"):
            self.guard().step(self.model, self.adam, self.schedule, self.previous, lambda: self.model.vp)
        self.assertEqual(len(self.adam.calls), 0)
        self.model.vp.grad.fill_(1.)
        before = self.model.vp.grad.clone()
        with self.assertRaises(StepRejected) as failure:
            self.guard(max_retries=0).step(self.model, self.adam, self.schedule, self.previous,
                                           lambda: self.model.vp * float("nan"))
        self.assertEqual(failure.exception.attempts[0]["reasons"], ["nonfinite_velocity"])
        torch.testing.assert_close(self.model.vp, self.previous, rtol=0, atol=0)
        torch.testing.assert_close(self.model.vp.grad, before, rtol=0, atol=0)

    def test_local_p99_rejected_with_valid_rms(self):
        candidate = self.previous.clone()
        candidate[0, :2] += 80.
        stats = self.guard().inspect(self.previous, candidate)
        self.assertLess(stats["rms_m_s"], 15.)
        self.assertEqual(stats["reasons"], ["p99"])

    def test_exhaustion_leaves_original_parameters_and_schedule(self):
        state = deepcopy(self.adam.state_dict())
        schedule = deepcopy(self.schedule.state_dict())
        gradient = self.model.vp.grad.clone()
        with self.assertRaises(StepRejected) as failure:
            self.guard(max_rms=1., max_retries=1).step(
                self.model, self.adam, self.schedule, self.previous, lambda: self.model.vp)
        self.assertEqual(len(failure.exception.attempts), 2)
        self.assert_adam_moments_equal(state, self.adam.state_dict())
        self.assertEqual(state["param_groups"], self.adam.state_dict()["param_groups"])
        self.assertEqual(schedule, self.schedule.state_dict())
        torch.testing.assert_close(self.model.vp, self.previous, rtol=0, atol=0)
        torch.testing.assert_close(self.model.vp.grad, gradient, rtol=0, atol=0)


@unittest.skipUnless(find_spec("scipy") and find_spec("matplotlib"), "archived readiness script needs SciPy/Matplotlib")
class ReadinessTest(unittest.TestCase):
    def test_unmatched_event_is_a_failure_on_fixed_denominator(self):
        from diagnose_10hz_relay_readiness import cutover_gates, event_stats

        rows = [dict(event="first", offset_m=4500., matched=False),
                dict(event="first", offset_m=4500., matched=True, chi=1.),
                dict(event="first", offset_m=4500., matched=True, chi=.2),
                dict(event="late_candidate", offset_m=1500., matched=True, chi=.1)]
        stats = event_stats(rows)
        self.assertEqual(stats["first_far"]["total"], 3)
        self.assertEqual(stats["first_far"]["failed"], 2)
        start = dict(pressure_relative_l2=.5, events=stats)
        final = dict(pressure_relative_l2=.3, events=deepcopy(stats))
        self.assertEqual(cutover_gates(start, final), dict(pressure=True, first_far=False, late_all=True))
        final["events"]["first_far"]["total"] = 2
        with self.assertRaisesRegex(RuntimeError, "分母不同"):
            cutover_gates(start, final)


if __name__ == "__main__":
    unittest.main()
