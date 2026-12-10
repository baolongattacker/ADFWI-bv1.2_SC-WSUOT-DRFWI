"""试探并接受有界的实际 Vp 更新，拒绝时回退网络、Adam 和调度器。"""

from copy import deepcopy
from math import isfinite

import torch


class StepRejected(RuntimeError):
    def __init__(self, attempts):
        self.attempts = attempts
        super().__init__("物理更新重试耗尽")


class PhysicalStepGuard:
    """速度场与掩码为 [z,x]，速度及更新阈值为 m/s。"""

    def __init__(self, sediment, regions, bounds, *, max_rms=15., max_p99=60.,
                 max_clip=.02, backoff=.5, max_retries=5):
        if not (0 < max_rms <= 20. and max_p99 > 0 and 0 < max_clip <= 1
                and 0 < backoff < 1 and max_retries >= 0 and bool(sediment.any())):
            raise ValueError("物理保护阈值或沉积层掩码无效")
        self.sediment, self.regions, self.bounds = sediment, regions, bounds
        self.max_rms, self.max_p99, self.max_clip = max_rms, max_p99, max_clip
        self.backoff, self.max_retries = backoff, max_retries

    @torch.no_grad()
    def inspect(self, previous, candidate):
        """检查限界后真实更新，非有限原始速度必须由调用方保留。"""
        if not bool(torch.isfinite(candidate).all()):
            return {"reasons": ["nonfinite_velocity"]}
        delta = (candidate - previous).double()
        magnitude = delta[self.sediment].abs()
        low, high = self.bounds
        sediment_vp = candidate[self.sediment]
        clipped = (sediment_vp <= low) | (sediment_vp >= high)
        previous_vp = previous[self.sediment]
        previously_clipped = (previous_vp <= low) | (previous_vp >= high)
        rows = dict(rms_m_s=float(magnitude.square().mean().sqrt()),
                    p99_m_s=float(torch.quantile(magnitude, .99)),
                    max_m_s=float(magnitude.max()),
                    clip_ratio=float(clipped.double().mean()),
                    newly_clipped_ratio=float((clipped & ~previously_clipped).double().mean()),
                    regional_rms_m_s={name: float(delta[mask].square().mean().sqrt())
                                      for name, mask in self.regions.items()})
        checks = dict(rms=rows["rms_m_s"] <= self.max_rms, p99=rows["p99_m_s"] <= self.max_p99,
                      clip_ratio=rows["clip_ratio"] < self.max_clip,
                      bounds=bool(((candidate >= low) & (candidate <= high)).all()),
                      frozen_water=torch.equal(candidate[~self.sediment], previous[~self.sediment]))
        rows["reasons"] = [name for name, passed in checks.items() if not passed]
        return rows

    @torch.no_grad()
    def step(self, network, optimizer, scheduler, previous, velocity, *, evaluate=None, current_loss=None):
        """从同一组梯度试探参数，并只对接受的试探推进调度器一次。"""
        parameters = list(network.parameters())
        if any(param.grad is None or not bool(torch.isfinite(param.grad).all()) for param in parameters):
            raise ValueError("参数梯度缺失或非有限，停止该步")
        if evaluate is not None and (current_loss is None or not isfinite(current_loss) or current_loss <= 0):
            raise ValueError("损失保护需要正且有限的当前目标")
        weights = deepcopy(network.state_dict())
        adam = deepcopy(optimizer.state_dict())
        schedule = deepcopy(scheduler.state_dict())
        gradients = [param.grad.detach().clone() for param in parameters]
        previous = previous.detach().clone()

        def restore():
            network.load_state_dict(weights)
            # Adam 可能复用传入张量。每次加载独立副本保留原快照以供下一次重试。
            optimizer.load_state_dict(deepcopy(adam))
            scheduler.load_state_dict(deepcopy(schedule))
            for parameter, gradient in zip(parameters, gradients):
                parameter.grad = gradient.clone()

        attempts = []
        try:
            for retry in range(self.max_retries + 1):
                factor = self.backoff ** retry
                if retry:
                    restore()
                    for group, saved in zip(optimizer.param_groups, adam["param_groups"]):
                        group["lr"] = saved["lr"] * factor
                    scheduler.base_lrs = [lr * factor for lr in schedule["base_lrs"]]
                    scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
                rates = [group["lr"] for group in optimizer.param_groups]
                optimizer.step()
                candidate = velocity()
                row = self.inspect(previous, candidate)
                row.update(retry=retry, lr=rates)
                if not row["reasons"] and evaluate is not None:
                    loss = float(evaluate())
                    row["objective_candidate"] = loss if isfinite(loss) else None
                    if not isfinite(loss) or loss >= 1.25 * current_loss:
                        row["reasons"].append("objective")
                attempts.append(row)
                if not row["reasons"]:
                    scheduler.step()
                    return candidate.detach().clone(), attempts
        except Exception:
            restore()
            raise
        restore()
        raise StepRejected(attempts)
