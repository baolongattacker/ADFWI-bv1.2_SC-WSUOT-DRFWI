"""S2.3b CPU 速度域预训练。只读取 v0、水层掩码及冻结边界，不读取真值数组。"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import runpy
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
DR = OUT.parents[1]
ROOT = DR.parents[1]
OLD = DR/"a100_multiscale_v4_dw/frozen"
FROZEN = OUT.parent/"a100_multiscale_v4_dw/frozen"
if not FROZEN.exists():
    FROZEN = OLD
CNN_FILE = ROOT/"ADFWI/dip/model/CNN.py"
REF = json.loads((OUT/"mapping_step1.json").read_text())
STEPS = 400
SEED = 1234


def digest(path):
    """返回输入路径文件的 SHA256，用于核对归档内容。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    """核验 S2.2 记录的每份输入，返回实际路径到哈希的映射，允许冻结目录迁移。"""
    hashes = {}
    for key, expected in REF["input_sha256"].items():
        path = ROOT/key
        if path.parent == OLD:
            path = FROZEN/path.name
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"与 S2.2 不一致 {path}")
        hashes[str(path.relative_to(ROOT))] = actual
    return hashes


def fit(name, v0, mask, bounds, folder):
    """以 [z,x] 沉积层 MSE 拟合初模(m/s)，定步输出末态权重及诊断，禁止按真值选步。"""
    cnn = runpy.run_path(str(CNN_FILE))["CNN"]
    torch.manual_seed(SEED)
    low, high = (b/1000 for b in bounds) if name == "E2" else (None, None)
    net = cnn(tuple(v0.shape), in_channels=[64,64,48,32,16], unit=1000.,
              vmin=low, vmax=high, random_state_num=100, dropout_prob=0., device="cpu")
    initial = {k:p.detach().clone() for k,p in net.named_parameters()}
    conv = b"".join(p.numpy().tobytes() for k,p in initial.items() if "CNN_" in k)
    info = REF["mappings"]["CNN"]["info"]
    assert hashlib.sha256(conv).hexdigest() == info["conv_sha256"]
    assert hashlib.sha256(net.random_latent_vector.numpy().tobytes()).hexdigest() == info["input_sha256"]
    start = perf_counter()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, betas=(.9,.999), eps=1e-8)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-5)
    history = []
    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = (net()[mask]-v0[mask]).square().mean()
        if not torch.isfinite(loss):
            raise ArithmeticError(f"{name} step {step}")
        history.append([step, optimizer.param_groups[0]["lr"], loss.item()**.5])
        if step in (0,10,100,200,300):
            print(name, step, history[-1], perf_counter()-start, flush=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        velocity = net()
        residual = (velocity-v0).double()
        rmse = residual[mask].square().mean().sqrt().item()
        assert torch.isfinite(velocity).all()
        if name == "E2":
            assert velocity.min() >= bounds[0] and velocity.max() <= bounds[1]
        norms = {}
        for k,p in net.named_parameters():
            before, after = initial[k].double().norm().item(), p.double().norm().item()
            norms[k] = dict(before=before, after=after, change=after-before,
                            delta_L2=(p.double()-initial[k]).norm().item())
    elapsed = perf_counter()-start
    path = folder/f"s23_{name}.pt"
    with path.open("xb") as f:
        torch.save(net.state_dict(), f)
    result = dict(vmin=low, vmax=high, elapsed_s=elapsed, rmse_m_s=rmse, weights=norms,
                  init_weights_sha256={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in initial.items()},
                  checkpoint_sha256=digest(path), history_pre_step_lr_rmse_m_s=history,
                  bias_m_s=residual[mask].mean().item(), max_abs_m_s=residual[mask].abs().max().item(),
                  raw_water_rmse_m_s=residual[~mask].square().mean().sqrt().item(),
                  direct_sediment_range_m_s=[velocity[mask].min().item(),velocity[mask].max().item()])
    print(name, "final", rmse, elapsed, flush=True)
    return result


def main(folder):
    """固定两臂 CPU 预算，保存预训练记录与权重至本诊断目录或其新子目录。"""
    torch.set_num_threads(4)
    hashes = verify()
    with np.load(FROZEN/"models_and_geometry.npz") as data:
        v0 = torch.from_numpy(data["init_linear_fine"]).float()
        mask = torch.from_numpy(~data["water"])
    bounds = json.loads((FROZEN/"manifest.json").read_text())["config"]["vp_bounds_m_s"]
    assert bounds == [1400,4800] and mask[37:].all() and not mask[:37].any()
    result = dict(seed=SEED, device="cpu", threads=torch.get_num_threads(), torch=torch.__version__,
                  steps=STEPS, objective="sediment MSE (m/s)^2", optimizer="Adam",
                  lr=1e-3, betas=[.9,.999], eps=1e-8, scheduler="CosineAnnealingLR", eta_min=1e-5,
                  bounds_m_s=bounds, unit=1000., channels=[64,64,48,32,16], dropout=0, latent_dim=100,
                  source_sha256=digest(Path(__file__)), inputs=hashes)
    for name in ("E1","E2"):
        result[name] = fit(name,v0,mask,bounds,folder)
    assert result["E1"]["init_weights_sha256"] == result["E2"]["init_weights_sha256"]
    with (folder/"s23_fit.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


def dest():
    """可选参数指定本目录内的复现子目录，防止覆盖历史结果。"""
    folder = (OUT/(sys.argv[1] if len(sys.argv)>1 else ".")).resolve()
    if not folder.is_relative_to(OUT):
        raise ValueError(folder)
    folder.mkdir(exist_ok=True)
    return folder


if __name__ == "__main__":
    main(dest())
