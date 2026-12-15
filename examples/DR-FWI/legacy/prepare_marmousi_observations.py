"""用冻结 12.5 m Marmousi-2 真值生成 85 炮观测及 25 m 重采样副本。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import resample_poly
import torch

from marmousi_working_window_common import rms_fp64
from run_sc_wsuot_small import save_json, save_npz
from verify_marmousi_cpml import positions, predict
from verify_marmousi_working_window import DT_FINE, HOLDOUT, REFERENCE, REPO, coarsen, filter_band, spectrum


FROZEN = REFERENCE.parent.parent / "marmousi_working_window_qc/steps12-20261208-202326"
BANDS = (3, 5, 8, 11)


def sha256(path):
    """分块读取并返回文件的 SHA256，适用于 GiB 级炮集。"""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def provenance(paths):
    """记录绝对源路径、代码和当前软件版本，供复现实验。"""
    return dict(files={str(path.resolve()): sha256(path) for path in paths},
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__)


def load_frozen(reference, frozen):
    """读取冻结全宽 SI 材料、12 s 子波与 85 炮物理坐标，并核对冻结指纹。"""
    config = read_json(frozen / "frozen_config.json")
    accepted = read_json(reference / "reference_qc.json")["truth"]
    if not accepted["passed"] or accepted["cells"] != config["thick_fine_truth_cells"]:
        raise ValueError("真值厚参考与冻结记录不一致")
    for path in (reference / "inputs.npz", reference / "reference_truth.npz"):
        if sha256(path) != config["files"][str(path.resolve())]:
            raise ValueError(f"冻结文件指纹不符：{path}")
    with np.load(reference / "inputs.npz") as archive:
        data = dict(archive)
    shots = np.asarray(config["full_shots_m"])
    np.testing.assert_array_equal(shots, np.arange(100, 17000, 200))
    np.testing.assert_array_equal(data["receiver_m"], np.arange(0, 17001, 50))
    np.testing.assert_array_equal(config["holdout_shot_indices"], HOLDOUT)
    np.testing.assert_array_equal(data["t"], np.arange(12801) * DT_FINE)
    return data, shots, accepted["cells"]


def grid_arrays(data, shots, coarse):
    """返回一个网格的材料 [z,x]、物理坐标 m、时间 s 和滤波子波。"""
    stride = 2 if coarse else 1
    dx, dt = 12.5 * stride, DT_FINE * stride
    x, z, t = (data[key][::stride] for key in ("x", "z", "t"))
    vp, rho = coarsen(data["vp"], data["rho"]) if coarse else (data["vp"], data["rho"])
    start = coarsen(data["start"], data["rho"])[0] if coarse else data["start"]
    source_x = np.rint(shots / dx).astype(int)
    receiver_x = np.rint(data["receiver_m"] / dx).astype(int)
    np.testing.assert_array_equal(x[source_x], shots)
    np.testing.assert_array_equal(x[receiver_x], data["receiver_m"])
    np.testing.assert_equal(z[round(75 / dx)], 575.)
    arrays = dict(vp=vp, rho=rho, start=start, x=x, z=z, t=t, shot_m=shots, receiver_m=data["receiver_m"],
                  source_x=source_x, receiver_x=receiver_x, offset=abs(shots[:, None] - data["receiver_m"]))
    profiles = {}
    for high in (BANDS[:2] if coarse else BANDS):
        pulse = filter_band(data["pulse"], high, 0)
        if coarse:
            # 步长翻倍后保持冻结的二维物理震源尺度。压力记录仅重采样。
            pulse = resample_poly(pulse, 1, 2) / 4.
        peak, f99 = spectrum(pulse, dt)
        ppw = 1000. / (dx * f99)
        if ppw < 6. or pulse.shape != t.shape:
            raise ValueError(f"{dx} m、{high} Hz 子波长度或频散门槛不符")
        arrays[f"pulse_{high}"] = pulse
        profiles[str(high)] = dict(peak_hz=peak, f99_hz=f99, min_ppw=ppw)
    return arrays, dict(dx_m=dx, dt_s=dt, profiles=profiles)


def prepare(out, reference, frozen, device, batch):
    """在新目录分批正演并发布 [炮,时间,道] 压力，单次正演派生所有频段。"""
    data, shots, cells = load_frozen(reference, frozen)
    arrays, profiles = {}, {}
    for label in ("fine", "coarse"):
        arrays[label], profiles[label] = grid_arrays(data, shots, label == "coarse")
    out.mkdir(parents=True)
    identity = dict(pid=os.getpid(), host=os.uname().nodename, device=device,
                    visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    save_json(out / "run_status.json", dict(identity, state="running", shots_written=0))
    try:
        reference_threshold = read_json(reference / "config.json")["reference_threshold"]
        paths = [reference / "inputs.npz", reference / "config.json", reference / "reference_qc.json", reference / "reference_truth.npz",
                 frozen / "frozen_config.json", Path(__file__), Path(__file__).with_name("verify_marmousi_cpml.py"),
                 Path(__file__).with_name("verify_marmousi_working_window.py"),
                 REPO / "ADFWI/propagator/acoustic_propagator.py", REPO / "ADFWI/propagator/acoustic_split_pml.py"]
        sources = provenance(paths)
        records = {}
        for label, grid in arrays.items():
            save_npz(out / f"{label}.npz", **grid)
            for high in profiles[label]["profiles"]:
                name = f"{label}_{high}hz.npy"
                records[label, int(high)] = np.lib.format.open_memmap(
                    out / name, mode="w+", dtype=np.float32,
                    shape=(len(shots), len(grid["t"]), len(grid["receiver_m"])))
        with np.load(reference / "reference_truth.npz") as archive:
            pilot = archive["pressure"]
        pilot_index = {int(shot): i for i, shot in enumerate(data["shot_m"])}
        pilot_qc = {}
        nt10 = np.searchsorted(data["t"], 10., side="right")
        source_pos, receiver_pos = positions(shots), positions(data["receiver_m"])
        for begin in range(0, len(shots), batch):
            stop = min(begin + batch, len(shots))
            p = predict(data["vp"], data["rho"], data["pulse"], source_pos[begin:stop], receiver_pos,
                        "split_pml", cells, device)
            for i, shot in enumerate(shots[begin:stop]):
                if shot in pilot_index:
                    ref = pilot[pilot_index[shot], :nt10]
                    relative = rms_fp64(p[i, :nt10] - ref) / rms_fp64(ref)
                    pilot_qc[str(shot)] = relative
                    if relative >= reference_threshold:
                        raise ValueError(f"冻结厚参考复现失败：炮点 {shot} m，压力相对 RMS {relative}")
            for high in BANDS:
                band = filter_band(p, high, 1)
                records["fine", high][begin:stop] = band
                if high in BANDS[:2]:
                    records["coarse", high][begin:stop] = resample_poly(band, 1, 2, axis=1)
            save_json(out / "run_status.json", dict(identity, state="running", shots_written=stop))
            print(f"观测炮集 {stop}/{len(shots)}", flush=True)
        for record in records.values():
            record.flush()
        files = {path.name: sha256(path) for path in sorted(out.glob("*.np[yz]"))}
        train = np.setdiff1d(np.arange(len(shots)), HOLDOUT).tolist()
        save_json(out / "manifest.json", dict(profiles=profiles, files=files, sources=sources,
                  train_shot_indices=train, holdout_shot_indices=list(HOLDOUT), shots_m=shots.tolist(),
                  truth_split_pml_cells=cells, pilot_pressure_relative_rms_0_10s=pilot_qc,
                  record_s=12., batch_size=batch, pressure_axes=["shot", "time", "receiver"],
                  pressure_units="ADFWI source normalization"))
        save_json(out / "run_status.json", dict(identity, state="completed", shots_written=len(shots)))
    except Exception as exc:
        save_json(out / "run_status.json", dict(identity, state="failed", error=repr(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须大于零")
    torch.set_num_threads(2)
    prepare(args.out.resolve(), args.reference.resolve(), args.frozen.resolve(), args.device, args.batch_size)


if __name__ == "__main__":
    main()
