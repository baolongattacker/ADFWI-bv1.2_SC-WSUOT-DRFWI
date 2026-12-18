"""生成 Deepwave 母观测、三频带数据和全 28 炮回放门禁。"""

from datetime import datetime
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

import common as c


def verified_v4():
    """验证遗留输入实物字节、DW-S2 至 DW-S6 报告与当前后端 SHA256。"""
    original = c.V4 / "frozen"
    manifest = c.read_json(original / "manifest.json")
    report_dir = c.BACKEND / "reports"
    audit_path = report_dir / "physics_audit.json"
    report_path = report_dir / "eval_report.json"
    audit, report = c.read_json(audit_path), c.read_json(report_path)
    if (report["status"] != "passed" or report["physics_audit_sha256"] != c.sha(audit_path)
            or audit["frozen_sha256"]["manifest.json"] != c.sha(original / "manifest.json")):
        raise ValueError("上一轮 Deepwave 验证与当前 V4 清单不一致")
    for path in (c.BACKEND / "backend.py", c.V4 / "config.json"):
        if audit["source_sha256"][str(path.relative_to(c.REPO))] != c.sha(path):
            raise ValueError(f"上轮验证后文件已变化：{path}")
    names = ["models_and_geometry.npz", "master_wavelet.npz"]
    names.extend(f"bands/{stage['file']}.npz" for stage in c.STAGES)
    for name in names:
        if manifest["artifacts"][name] != c.sha(original / name):
            raise ValueError(f"源冻结文件 SHA256 不一致：{name}")
    return manifest, original, names, c.file_hashes([audit_path, report_path, original / "manifest.json"])


def prepare():
    manifest, original, names, sources = verified_v4()
    device, runtime = c.init_dw_device()
    c.FROZEN.mkdir(exist_ok=False)
    qc_path = c.FROZEN / "qc_report.json"
    qc = dict(status="running", passed=False, runtime=runtime, pid=os.getpid())
    c.save_json(qc_path, qc)
    try:
        # 模型、密度、掩码、起点、几何和母子波逐字节沿用 V4。
        for name in names[:2]:
            shutil.copyfile(original / name, c.FROZEN / name)
            if c.sha(c.FROZEN / name) != manifest["artifacts"][name]:
                raise ValueError(f"复制后冻结输入字节不一致：{name}")
        models = c.read_npz(c.FROZEN / names[0])
        water = models["water"]
        ids = np.arange(len(models["source_x"]))
        ntrain = len(models["source_x_train"])
        if (models["vp_true"].shape != (221, 601) or not np.all(water.sum(axis=0) == 37)
                or (ntrain, len(ids), len(models["receiver_x"])) != (24, 28, 151)
                or not np.array_equal(models["source_x"], np.r_[models["source_x_train"],
                                                               models["source_x_holdout"]])):
            raise ValueError("V4 网格、水层或固定训练与留出炮几何不匹配")
        vp = models["vp_true"]
        uniform = np.full_like(vp, vp[0, 0])
        water_models = dict(models, rho=np.full_like(models["rho"], models["rho"][0, 0]))
        master = c.read_npz(c.FROZEN / names[1])["wavelet"]

        def propagate(model, velocity, wavelet, cells):
            operator = c.make_operator(model, velocity, wavelet, cells, device)
            return c.pressure(operator, ids, batch_size=4)

        def scatter(wavelet, cells):
            direct = propagate(water_models, uniform, wavelet, cells)
            return propagate(models, vp, wavelet, cells) - direct, direct

        ref, inv = c.PML["reference_cells"], c.PML["inversion_cells"]
        with TemporaryDirectory(prefix="band_work.", dir=c.ROOT) as work:
            work = Path(work)
            print(f"prepare 28 炮母源 {ref} / {inv} 格 CPML", flush=True)
            reference, _ = scatter(master, ref)
            c.save_npz(c.FROZEN / "observed_master.npz", scattered=reference)
            del reference, _
            candidate, _ = scatter(master, inv)
            c.save_npz(work / "candidate_master.npz", scattered=candidate)
            del candidate, _
            for stage, name in zip(c.STAGES, names[2:]):
                print("prepare", stage["name"], "28 炮真模与均匀水回放", flush=True)
                with np.load(original / name, allow_pickle=False) as inherited:
                    wave = inherited["wavelet"]
                replay, direct = scatter(wave, inv)
                c.save_npz(work / f"{stage['file']}.npz", wavelet=wave, replay=replay, direct=direct)
            c.aux_run("freeze-bands", work)
            errors = c.read_json(work / "band_qc.json")
        artifacts = {str(p.relative_to(c.FROZEN)): c.sha(p) for p in
                     sorted(c.FROZEN.rglob("*.npz"))}
        frozen = dict(
            config=c.CONFIG, runtime=runtime, source_v4=manifest["artifacts"], source_reports=sources,
            execution=c.file_hashes(c.execution_files()), artifacts=artifacts, wavelets=manifest["wavelets"],
            model=manifest["model"], geometry=manifest["geometry"],
            repo_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=c.REPO, text=True).strip(),
            model_units=dict(vp="m/s", density="kg/m3", geometry="integer z/x grid indices"),
            auxiliary=errors["auxiliary"],
        )
        fingerprint = c.write_manifest(c.FROZEN / "manifest.json", frozen)
        ok = all(band["passed"] for band in errors["bands"].values())
        qc.update(status="passed" if ok else "stopped_by_gate", passed=ok,
                  manifest_sha256=fingerprint, **errors, updated_at=datetime.now().astimezone().isoformat())
        c.save_json(qc_path, qc)
        for band, row in errors["bands"].items():
            print(band, "CPML", row["pml_max_relative_l2"], "replay", row["replay_global_relative_l2"], flush=True)
        return 0 if ok else 2
    except Exception as error:
        qc.update(status="error", passed=False, error=str(error))
        c.save_json(qc_path, qc)
        raise


if __name__ == "__main__":
    raise SystemExit(prepare())
