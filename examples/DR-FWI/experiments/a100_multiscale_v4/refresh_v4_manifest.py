"""按固定梯度实测值更新首步配置，并复用已验证的冻结数据和性能测量。"""

from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import argparse
import xml.etree.ElementTree as ET

import common as c
from diagnose_step1 import CASES, OUTPUT, TARGETS

ARCHIVE = c.ROOT / "logs/step1_archive"
SELECTION = c.ROOT / "logs/step1_selection.json"
GATE_FILES = ("manifest.json", "qc_report.json", "benchmark_probe.json")


def choose_targets(line_search):
    """在各曲线初始严格下降段内，取不超过离散谷底和 2 m/s 的最大实测值。"""
    if not line_search["passed"] or line_search["target_rms_m_s"] != list(TARGETS):
        raise ValueError("线搜索未走完或使用了不同的目标 RMS")
    measured = {(row["arm"], row["stage"]): row for row in line_search["cases"]}
    if set(measured) != set(CASES) or len(measured) != len(line_search["cases"]):
        raise ValueError("线搜索缺少必要的臂或频带")
    stages = {}
    for stage in c.STAGES:
        name = stage["name"]
        cases = [case for (_, label), case in measured.items() if label == name]
        common_descent = list(TARGETS)
        minima = {}
        for case in cases:
            rows = case["rows"]
            if (case["state"] != "completed" or [row["target_rms_m_s"] for row in rows] != list(TARGETS)
                    or any(row["water_update_max_m_s"] != 0 for row in rows)):
                raise ValueError(f"{case['arm']} {name} 的试探未完整通过速度与水层检查")
            descent_prefix = []
            for row in rows:
                if not row["objective_candidate"] < case["objective_before"] or row["physical_guard_reasons"]:
                    break
                descent_prefix.append(row["target_rms_m_s"])
            if not descent_prefix:
                raise ValueError(f"{case['arm']} {name} 的最小试探未严格下降")
            common_descent = [target for target in common_descent if target in descent_prefix]
            minima[case["arm"]] = min(rows, key=lambda row: row["objective_candidate"])["target_rms_m_s"]
        limit = min(2., *minima.values())
        safe = [target for target in common_descent if target <= limit]
        if not safe:
            raise ValueError(f"{name} 找不到共同下降的实测首步")
        stages[name] = dict(target_rms_m_s=max(safe), common_descent_rms_m_s=common_descent,
                            sampled_minimum_rms_m_s=minima, measured_arm_count=len(cases))
    return stages


def archived_evidence():
    manifest = c.read_json(ARCHIVE / "manifest.json")
    raw = (ARCHIVE / "manifest.json").read_bytes()
    qc = c.read_json(ARCHIVE / "qc_report.json")
    probe = c.read_json(ARCHIVE / "benchmark_probe.json")
    fingerprint = qc["manifest_sha256"]
    historical_bytes = (raw, raw[:-1]) if raw.endswith(b"\n") else (raw,)
    if (not qc["passed"] or not probe["passed"] or probe["manifest_sha256"] != fingerprint
            or not any(sha256(data).hexdigest() == fingerprint for data in historical_bytes)):
        raise ValueError("历史清单和验收来源无法复核")
    for name, digest in manifest["artifacts"].items():
        if c.sha(c.FROZEN / name) != digest:
            raise ValueError(f"冻结 NPZ 发生变化: {name}")
    for name, digest in manifest["inputs"].items():
        if c.sha(c.REPO / name) != digest:
            raise ValueError(f"历史输入发生变化: {name}")
    return manifest, qc, probe, fingerprint


def configure():
    """只改经过线搜索标定的首步 RMS，保留其余配置。"""
    _, _, _, old_fingerprint = archived_evidence()
    if any(c.sha(ARCHIVE / name) != c.sha(c.FROZEN / name) for name in GATE_FILES):
        raise ValueError("工作清单或报告与修订前副本不一致")
    if (ARCHIVE / "config.json").read_bytes() != c.CONFIG_PATH.read_bytes():
        raise ValueError("诊断期间配置已被修改")
    report = c.read_json(OUTPUT)
    selected = choose_targets(report)
    if any(case["original_manifest_sha256"] != old_fingerprint for case in report["cases"]):
        raise ValueError("线搜索来源与此前验收不一致")
    new_config = deepcopy(c.CONFIG)
    for stage in new_config["stages"]:
        stage["first_rms_m_s"] = selected[stage["name"]]["target_rms_m_s"]
    c.save_json(SELECTION, dict(stages=selected, line_search_sha256=c.sha(OUTPUT),
                                original_manifest_sha256=old_fingerprint))
    c.save_json(c.CONFIG_PATH, new_config)


def refresh(unit_xml):
    """在所有源码和配置就位后，原子刷新 JSON 及其落盘指纹。"""
    archived, qc, probe, old_fingerprint = archived_evidence()
    if any(c.sha(ARCHIVE / name) != c.sha(c.FROZEN / name) for name in GATE_FILES):
        raise ValueError("工作清单或报告与修订前副本不一致")
    selection = c.read_json(SELECTION)
    if (selection["line_search_sha256"] != c.sha(OUTPUT)
            or selection["original_manifest_sha256"] != old_fingerprint):
        raise ValueError("线搜索和首步配置来源不一致")
    old_cfg = c.read_json(ARCHIVE / "config.json")
    selection_check = choose_targets(c.read_json(OUTPUT))
    if selection_check != selection["stages"]:
        raise ValueError("首步选择无法从原始线搜索复现")
    for stage in old_cfg["stages"]:
        stage["first_rms_m_s"] = selection_check[stage["name"]]["target_rms_m_s"]
    if c.CONFIG != old_cfg:
        raise ValueError("本次只允许改经实测选择的首步 RMS")
    suite = ET.parse(unit_xml).find("testsuite")
    counts = {key: int(suite.attrib[key]) for key in ("tests", "errors", "failures", "skipped")}
    if counts["tests"] <= 0 or any(counts[key] for key in ("errors", "failures", "skipped")):
        raise ValueError(f"修订后的单测没有全部通过: {counts}")

    ref = dict(original_manifest_sha256=old_fingerprint, archive=str(ARCHIVE.relative_to(c.ROOT)),
               original_qc_sha256=c.sha(ARCHIVE / "qc_report.json"),
               original_benchmark_sha256=c.sha(ARCHIVE / "benchmark_probe.json"),
               line_search_sha256=c.sha(OUTPUT), selection=selection_check,
               updated_at=datetime.now().astimezone().isoformat())
    manifest = dict(archived, **c.provenance(c.source_paths()), step1_revision=ref)
    new_fingerprint = c.write_manifest(c.FROZEN / "manifest.json", manifest)
    qc.update(manifest_sha256=new_fingerprint, step1_revision=ref, updated_at=ref["updated_at"])
    qc["gates"]["unit_tests"] = dict(status="passed", counts=counts, sha256=c.sha(unit_xml),
                                     file=str(unit_xml.relative_to(c.ROOT)))
    probe.update(manifest_sha256=new_fingerprint, step1_revision=ref,
                 measurement_reused=True,
                 reuse_scope="Same frozen FP32 operators and GPU workload. Timings were measured before step-1 retuning.")
    c.save_json(c.FROZEN / "qc_report.json", qc)
    c.save_json(c.FROZEN / "benchmark_probe.json", probe)
    c.validated_manifest()
    print(f"Refreshed manifest: {new_fingerprint}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configure", action="store_true")
    parser.add_argument("--unit-xml", type=c.checked_path)
    args = parser.parse_args()
    if args.configure and args.unit_xml is None:
        configure()
    elif args.unit_xml is not None and not args.configure:
        refresh(args.unit_xml)
    else:
        parser.error("specify --configure or --unit-xml FILE")


if __name__ == "__main__":
    main()
