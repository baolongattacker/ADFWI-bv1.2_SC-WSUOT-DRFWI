"""为新实验生成启动清单和冻结配置，再执行同一 Python 环境中的入口。"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def startup_manifest(command, seed, config, script):
    """在子进程启动前记录实际 Git 工作区、命令、种子及依赖版本，无物理单位。"""
    git = ["git", "--no-optional-locks"]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    status = subprocess.check_output(
        [*git, "status", "--porcelain=v1", "--untracked-files=all"], cwd=REPO, text=True
    )
    if head != subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=REPO, text=True).strip():
        raise RuntimeError("读取启动清单期间 HEAD 发生变化")
    packages = {}
    for name in ("torch", "numpy", "scipy", "geomloss", "obspy", "deepwave"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": head,
        "git_dirty": bool(status),
        "git_status_porcelain": status,
        "command": command,
        "seed": seed,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "entrypoint_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": packages,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="本次运行的完整 YAML 参数")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("entrypoint", nargs=argparse.REMAINDER, help="-- script.py [script arguments]")
    args = parser.parse_args()
    out = args.out.absolute()
    entrypoint = args.entrypoint[1:] if args.entrypoint[:1] == ["--"] else args.entrypoint
    if not entrypoint:
        parser.error("请在 -- 后指定 Python 入口及参数")
    if not re.fullmatch(r"(?:[0-9]{8}_[0-9]{6}_)?[a-z0-9]+(?:_[a-z0-9]+)*", out.name):
        parser.error("实验目录名须使用小写 ASCII snake_case，可带 YYYYMMDD_HHMMSS_ 前缀")
    script = (REPO / entrypoint[0]).resolve()
    if REPO not in script.parents or script.suffix != ".py" or not script.is_file():
        parser.error("请指定仓库内现有的 Python 入口")
    if args.config.suffix.lower() not in {".yaml", ".yml"}:
        parser.error("启动配置须为 YAML 文件")
    config = args.config.read_bytes()
    command = [sys.executable, "-u", str(script), *entrypoint[1:]]
    manifest = startup_manifest(command, args.seed, config, script)
    patch = b""
    if manifest["git_dirty"]:
        # 已跟踪改动以启动时的提交为基准。
        patch = subprocess.check_output(
            ["git", "--no-optional-locks", "diff", "--binary", "--no-ext-diff",
             "--no-textconv", "--no-color", manifest["git_sha"], "--"],
            cwd=REPO,
        )
    if script == HERE / "cli/run_stage.py":
        # 新入口尚未提交时也归档其补丁，禁止通过复制 .py 保存实验源代码。
        sources = [Path(__file__).resolve(), script, *sorted((HERE / "workflow").glob("*.py"))]
        paths = [str(source.relative_to(REPO)) for source in sources]
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", *paths], cwd=REPO
        ).decode().split("\0")
        manifest["workflow_source_sha256"] = {path: hashlib.sha256((REPO / path).read_bytes()).hexdigest()
                                               for path in paths}
        tracked_python_patch = subprocess.check_output(
            ["git", "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
             manifest["git_sha"], "--", ":(glob)**/*.py"], cwd=REPO,
        )
        manifest["tracked_python_patch_sha256"] = hashlib.sha256(tracked_python_patch).hexdigest()
        for path in filter(None, untracked):
            delta = subprocess.run(
                ["git", "diff", "--no-index", "--binary", "--no-color", "--", "/dev/null", path],
                cwd=REPO, capture_output=True,
            )
            if delta.returncode != 1:
                raise RuntimeError(f"无法生成未跟踪源代码的补丁：{path}")
            patch += delta.stdout
    if patch:
        manifest["git_diff_patch_sha256"] = hashlib.sha256(patch).hexdigest()

    # mkdir 独占新目录，避免重复启动覆盖配置或旧结果。清单在启动前写入。
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        out.mkdir()
    except FileExistsError:
        parser.error(f"输出目录已存在：{out}")
    for name in ("report", "artifacts", "frames", "logs"):
        (out / name).mkdir()
    if patch:
        (out / "artifacts/git_diff.patch").write_bytes(patch)
    frozen_config = out / "config.yaml"
    frozen_config.write_bytes(config)
    frozen_config.chmod(0o444)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    env = dict(
        os.environ,
        ADFWI_EXPERIMENT_DIR=str(out),
        ADFWI_EXPERIMENT_CONFIG=str(frozen_config),
        ADFWI_EXPERIMENT_SEED=str(args.seed),
    )
    with (out / "logs/run.log").open("xb") as log:
        return subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
