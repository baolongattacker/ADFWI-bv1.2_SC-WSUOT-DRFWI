"""Git 暂存科研元数据时脱敏路径；本地运行文件及其 SHA256 保持原样。"""

import argparse
from pathlib import Path
import re
import shlex
import subprocess
import sys


def sanitize_metadata(text, project_root):
    """输入 UTF-8 元数据文本和项目根目录，输出用于 Git 的脱敏文本。

    不变换物理量、单位、数值或历史 SHA256。仅替换服务器路径，
    检测到凭据或无法识别的服务器路径时终止暂存。
    """
    # 运行配置仍使用磁盘上的原文，Git 对象使用项目相对路径。
    portable = text.replace(str(project_root) + "/", "")
    portable = portable.replace(str(project_root), ".")
    # 解释器位置属于本机环境信息，环境依赖另由版本文件记录。
    portable = re.sub(
        r"/(?:home1|home|polaris/home)/[^/\s\"']+/\.conda/envs/[^/\s\"']+/bin/python(?:3(?:\.\d+)?)?",
        "python",
        portable,
    )
    secret_pattern = (
        r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|"
        r"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|"
        r"AKIA[A-Z0-9]{16}|https?://[^\s/@:]+:[^\s/@]+@|"
        r"(?i:api_key|access_token|password|passwd|secret_key)[\"']?\s*[=:]\s*[\"'][^\"'\n]{6,}[\"']"
    )
    if re.search(secret_pattern, portable):
        raise ValueError("元数据含凭据特征，已拒绝暂存，请人工审查")
    if re.search(r"/(?:vega|polaris|home1|home)/", portable):
        raise ValueError("元数据含未识别的服务器路径，已拒绝暂存，请人工审查")
    return portable


def main():
    """无参数时过滤标准输入；--install 为当前仓库注册过滤器，无物理单位。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    if args.install:
        subprocess.run(
            [sys.executable, "-m", "nbstripout", "--version"], check=True,
        )
        python = shlex.quote(Path(sys.executable).as_posix())
        filters = {
            "research-metadata": f"{python} examples/DR-FWI/filter_research_metadata.py",
            "nbstripout": f"{python} -m nbstripout --keep-id --extra-keys metadata.widgets",
        }
        for name, command in filters.items():
            for option, value in (("clean", command), ("smudge", "cat"), ("required", "true")):
                subprocess.run(
                    ["git", "config", "--local", f"filter.{name}.{option}", value],
                    cwd=project_root,
                    check=True,
                )
        print("当前仓库已启用科研元数据脱敏和 Notebook 暂存清理")
        return
    try:
        portable = sanitize_metadata(sys.stdin.buffer.read().decode("utf-8"), project_root)
    except (UnicodeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
    sys.stdout.buffer.write(portable.encode("utf-8"))


if __name__ == "__main__":
    main()
