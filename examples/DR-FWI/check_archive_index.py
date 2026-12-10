"""检查 Git 暂存对象的归档准入、字节数及 Notebook 执行输出。"""

import json
from pathlib import Path
import subprocess
import sys

from filter_research_metadata import sanitize_metadata


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path("examples/DR-FWI/data")
METADATA_SUFFIXES = {".json", ".yaml", ".yml", ".toml", ".md", ".csv", ".tsv"}
SOURCE_SUFFIXES = METADATA_SUFFIXES | {".py", ".sh", ".ipynb", ".txt"}
FIGURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".pdf", ".svg", ".webp"}


def check_staged(filename):
    """检查单个已暂存路径，返回违规原因或 None；大小以字节计。"""
    path = Path(filename)
    in_archive = ARCHIVE in path.parents
    suffix = path.suffix.lower()
    object_name = f":{filename}"
    size = int(subprocess.check_output(["git", "cat-file", "-s", object_name], cwd=ROOT))
    if suffix in SOURCE_SUFFIXES:
        limit = 1_000_000
    elif suffix in FIGURE_SUFFIXES or (in_archive and "report" in path.parts):
        limit = 2_000_000
    else:
        limit = 2048 * 1024 + 1
    if size >= limit:
        return f"暂存对象为 {size} 字节，要求小于 {limit} 字节"
    if suffix == ".ipynb" or (in_archive and suffix in METADATA_SUFFIXES):
        content = subprocess.check_output(["git", "cat-file", "blob", object_name], cwd=ROOT).decode("utf-8")
        if suffix == ".ipynb":
            notebook = json.loads(content)
            if notebook.get("nbformat") != 4:
                return "归档前请将 Notebook 转换为 nbformat 4"
            if any(cell.get("outputs") or cell.get("execution_count") is not None
                   for cell in notebook["cells"]) or notebook.get("metadata", {}).get("widgets"):
                return "暂存 Notebook 含执行输出，请启用 nbstripout 过滤器并重新暂存"
        elif content != sanitize_metadata(content, ROOT):
            return "暂存元数据含本机路径，请启用科研元数据过滤器并重新暂存"
    return None


def main(filenames):
    """检查 pre-commit 传入的新增或变更路径；违规时返回非零退出码。"""
    if not filenames:
        return 0
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        input=b"".join(filename.encode("utf-8") + b"\0" for filename in filenames),
        stdout=subprocess.PIPE,
        cwd=ROOT,
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    ignored = set(result.stdout.decode("utf-8").split("\0"))
    failed = False
    for filename in filenames:
        try:
            problem = "命中归档排除规则" if filename in ignored else check_staged(filename)
        except (KeyError, TypeError, ValueError) as error:
            problem = f"无法校验：{error}"
        if problem:
            print(f"{filename}：{problem}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
