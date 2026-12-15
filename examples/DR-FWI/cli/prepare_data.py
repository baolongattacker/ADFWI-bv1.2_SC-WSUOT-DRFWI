"""由配置生成新的双后端合成数据归档，不启动反演。"""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workflow.config import read_yaml
from workflow.data_prepare import prepare


def main():
    """读取 JSON 子集 YAML，以米制网格生成新目录，默认使用 CPU。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    args = parser.parse_args()
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("请显式绑定一张 GPU")
    manifest = prepare(read_yaml(args.config), args.out, args.device)
    print(args.out, manifest["shape_zx"], list(manifest["bands"]))


if __name__ == "__main__":
    main()
