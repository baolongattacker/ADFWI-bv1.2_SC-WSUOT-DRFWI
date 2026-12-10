"""由 launch_experiment.py 启动一个冻结配置的反演阶段。"""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow.config import launch_context, load_config
from workflow.data_io import save_json
from workflow.engine import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path, help="同频同目标完整检查点，保留 Adam 和已执行步数")
    group.add_argument("--relay-from", type=Path, help="切频或切目标，只沿用物理 Vp，重新标定首步")
    args = parser.parse_args()
    path, out, seed = launch_context()
    try:
        cfg = load_config(path, training=True)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("通过 CUDA_VISIBLE_DEVICES 显式绑定一张 GPU")
        run(cfg, seed, out, resume=args.resume, relay=args.relay_from)
    except Exception as error:
        save_json(out / "report/run_status.json", {"state": "failed", "error": str(error)})
        raise
    save_json(out / "report/run_status.json", {"state": "completed", "updates": cfg["training"]["updates"]})


if __name__ == "__main__":
    main()
