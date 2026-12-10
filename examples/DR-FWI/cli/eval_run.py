"""按显式观测配置评测新旧检查点，输出到独立目录。"""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow.config import load_config
from workflow.data_io import checked_vp, load_data, read_checkpoint, save_json, sha256
from workflow.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--events-only", action="store_true", help="仅重放提供了参考事件的 10 Hz 诊断")
    args = parser.parse_args()
    cfg = load_config(args.config, training=False)
    if args.events_only and not cfg.get("event_reference"):
        parser.error("--events-only 需要显式 event_reference")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("通过 CUDA_VISIBLE_DEVICES 显式绑定一张 GPU")
    bundle = load_data(cfg)
    digest = sha256(args.ckpt)
    saved = read_checkpoint(args.ckpt)
    if sha256(args.ckpt) != digest:
        raise ValueError("检查点在读取过程中发生变化")
    if saved.get("format") == 1:
        recipe = saved["recipe"]
        if (recipe["dataset"] != cfg["dataset"] or
                recipe["fingerprints"]["manifest.json"] != bundle["fingerprints"]["manifest.json"]):
            raise ValueError("评测与检查点的观测来源不同")
    vp = checked_vp(saved, bundle)
    args.out.mkdir(parents=True)
    save_json(args.out / "evaluation_inputs.json", dict(checkpoint=str(args.ckpt.resolve()), sha256=digest,
                                                        config=cfg, config_sha256=sha256(args.config)))
    evaluate(cfg, bundle, args.out, vp, "cuda:0", events_only=args.events_only)


if __name__ == "__main__":
    main()
