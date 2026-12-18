"""判定 16 段是否因保留显存硬门禁退出，并查找最后一个已落盘的 checkpoint。"""

import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
status = json.loads((root / "status.json").read_text())
with (root / "memory.jsonl").open() as handle:
    for line in handle:
        last = json.loads(line)
if (status["state"] != "failed" or last["checkpoint_segments"] != 16
        or last["peak_memory_fraction"] < .75 or "峰值保留显存" not in status.get("error", "")):
    raise SystemExit(1)
print(status.get("checkpoint") or "")
