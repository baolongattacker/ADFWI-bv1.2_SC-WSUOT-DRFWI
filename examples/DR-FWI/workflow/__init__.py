"""配置驱动的 DR-FWI 训练与评测。"""

from pathlib import Path
import sys

_REPO = str(Path(__file__).resolve().parents[3])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
