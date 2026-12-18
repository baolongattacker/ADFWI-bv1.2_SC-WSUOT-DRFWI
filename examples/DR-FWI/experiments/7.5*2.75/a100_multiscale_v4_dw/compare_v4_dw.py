"""复用 V4 的十张图与统一色标，读取 Deepwave 专属冻结目录和结果。"""

import common as c


if __name__ == "__main__":
    c.validated_manifest()
    c.legacy_module("compare_v4").main()
