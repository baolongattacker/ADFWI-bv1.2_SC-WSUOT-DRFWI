"""仅在续跑进程修补已定位的 Deepwave 0.1.0 CPML 元数据引用。"""

from hashlib import sha256
from importlib.metadata import version
import inspect
from pathlib import Path


CHECKPOINT_SOURCE_SHA256 = "85abf1b3781ec752f4e1ff739927f234d73c90b789165f25d6b7f3f5238f175e"


def install():
    """保留分段指纹的配置，去掉其冗余波场引用。实际分段状态仍原样传递。"""
    from deepwave import checkpointing

    source_path = Path(inspect.getsourcefile(checkpointing.run_segments))
    if version("deepwave") != "0.1.0" or sha256(source_path.read_bytes()).hexdigest() != CHECKPOINT_SOURCE_SHA256:
        raise RuntimeError("Deepwave checkpointing 源码已变化，需要重新核验显存补丁")
    source = inspect.getsource(checkpointing.run_segments)
    old = "seg_fingerprint[0] = out.auxiliary_state"
    new = "seg_fingerprint[0] = dataclasses.replace(out.auxiliary_state, _tensors={})"
    if source.count(old) != 1:
        raise RuntimeError("Deepwave 分段状态的修补位置不唯一")
    namespace = dict(vars(checkpointing))
    code = "from __future__ import annotations\n" + source.replace(old, new)
    exec(compile(code, str(source_path), "exec"), namespace)
    checkpointing.run_segments = namespace["run_segments"]
