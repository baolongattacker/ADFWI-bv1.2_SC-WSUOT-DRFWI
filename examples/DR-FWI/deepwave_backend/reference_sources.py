"""在只依赖 PyTorch 的验证环境中载入冻结源码，避开包入口的绘图依赖。"""

from importlib import import_module
from types import ModuleType
import sys

from backend import REPO


def source_module(namespace, directory, name):
    """私有命名空间保留相对导入语义，不改写 ADFWI 模块及 sys.path。"""
    if namespace not in sys.modules:
        package = ModuleType(namespace)
        package.__path__ = [str(REPO / "ADFWI" / directory)]
        sys.modules[namespace] = package
    return import_module(f"{namespace}.{name}")


split_pml = source_module("_dw_reference_prop", "propagator", "acoustic_split_pml")


def misfit_type():
    """返回现有 WS-dUOT 类，其 .base 在同一源码目录中解析。"""
    return source_module("_dw_reference_misfit", "fwi/misfit", "ws_duot").Misfit_WS_dUOT


def cnn_type():
    """返回 DR-FWI 使用的现有 CNN 类。"""
    return source_module("_dw_reference_cnn", "dip/model", "CNN").CNN
