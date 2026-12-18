"""在一次性旧目录布局中执行未改动的非慢测套件，复用当前工作树及归档的原始字节。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys

out = Path(__file__).resolve().parent
dr = out.parents[1]
root = dr.parents[1]
with TemporaryDirectory(dir=out,prefix="pytest_layout_") as tmp:
    view = Path(tmp)
    work = view/"examples/DR-FWI"
    work.mkdir(parents=True)
    shutil.copytree(root/"tests",view/"tests",ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("ADFWI","fwi_eval","pytest.ini"):
        (view/name).symlink_to(root/name)
    # 启动器、比较器和测试以 __file__.resolve() 判断仓库层级，使用字节一致的临时副本。
    for name in ("cli","workflow"):
        shutil.copytree(dr/name,work/name,ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(dr/"launch_experiment.py",work/"launch_experiment.py")
    for name in ("configs","deepwave_backend","evaluation","validation_next","marmousi_working_window_common.py"):
        (work/name).symlink_to(dr/name)
    (work/"data").symlink_to(dr/"legacy/data")
    for name in ("a100_multiscale_v4","a100_multiscale_v4_dw"):
        (work/name).mkdir()
        for src in (dr/"experiments"/name).iterdir():
            # common.py 按自身真实路径确定冻结 SHA256 清单的仓库根目录。
            if src.name=="common.py":
                shutil.copyfile(src,work/name/src.name)
            else:
                (work/name/src.name).symlink_to(src)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES",""),PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(map(str,[view,work,root,dr,dr/"legacy",dr/"legacy/data/marmousi_221x601_validation"])))
    sys.exit(subprocess.call([sys.executable,"-B","-m","pytest","-q","-rs","-m","not slow",
                              "-p","no:cacheprovider","--disable-warnings"],cwd=view,env=env))
