"""本实验的绝对路径、S3 数据接口与物理卡绑定。"""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"formal_dw_56shot_multiscale"))
from formal_common import ROOT, DR, UUIDS, SEED, BANDS, bind, environment, now

RESULTS = HERE/"results"
ARMS = ["full_l2_peak", "full_ws_v2_11hz"]
PARTS = ["part1_25m", "part2_12p5m"]
FROZEN = [HERE/"frozen_full_25m", HERE/"frozen_full_12p5m"]
HOLD = list(range(3,84,7))
S3 = HERE.parent/"s3_budget_and_11hz_protect/configs/s3_f5_11hz_protect.yaml"
os.environ.update(MPLCONFIGDIR=str(HERE/".mpl"), MPLBACKEND="Agg", NVIDIA_TF32_OVERRIDE="0")


def base(part, hi):
    """输入网格编号 0/1 和速度上限 m/s，返回训练及归档共用物理配置。"""
    return dict(dataset="custom_acoustic", backend="deepwave", observations=str(FROZEN[part].relative_to(ROOT)),
                pml=dict(type="deepwave_cpml",cells=20,max_vel_m_s=float(hi),pml_freq_hz=10.,
                         accuracy=4,strict_step_ratio_one=True,free_surface=False),
                preprocessing=dict(subtract_direct=True,record_taper_s=.5))
