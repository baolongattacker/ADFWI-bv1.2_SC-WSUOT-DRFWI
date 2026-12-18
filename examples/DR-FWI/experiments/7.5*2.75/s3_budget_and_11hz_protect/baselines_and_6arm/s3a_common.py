"""S3-A 仅复用既有 S3 实验定义与冻结输入。"""
from copy import deepcopy
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
S3 = HERE.parent
RESULTS = HERE/"results"
sys.path.append(str(S3))
import prepare_s3_configs as old
from formal_common import ROOT, UUIDS, SEED, HOLD, BANDS, bind, environment, now, verify_bundle
from workflow.config import load_config, resolve_stages

NAMES = ["s3_f0_l2_peak","s3_f2_ws_duot_base"]
ORDER = NAMES + [old.NAMES[i] for i in (3,0,1,2)]
PAIRS = [[12,16],[4,1],[3,1],[2,1]]
PROBE = RESULTS/"probe_ckpt1_report.json"


def config_for(name,pair):
    """由组名及每批炮数、分段数生成 S3 四阶段配置，速度 m/s，频率 Hz。"""
    if name not in NAMES or pair not in PAIRS:
        raise ValueError((name,pair))
    cfg = old.config_for(old.NAMES[0])
    tr = cfg["training"]
    tr.update(batch_size=pair[0],checkpoint_segments=pair[1])
    if pair[1]==1:
        tr.update(memory_soft_limit_fraction=.85,memory_hard_limit_fraction=.92)
    for s in cfg["stages"][:2]:
        s.pop("ws_config")
        s["loss_type"] = "l2_peak"
        if name==NAMES[1]:
            s.update(loss_type="ws_duot",ws_config=deepcopy(old.SAFE))
    return cfg


def verify_old():
    """只读验证原四组配置、已完成状态、源文件与冻结数据，返回原控制清单。"""
    from workflow.data_io import read_json,require,sha256
    ctrl = read_json(S3/"controls.json")
    require(ctrl["passed"] and ctrl["bundle"]==verify_bundle() and ctrl["sources"]==old.sources()
            and ctrl["seed"]==SEED and ctrl["uuids"]==UUIDS and ctrl["holdout_indices"]==HOLD
            and ctrl["holdout_ws"]==old.SAFE,"S3 冻结依赖发生变化")
    for name in old.NAMES:
        p = S3/"configs"/(name+".yaml")
        out = S3/"runs"/name
        cfg = load_config(p,training=True)
        require(sha256(p)==sha256(out/"config.yaml")==ctrl["configs"][name] and cfg==old.config_for(name)
                and resolve_stages(cfg)==ctrl["resolved"][name] and read_json(out/"state.json")["state"]=="completed"
                and read_json(out/"s3_eval.json")["controls_sha256"]==sha256(S3/"controls.json"),name+" 配置或来源异常")
    return ctrl
