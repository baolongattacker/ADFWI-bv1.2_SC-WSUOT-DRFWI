"""只读核对自动汇总、旧输入与两组实际训练配置，导出报告所需的配对表。"""
from prepare_configs import HERE, OLD, NAMES, PAIRS, base, frozen_hashes, sources, BANDS
from workflow.data_io import read_json, require, sha256
from summarize import R, METRICS, HOLD
import numpy as np


def main():
    """核对完整 20 步状态、首步门禁、终模和原组尺度，打印归因表。"""
    ctrl = read_json(HERE/"controls.json")
    require(read_json(R/"run_state.json")["state"]=="completed","调度未成功完成")
    require(ctrl["source_sha256"]==sources() and ctrl["frozen_sha256"]==frozen_hashes()
            and ctrl["parent_sha256"]==sha256(OLD/"controls.json"),"源文件或输入异常")
    for n in NAMES:
        out = HERE/"runs"/n
        require(read_json(out/"state.json")["state"]=="completed","未完成")
        ev = read_json(out/"s1b_eval.json")
        require(ev["steps"]==20 and ev["final_sha256"]==sha256(out/"artifacts/final_model.npz"),"终模异常")
        require(read_json(out/"report/ws_params_stage_1.json")==
                read_json(OLD/"runs"/PAIRS[n]/"report/ws_params_stage_1.json"),"实际分频参数漂移")
        cfg = read_json(out/"config.yaml")
        cfg["training"]["loss_type"] = "ws_duot"
        require(cfg==read_json(OLD/"runs"/PAIRS[n]/"config.yaml"),"失配类型以外的参数变化")
        require(read_json(out/"report/first_step_gate.json")["passed"],"首步异常")
        print(n,ev["stats"])
    data = read_json(R/"factorial.json")
    rows = data["final"]
    for k,v in rows.items():
        if k.startswith("A"):
            require(read_json(R/"trajectories.json")[k]==read_json(OLD/"results/trajectories.json")[v["arm"]],"轨迹漂移")
    print("gain",*METRICS)
    for k,v in rows.items():
        print("|",k,"|"," | ".join(f"{v['gain_'+m]:+.3f}" for m in METRICS),"|")
    print("rms, cosine,",*HOLD)
    for k,v in rows.items():
        print("|",k,"|"," | ".join(f"{v[m]:.5f}" for m in ["net_rms_m_s","cosine",*HOLD]),"|")
    for k in METRICS+HOLD:
        vals = [r for r in data["contrasts"] if r["metric"]==k]
        print("|",k,"|"," | ".join(f"{r['paired_extra']:+.5f}" for r in vals),"|")
    for r in data["contrasts"]:
        if r["metric"] in ("deep","gt400","sediment","deep_right") and r["representation"]!="default":
            print(r["representation"],r["metric"],"l2_vs_A1 interaction duot_vs_A2",
                  np.round([r[k] for k in ("l2_vs_A1","interaction","duot_vs_A2")],4))
    print("PASS")


if __name__=="__main__":
    main()
