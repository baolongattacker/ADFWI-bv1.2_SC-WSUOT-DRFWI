# Marmousi-2 粗细网格增量精修

入口：`examples/DR-FWI/run_sc_wsuot_marmousi_incremental.py`。
输出限定在本目录；原40m与原HD脚本、数据、检查点及底层传播/梯度/WS-dUOT模块保持只读。

## 实验口径

- 两个Stage1来源均已完成150轮：`dip_ws_duot`、`dip_l2`。
- 40m Stage2：3/4/5 Hz分别40/50/60轮，共150轮。WS组只读复用历史终模；L2组补跑同样观测、TV、深度尺度、照明预处理、晚时增益及8→4全局余弦学习率。结果在`coarse40/<source>/`。
- 20m Stage2：只跑8 Hz 60轮、11 Hz 80轮，共140轮；两组使用同一观测、同一TV系数和同一精修配方。结果在`runs/<source>/`。后两阶段均为网格速度优化；来源名表示Stage1起点，不表示后续继续使用CNN或WS损失。
- 冒烟在`smoke/`，L2粗网格每频段仅1轮，高清每频段1轮；用于流程及数值验证，不用于公平质量比较。

## 新配方

- 40m→20m双线性插值，禁止外推，核验原节点；真实坐标x=5000–12960m、z=500–3500m。
- 深度参数倍率在2600m以下连续达到3.5；学习率8→1.5，全局余弦，频段切换重置Adam。
- TV保留原光滑定义与15m/s平滑常数，方向系数均0.25；2800–3500m对惩罚标量施加smoothstep权重1→0.25，使用完整自动微分。
- TV在共同的WS粗网格Stage2插值模型上按中心深部原始梯度RMS比0.0125标定，系数上限1.5；两组共享并冻结，不按真值或训练末期误差调参。初始梯度比不保证训练全程恒定，每段结束再次保存实测梯度。
- 时间增益严格为`1+4*clip((t-1)/3.8,0,1)**2`，4.8s后封顶5，仍保留5–6s尾波；报告分时间窗残差。
- 照明平滑支持半径1600m，20m网格span=80，对应原40m网格span=40；核的物理标准差约800m。
- 本地吸收层修改仅作用于传播器阻尼数组，不修改内核。80/120格未通过所有诊断模型与320格参考的1%记录差异门槛；选定160格、四次曲线，名义反射参数1e-6。三个诊断模型中最大记录差异0.7485%，均匀4800m/s最大尾波比0.1511%。该门槛是有限模型的经验校验，不是所有模型的误差保证。

## 执行与监控

Python环境：`python`。
`logs/run_incremental_mode_a.py`在冒烟门槛通过后自动补齐L2粗网格、生成正式炮集、中心差分校验、单卡重算档位测速，随后GPU0跑L2来源、GPU1跑WS来源，最后生成报告。

状态：`run_status.json`；阶段日志：`logs/coarse40_dip_l2.log`、`logs/fast_qc.log`、`logs/bench.log`、`logs/fine_dip_l2.log`、`logs/fine_dip_ws_duot.log`。
每5轮原子保存`checkpoint.pt`与`history.npz`。使用相同入口和参数可续跑；不要中途修改驱动、输入、配置、QC或重算段数，recipe会拒绝不一致的续跑。

手动续跑例子（重算段数须取原recipe或`bench/summary.json`中的实际值）：

```bash
PY=python
SCRIPT=examples/DR-FWI/run_sc_wsuot_marmousi_incremental.py
$PY -u "$SCRIPT" coarse --source dip_l2 --device cuda:0 --checkpoint-segments 0
$PY -u "$SCRIPT" run --source dip_ws_duot --device cuda:1 --checkpoint-segments 8
$PY -u "$SCRIPT" report
```

`logs/frozen_manifest.json`冻结原40m与原HD文件；最终报告重新计算SHA256并检查未污染历史成果。

## 输出与判断

最终输出：`metrics_table.md`、`summary.json`、`validation.json`、`velocity_comparison.png`、`deep_zoom_comparison.png`、`center_profiles.png`、`depth_rmse_history.png`。
除统一20m真值口径的全域/中心指标，还保存3000–3300m和3300–3500m的RMSE及平均偏差、250–500m波长谱能量/相干度/复谱误差、分段末期TV/数据梯度比。

验证通过只表明数值和归档一致，不代表深部恢复一定改善。新旧HD同时改变衔接、预算、正则化及预条件，因此新旧比较是整体方案比较，不能单独证明某一改动的因果贡献；两种Stage1来源之间使用同预算的新流程进行端到端比较。
