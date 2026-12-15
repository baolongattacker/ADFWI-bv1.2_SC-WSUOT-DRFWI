# Deepwave V4 多尺度 L2 反演

本目录固定与 ADFWI V4 相同的 12.5 m Marmousi 网格、37 行水层、固定密度、24 个训练炮、4 个留出炮与三个 V2 第 120 步的起点。三档频带 2.5–8.5、2.5–11、2.5–15 Hz 分别运行 20、40、60 步。每阶段重新标定实际 Adam 首步至 2.0 m/s，保留 V4 步长护栏与接受后才推进的调度。后两档的首步允许按 V4 规则回退。

传播采用上一轮验收的 Deepwave 0.1.0 变密度压力后端。反演用 20 格 CPML，参考母观测用 160 格 CPML，默认 12 炮/微批、16 段 checkpoint。两种边界都以同厚度均匀水参考场扣直达波。记录末端保持 0.25 s 余弦窗。母记录默认从原生真模和冻结母子波重新正演，历史 V4 冻结文件仅供复用模型、几何与子波，并保留字节 SHA256。

## 数据与执行环境

- GPU 环境在 `/polaris/opt/apps/anaconda3/envs/deepwave`。执行传播、V4 峰值归一化 L2、PyTorch 沉积层平滑、Adam 和 checkpoint。
- AUX 环境在 `/home1/jiangdx/.conda/envs/adfwi`。只读复用相邻 V4 的零相位 SOS 带通、事件诊断、正交 2D DCT-II 能量分解和十张图的绘图程序。
- `frozen/qc_report.json` 记录三带 28 炮对应的 20 格与 160 格边界差、以及 20 格直接带通源回放与 20 格母记录带通的差。边界的全域、远偏移和晚时相对误差均要求低于 2%，另记 0.5% 目标。回放全域相对误差要求低于 1%。
- `frozen/manifest.json` 以实际落盘字节绑定 QC、输入和执行源码。两个环境都使用 `PYTHONDONTWRITEBYTECODE=1` 和 Python 的 `-B`。

## 短反演和验收产物

`launch_s7.sh` 在单张空闲 A10 上串联单测、数据冻结、Hybrid 10 个接受步、L2 3 个接受步、离线比较和验收。运行中记录 `results/dw_s7_smoke/job_status.json`，各臂另有 `status.json`、`history.jsonl` 和接受步 checkpoint。评审用 `results/dw_s7_smoke/assessment.json` 审查起点、第 1 步与末步的训练损失、当带和固定 15 Hz 留出炮相对 L2、沉积域与核心区 RMSE。深部 RMSE 单列供判断。L2 作为 2.0 m/s 首步严格下降和零回退校验，Hybrid 十步还要求留出与模型指标在三个采样点单调并净改善，训练损失每步下降。验收同时检查水层严格冻结、峰值显存低于 75% 与十张科研图件。

正常的数值门禁与合成模型恢复结果分别记录在验收 JSON。阶段中断可从本目录内已有可信 checkpoint 恢复到新输出路径，原输出供追溯。AUX 的输入和输出分别落在各臂的 `diagnostic_inputs/` 与 `events/`，恢复中涉及的已保存诊断输入需保留。

## 双 A10 正式启动

DW-S7 通过且获得正式反演授权后，从本目录运行：

```bash
DW_GPU0_UUID=GPU-a73531db-f258-696a-7e8f-042e6a0da27f \
DW_GPU1_UUID=GPU-98dd48d0-b95d-0ccc-d1a7-f5ee5cbefecb \
nohup bash launch_dual_gpu.sh > logs/formal_supervisor.log 2>&1 < /dev/null &
```

GPU 0 串行 L2 与 WS 两臂，GPU 1 运行 Hybrid。三臂全部成功后自动执行正式比较。上一轮 12 炮/16 段的 12.21 s/步乘以关键路径 240 步约 48.9 分钟，实际耗时还包括阶段边界诊断、回退、检查点与绘图。
