# SC-WSUOT-DRFWI 的 Deepwave 声学传播验证

本目录执行 DW-S2 至 DW-S6。输入来自相邻的 V4 冻结目录，校验模型、子波和性能基准的 SHA256。V4 的 24 炮训练和 4 炮留出划分沿用原记录。Marmousi 边界 QC 取训练炮的两个边缘和两个中部炮。DW-S7 的短反演与主流程接入需单独授权。

## 源码核查与适配

| 项目 | ADFWI Split-PML | Deepwave 0.1.0 与适配方式 |
| --- | --- | --- |
| 接口 | `forward_split_pml` 输出 `["p"]` | 变密度 `deepwave.acoustic` 的 `sources={"volume_rate": ...}`、`receivers={"p": ...}` 和 `out.receiver_amplitudes_p` |
| 网格、几何 | 模型 `[nz,nx]`，炮检位置以整数格给出 | 二维轴名 `(y,x)` 对应 `(z,x)`，模型原样输入，位置按 `(z,x)` 组装，返回连续 `[shot,time,receiver]` |
| 内部差分 | 四阶交错网格，分方向推进压力、再更新半步速度 | 四阶交错网格，依次记录压力、推进半步速度和下一压力，`out.info` 核对内部子步与模型梯度采样均为 1 |
| 震源 | 压力率 `a`，每个压力步注入 `dt·a` | 体积率 `s`，每步注入 `dt·K·s`。取当前炮点 `K=ρv²` 并在计算图内换算 `s=a/K` |
| 时间与符号 | 正压，记录当前步注入后的压力 | 正压，同索引先记录再注入。末尾补一格零源，取 `p[...,1:]` 还原 V4 的记录采样，5501 个输出样点对应 5502 个推进步 |
| 密度 | 原生核对半格使用相邻整数节点的 `1/ρ` | 半网格浮力为 `2/(ρ_left+ρ_right)`，密度场固定，界面离散响应可有差异 |
| 吸收边界 | 方向分裂阻尼，参考速度 4800 m/s，无自由表面 | CFS-CPML 四面显式为 `pml`，同一频带真模和均匀水均固定 `max_vel=4800 m/s`、`pml_freq=10 Hz`（V4 母子波主频） |

源码依据为 `ADFWI/propagator/acoustic_split_pml.py`、`acoustic_propagator.py`、V4 的 `common.py` 和已安装 Deepwave 的 `acoustic.py`、`acoustic.cu`、`_staggered_grid.py`。固定炮点参考场与预测使用同一后端。合成观测随新后端重建。历史 ADFWI 振幅、波形相关和走时用于旁证。V4 冻结观测由母炮集滤波得到，DW-S4 的 Deepwave 对照使用冻结频带子波直接激发。

## 运行

公共环境的 Python 为 `/polaris/opt/apps/anaconda3/envs/deepwave/bin/python`。现有 WS-dUOT、CNN 与 Split-PML 从源码载入。SciPy、Matplotlib 和 pytest 缺席时可以用 NumPy、PyTorch 与 unittest 完成验证。Checkpoint 基线为 `None`，分段验证经过其原生的 reentrant `backward()`。

```bash
cd /vega/scratch/jiangdx/ADFWI/ADFWI-bv1.2_SC-WSUOT-DRFWI/examples/DR-FWI/deepwave_backend
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
dw_python=/polaris/opt/apps/anaconda3/envs/deepwave/bin/python
CUDA_VISIBLE_DEVICES= "$dw_python" -B -m unittest -v test_backend_checks
CUDA_VISIBLE_DEVICES= "$dw_python" -B verify_and_bench.py --audit-only
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

GPU 验证使用一张空闲 A10。后台启动命令如下，将 `gpu_uuid` 填为现场确认空闲的卡。重跑使用新报告目录和日志。结果原子更新至该报告目录。

```bash
gpu_uuid=GPU-填入物理UUID
CUDA_VISIBLE_DEVICES="$gpu_uuid" nohup "$dw_python" -B -u verify_and_bench.py \
  --resume-audit --gpu-uuid "$gpu_uuid" > logs/validation.log 2>&1 < /dev/null &
```

- DW-S2 输出 `physics_audit.json`。`estimate_memory` 用 `n_segments`，同时记录 5501 个记录样点和对齐后的 5502 个推进步。显存下界按 20% 余量预筛，及格要求实际占用低于 75%。
- DW-S3 输出 FP64/FP32 方向导数、原生 checkpoint、微批、脉冲定标与水层保护。水层经过冻结掩码和一次 Adam 更新后要求速度变化严格为 0。
- DW-S4 以 160 格 CPML 为共同参考，在 8.5 和 15 Hz 两带分别计算全域、远偏移和晚时相对 L2。报告 0.5% 目标与 2% 硬门禁分别能达到的最薄厚度。硬门禁失败则跳过 DW-S5。
- DW-S5 在 A10 上测 24 炮压力、完整梯度和一次同样输入的护栏损失前向。独立估计 120/360 步时间，双卡估算假设三臂独立、两臂并行再接剩余一臂。当前 Deepwave 和历史 ADFWI 的 PyTorch、CUDA 环境不同。
- DW-S6 在 2 炮、3 道的缩小算例验证 WS-dUOT 的模型方向导数，以及原生 DR-FWI CNN 在 L2 和 WS-dUOT 下的参数梯度。保留 Sinkhorn 收敛量与每个参数张量的梯度范数。
