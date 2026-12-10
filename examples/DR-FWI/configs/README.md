# 配置驱动的 DR-FWI 工作流

`launch_experiment.py` 冻结配置并保存 Git 来源。训练入口读取启动器传入的配置、输出路径和种子。现有 ADFWI 环境可以直接读取示例使用的 YAML 1.2 JSON 子集。配置中的相对路径以仓库根目录为准。

## 代码位置

| 目录或文件 | 职责 |
| --- | --- |
| `configs/marmousi_221x601/` | 6 Hz 平方 L2、6 Hz WS-dUOT 和 10 Hz 平方 L2 接力示例 |
| `configs/marmousi_25m/` | 3/5 Hz 单卡九炮预演示例 |
| `workflow/config.py`、`workflow/data_io.py` | 验证冻结配方、观测指纹、炮集和检查点格式 |
| `workflow/model_loss.py`、`workflow/engine.py` | 复用已有参数化和目标，负责训练、续跑、接力与逐步存档 |
| `workflow/evaluate.py` | 留出炮、波形事件、模型区域误差和绘图 |
| `validation_next/`、既有顶层专题脚本 | 保留历史复现路径及各自实验逻辑。已接入的新实验从配置入口启动 |
| [`data/`](../data/README.md) | 观测、历史归档和独立运行的产物 |

## 启动、续跑、接力

在仓库根目录用现有 ADFWI Python 环境运行。先设置 `CUDA_VISIBLE_DEVICES` 为本次分配的单张 GPU UUID。先选独立的输出目录，再根据验证目的调整配置中的 `updates`。

```bash
export PYTHONDONTWRITEBYTECODE=1
python examples/DR-FWI/cli/launch_experiment.py \
  --out /path/to/outputs/marmousi_6hz \
  --config examples/DR-FWI/configs/marmousi_221x601/stage1_6hz_l2.yaml --seed 1234 \
  -- examples/DR-FWI/cli/run_stage.py
```

| 操作 | 传给 `cli/run_stage.py` 的参数 | 行为 |
| --- | --- | --- |
| 从冻结初模启动 | 无 | 建立当前频段的参数化和 Adam |
| 同频续跑 | `--resume /path/to/checkpoint.pt` | 恢复网络、Adam、调度器和步数。用相同的训练配置、代码与 GPU，调大 `updates`，并给出新的输出目录 |
| 切频或切目标 | `--relay-from /path/to/checkpoint.pt` | 只载入物理 Vp，检查逐点连续性，从第 1 步重新标定并初始化优化器 |
| 独立复测 | `python examples/DR-FWI/cli/eval_run.py --config … --ckpt … --out …` | 输出留出炮残差、区域 RMSE 和偏差、速度对比图。有参考配置时额外输出 10 Hz 固定事件复测 |

只复测历史切频事件时，给 `cli/eval_run.py` 加 `--events-only`。应在配置中给出原来的事件参考目录和观测归档。25 m 已有的 `final.npz` 可直接作为速度输入。

训练检查点在 `artifacts/checkpoint.pt`，包括已接受步和对应指标。`report/metrics.jsonl` 记录每步目标、参数梯度范数、实际 Vp 更新和分区误差。留出评测在阶段末执行。若启用后续步保护，沿用历史保护器的 1.25 倍目标上限。接力首步另用严格目标下降与物理步长检查。不同保护配置的曲线需分别标记。

221×601 支持 `grid`、`smooth_grid` 和 `deep_cnn`，研究用平方 L2 和 WS-dUOT。样例显式设置沉积层中心化并冻结水层。带完整原始配方的 6 Hz N2 SmoothGrid 历史检查点可用于续跑，归档 NPZ 和可识别的旧检查点可用于物理速度接力与复测。工作流直接运行迁入的计算函数，并读取冻存原始数据、事件基准和清单，按原路径核验历史指纹。10 Hz 的固定事件基准使用 25 炮训练集。五炮留出压力和时移单独保存。

同频续跑会核对工作流源码指纹。由整理前的新工作流生成的阶段检查点，可用原源码继续同频运行，或用当前入口单独评测及切频接力。

25 m 接入固定 9 炮预演，沿用现有 CNN 深度衰减、观测窗、分区和独立 7 炮留出。旧 L2 口径在配置中写成 `l2_trace_norm`，即逐道求时间积分的平方根，再应用道权重求和。`l2_squared` 专用于 221×601 的平方 L2 反演。25 m 现有 78 炮准入、双卡梯度归约、细网格 TV 与正式监督器仍由原入口负责。

## 批量派发

`python examples/DR-FWI/cli/run_batch.py --jobs jobs.yaml --report batch.jsonl` 接受如下结构。只把已经能独立启动的作业放入同一任务表，续跑或接力的输入路径须在启动前存在。

```json
{
  "gpu_uuids": ["GPU-00000000-0000-0000-0000-000000000000"],
  "jobs": [
    {
      "out": "/path/to/outputs/marmousi_6hz",
      "config": "examples/DR-FWI/configs/marmousi_221x601/stage1_6hz_l2.yaml",
      "seed": 1234
    }
  ]
}
```

每个任务条目也可提供 `resume` 或 `relay_from`。批处理只使用已分配且当前无显存占用的 GPU，记录启动及退出码。批量长作业应由服务器调度器或独立后台机制启动。阶段执行完成与科研门禁结果分别读取退出码及相应评测文件。

## 后续编写约定

- 新实验先写配置并固定数据来源、炮集、窗、PML、损失与随机种子。配置变化足够实现的实验直接复用入口。
- 添加新目标函数时，先写清公式、归约维度、`dt` 因子、归一化及与微批的关系。用同一个输入比较旧版首步目标、梯度和实际 Vp 更新，再做短跑。
- 新增数据集时，把炮号、物理坐标、单位、训练掩码和留出炮校验集中在数据适配器。只复用含义相同的计算。
- 用原子检查点恢复状态。遇到失败先看 `logs/run.log`、首步试探与门禁输出，从可复现的检查点排除问题。
- 准入继续沿用对应研究方案的固定指标。准备替换旧线时，先重放归档检查点及最小反演，再办理迁移。
