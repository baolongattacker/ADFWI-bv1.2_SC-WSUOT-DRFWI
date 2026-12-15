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

## 新实验开发和验证

新增二维声学实验沿用 `cli/run_stage.py → workflow.engine.run`。优先更换数据归档、初模和配置。新模型只扩展 `workflow/data_prepare.py`，新目标函数或参数化只扩展相应数学实现和构造接口。统一报告通过 `evaluation/workflow_adapter.py` 进入根目录 `fwi_eval`。保留既有阶段质控、事件诊断和 V4-DW 归档入口。冻结清单包含 `workflow/_step_guard.py`，维护新策略时保留该文件。

### 层状模型与外部数组

以下示例均从仓库根目录运行，使用已有 deepwave01 环境。数据准备默认在 CPU 上完成。示例为小规模接口验证，正式研究的边界反射、频散、子波频谱和记录长度须按实际模型验收。每次选择新输出目录。

```bash
root=examples/DR-FWI
py=/home1/jiangdx/.conda/envs/deepwave01/bin/python
"$py" -B "$root/cli/prepare_data.py" --config "$root/configs/layered/prepare.yaml" \
  --out "$root/data/layered_demo"
```

- `model.type=layered` 使用从零开始的层顶深度（m），层顶节点归入下层。也可将整个 `model` 换成 `{"type":"npz","file":"path/to/models.npz"}`。三个同格数组为 `vp_true`、`vp_start`（m/s）和 `rho`（kg/m³），均为 [z,x]。坐标从零开始，不插值、不转置，`water_rows` 指顶部冻结行数。
- 炮、检索引和训练、留出索引均从 0 开始，工作流日志中的炮号从 1 开始。每炮一个震源，共享接收排列。修改几何、密度、子波、网格或后端时重新准备对应观测。仅改变初模可在反演配置中指定 `initial_vp` 指向 FP32 .npy。
- 单值 `band_hz` 默认生成对应主频的 Ricker 子波。区间频带必须提供已经处理的 `wavelet_npy`，长度为 nt，时间采样由 dt_s 指定。新准备入口直接按给定子波和同一 PML 生成全波场。可选 `direct_reference` 生成均匀介质参考场。V4-DW 的 160/20 格双边界、母记录带通和专门 QC 继续使用已冻结的归档。
- 新数据归档保存原始压力。训练和留出都对原始预测、观测按相同顺序扣参考场、加窗。已处理的冻结观测不重复处理。自定义预处理归档应在频带元数据声明 `obs_preprocessed=true` 和 `preprocessing` 中的 `subtract_direct`、`record_taper_s`，并保存对应参考场或窗。
- 生成清单记录数据准备配置、外部输入哈希、源码指纹、版本与设备。归档生成成功只说明基础检查通过。

获分配单张 GPU 后可按以下方式运行两步示例，沿用前文的启动器。长作业交给调度器或独立后台运行。

```bash
"$py" -B "$root/cli/launch_experiment.py" --seed 1234 \
  --config "$root/configs/layered/grid_l2.yaml" --out "$root/experiments/layered_demo" \
  -- "$root/cli/run_stage.py"
```

### 反演参数与恢复边界

- `training.ws_config` 先按记录长度和频率标定，再覆盖显式字段。阶段的 `ws_config` 按字段覆盖全局参数。ε、ρ 单位为 s²。原基准仍将高端频率取整后标定（8.5 Hz 对应 8 Hz），显式 `frequencies` 则直接用给定的 Hz 值标定。实际值保存到 `report/ws_params_<阶段>.json`。
- 旧版显式 frequencies 分支曾缺省使用 J=3、time_bin=8、epsilon=0.002、rho=0.1、chunk_size=64、pre_trace_normalize=false。若需要这套参数，应明确写出这些值。新默认沿用自动标定基准的 pre_trace_normalize=true。
- `subsequent_guard=true` 时，首步同时要求实际更新 RMS 达标、物理检查通过且目标严格下降。后续候选必须低于 `guard_config.max_loss_multiple` 倍步前目标，默认 1.25。拒步回滚网络、Adam、调度与梯度。日志 `update_seconds` 统计更新段耗时，不含写盘和后续留出诊断。
- 多阶段可省略 `training.updates`，显式给定时必须等于阶段总和。PML 频率与冻结清单一致。独立 `cli/eval_run.py` 按检查点阶段复测，裸 NPZ 请用 `--stage 阶段名`。该入口需要传播，离线比较使用下节命令。
- 新 custom_acoustic 配方记录 policy_version=2。旧检查点仍可只读评价，原程序负责原配方续跑。跨阶段接力只传入物理速度，同阶段恢复校验配方。续跑请保留原检查点相邻的诊断目录和快照。阶段末总报告的 initial 指整次反演起点，单步区域更新仍以本阶段初始模型为准。

### 统一离线评价

```bash
"$py" -B "$root/evaluation/evaluate_workflow.py" \
  --input-dir "$root/experiments/layered_demo" --config "$root/evaluation/layered.json" \
  --output-dir "$root/experiments/layered_demo_report" \
  --figures velocity error profiles waveform convergence depth_error wavenumber gradient
```

同一冻结归档的多个目录可一起传入 `--input-dir`，方法名取唯一目录名。仅对未完成结果显式使用 `--partial`。默认读取完整运行的 config.yaml、checkpoint.pt、终模及报告。缺失量不重算、不填零。报告记录输入指纹、统一评价域及跳过原因。波数分析需要连续全宽矩形评价域。

- 可选顶层 `diagnostics` 支持 `save_waveforms`（复用终模留出预测）、`gradient_step`（全局接受步号，保存平滑及参数化回传前的物理 dJ/dVp 和相邻 Vp）、`every`（按阶段间隔追加诊断，会增加留出正演及 SciPy DCT 开销）。
- `evaluation/marmousi_stage1.json` 使用当带历史。固定 2.5–15 Hz 的比较使用 `evaluation/marmousi_v4.json`。仅相同频带的实测值进入固定频带曲线。深部论文指标取 2000–2750 m，训练保护用的 1800 m 分界单独保留。其他模型可用 `regions.boxes` 定义以米为单位的 x_m、z_m 闭区间。未保存逐步场时不推算新区域的中间误差。

### 六组消融

```bash
"$py" -B "$root/cli/prepare_ablation.py" \
  --config "$root/configs/ablation/marmousi_six.yaml" --out /path/to/new_suite
```

此命令只展开配置。若准备时另传 `--gpu-uuids` 和已分配的一至两张完整 UUID，会同时生成可由 `cli/run_batch.py --jobs .../jobs.yaml --report .../dispatch.jsonl` 使用的任务表。派发前核对 controls.json 与输入，启动后再次检查实际冻结的配置与数据。输出路径写入清单，生成后请勿移动任务目录。

单频消融以一份公共配置为基准，只显式展开列出的参数化与目标组合。原独立 Grid 模板含高斯平滑且用于回归，纯参数化比较请使用六组表。该表禁用额外 Grid 平滑，Grid 与 CNN 使用各自名义学习率及相同物理首步目标序列。报告仍需检查实际 RMS、回退、累计更新量、净位移和模型误差。用于选参的留出炮属于验证集。新增试验先检查控制变量，再做小规模验证，程序完成与科学验收分别记录。
