# fwi_eval · 二维 FWI 结果评价

提供内存数组、通用 NPZ 与独立报告接口，支持 F01–F06 和 D01–D03。
将 `fwi_eval/` 放在项目根目录，从该目录运行 Python，或将该目录加入
`PYTHONPATH`。Python 3.8 及以上，数值部分依赖 NumPy，创建图件时才导入
Matplotlib。只有 D02 需要 SciPy。内存绘图函数不读写文件。报告入口只读已保存的输入，不加载反演框架或执行正演。

## 最小合成示例

```python
import numpy as np
import fwi_eval as fw

x = np.arange(0, 3001, 25.)
z = np.arange(0, 1251, 25.)
truth = 1500 + 1.2 * z[:, None] + 300 * (z[:, None] > 700 + 100*np.sin(x/500))
active = np.broadcast_to(z[:, None] >= 200, truth.shape)
initial = np.where(active, truth - 160, truth)
ref = fw.ModelReference(truth, initial, x, z, active)
run = fw.InversionResult("l2", "L2", np.where(active, truth + 30, truth),
                         vp_start=initial, x_m=x, z_m=z)
config = fw.EvaluationConfig(profiles_x_m=[750, 1500, 2250])
style = fw.PlotStyle(vp_limits_m_s=(1300, 3500), error_limits_m_s=(-200, 200))
rows = fw.evaluate_models(ref, [run], pcc=True, snr=True)
fig = fw.plot_velocity_comparison(ref, [run], config, style)
errors = fw.plot_velocity_error(ref, [run], config, style)
profiles = fw.plot_velocity_profiles(ref, [run], config, style)
print(rows[-1], fig.fwi_metadata)
```

三张图均返回独立的 Matplotlib Figure。调用者可在 Notebook 展示，或用
`fig.savefig(..., dpi=style.dpi)` 保存到新的文件。单面板接口
`draw_velocity(ax, vp, ref, style)`、`draw_error(ax, vp_minus_true, ref, style)`
和 `draw_profile(ax, vp_column, z_m, style.methods["l2"], label="L2")`
只操作传入的 Axes。单独排版时由调用者管理图例和色标。

## 评价约定

- 速度为有限正数，单位 m/s，数组顺序为深度、横向。坐标为递增均匀的物理节点（m）。
  省略结果坐标即声明使用公共网格，独立来源应显式提供两轴。程序不猜测单位、
  转置、插值或外推。各方法须由调用者确认对应同一真值及观测。
- `eval_mask` 是预先确定的共同布尔评价域，应排除固定水层、吸收边界及冻结区域。
  `regions` 的每个非空掩膜须是其子集。可用
  `dataclasses.replace(ref, regions={"deep": ref.closed_region(z_m=(800, 1250))})`
  添加闭区间分区。复现 V4-DW 时，core 用 x ∈ [1500, 6000]、z ∈ [475, 2000]，
  deep 用 z ∈ [2000, 2750]，均与沉积域相交。2000 m 的中心节点参与两项独立
  统计，不能将区域节点数相加作为全域分母。深部左右区分别用 x < 1500 和 x > 6000。
- `evaluate_models` 输出公共 initial、每种方法已提供的 start 和 final 各区域指标。
  误差为估计减真值。RMSE、Bias 用 m/s，relative_l2_pct 为相对于真值范数的百分数。
  PCC 遇常值返回 None，完全恢复时 SNR 为正无穷。零速参考模型无效。
  数值计算使用 float64，显示裁剪不参与评价。
- F01 显示完整速度。F02 首图是公共初模误差，掩膜外灰显。设置
  `show_method_starts=True` 可追加与公共初模不同的起点。F03 要求 2–4 条不同的
  剖面，选最近节点，等距取左。共享位置和超限比例等信息见 `fig.fwi_metadata`。
  自定义方法用稳定 ID，在 `style.methods` 基础上扩展颜色、线型、线宽。
- `WaveformData` 使用 [炮,时间,道]，时间用 s。两端须独立声明时间轴、炮号和有序处理
  记录，例如 `("bandpass:2.5-15Hz", "taper:0.1s")`，原始数据填空元组。
  两端坐标约定相同，检波点可用 [道] 或 [炮,道]。处理记录须包含实际参数，
  程序只能检查声明的一致性。调用 `mean_cc(pair, relative_threshold=config.cc_relative_threshold)`
  计算逐道去均值相关的等权均值。任一端标准差不超过该端最大道标准差的指定比例时
  剔除该道，返回绝对阈值、保留与剔除道数。无有效道时均值为 None。

## 生成报告

在上面的 Python 示例后调用 `fw.evaluate(ref, [run], config, style, "new_report")`。
来源为文件时用 `protected=[...]` 明确受保护的目录，命令行会自动传入。默认生成
F01–F05 中有数据支持的图。传 `figures=["depth_error", "wavenumber"]` 可单选诊断。
`figures=[]` 仅生成两份数值报告，不依赖 Matplotlib。缺失可选输入时报告
`skipped` 原因，不绘制不完整的方法对比。数组、单位、几何或数值不一致时直接报错。

当前仓库的 V4-DW 入口如下，命令从仓库根目录运行。

```bash
base=examples/DR-FWI/a100_multiscale_v4_dw
python examples/DR-FWI/evaluation/evaluate_v4_dw.py \
  --input-dir "$base/results" --frozen-dir "$base/frozen" \
  --output-dir /tmp/v4-eval-new \
  --figures velocity error profiles waveform convergence zoom depth_error wavenumber gradient
```

适配器优先读取 `results/formal_memory_fix`，也接受单个已完成实验臂目录。
检查冻结 QC、清单和所用冻结文件指纹、速度范围、水层、分区及终模配对，
将炮检网格索引换为 m。按冻结排列从第 24 号炮开始取 4 炮留出集（零基编号）。
预测来自终态 `diagnostic_inputs`，不重复滤波、减直达波或加窗。用归档宽频
相对 L2 核验重读值，绝对容差 1e-10。该归档没有逐网格物理梯度，D03 跳过。
`elapsed_s` 和峰值显存沿用各运行摘要的统计范围，不推算前序反演或重启前的成本。
项目参数可查 `examples/DR-FWI/evaluation/marmousi_v4.json`。

## 迁移到其他项目

只复制 `fwi_eval/` 即可。下面用前文合成数组创建一个独立输入示例。
示例写入当前目录，请在空目录使用。

```python
import json
from dataclasses import asdict
from pathlib import Path

np.savez("reference.npz", vp_true=truth, vp_initial=initial, x_m=x, z_m=z,
         eval_mask=active, region_deep=active & (z[:, None] >= 800))
np.savez("l2.npz", vp_final=run.vp_final, vp_start=run.vp_start, label="L2")
Path("model.json").write_text(json.dumps(dict(
    model_id="synthetic", evaluation=asdict(config), style=asdict(style))))
```

```bash
python -m fwi_eval --reference reference.npz --results l2.npz \
  --config model.json --output-dir new_report
```

- 输入 NPZ 不使用 pickle。参考文件中 `region_<name>` 为可选的布尔分区。
  每个方法至少给出 `vp_final`。默认以文件名主干为方法 ID，也可给定字符串标量
  `method_id`、`label`。显式提供的 `x_m`、`z_m` 必须与参考网格一致。
- 可选波形字段以 `wave_` 为前缀，对应 `WaveformData` 各构造参数，包括
  `wave_observed`、`wave_predicted`、`wave_time_s`、`wave_predicted_time_s`、
  `wave_source_x_m`、`wave_receiver_x_m`、`wave_shot_ids`、`wave_predicted_shot_ids`、
  `wave_preprocessing_state` 和 `wave_predicted_preprocessing_state`。处理记录使用
  Unicode 字符串数组。可用 `wave_shot_set` 和 `wave_band_hz` 显式声明炮集和频带。
- 可选 `history_json` 为 JSON 字符串标量，内容是按实际接受步排列的
  `HistoryPoint` 对象列表，每条至少有 `step` 和 `stage`。模型域的
  `effective_rmse_m_s`、`deep_rmse_m_s` 必须使用参考对象的相同分区。
- D03 需要 `snap_step`、`snap_gradient_vp`、`snap_vp_before`、`snap_vp_after`
  和 `snap_gradient_unit`，分别表示接受步编号、更新前物理梯度、相邻两步速度和梯度单位。
  网络参数梯度、RMS 统计和优化器状态不能替代空间梯度。

## 图件与数值口径

| 选择名 | 输出 | 说明 |
|---|---|---|
| velocity | velocity_comparison | 共同物理色标和剖面位置 |
| error | velocity_error | 有符号误差，零中心对称范围 |
| profiles | velocity_profiles | 2–4 个不同的网格列 |
| waveform | waveform_comparison | 同炮、同道的原始评价记录与残差，单道显示窗口独立 |
| convergence | convergence | 有效区域和深部 RMSE、留出残差 |
| zoom | regional_zoom | 使用 roi_x_m、roi_z_m，沿用速度色标 |
| depth_error | depth_error | 逐深度 RMSE 与 Bias，空深度不填零 |
| wavenumber | wavenumber_error | 正交二维 DCT-II 功率及各波长组 RMSE |
| gradient | gradient_update | 同一步 dJ/dVp 和实际 ΔVp，分列定标 |

- F04 的 A 是整套共同观测绝对值 p99。残差半幅优先用固定 `residual_limit`，
  否则用 A 除以 `residual_gain`（默认 1）。默认取最接近模型水平中心的炮，
  也可指定 `shot_id`。取绝对偏移距 10%、50%、90% 分位附近的检波道。
  各面板按对应观测窗峰值的 1.05 倍统一定标，零峰值回退至 A。V4-DW 默认
  `trace_window_s=[2.2,3.7]`，不影响全记录统计。
- F05 第 0 步用各自的起点，虚线标出公共初模。默认画
  `broadband_holdout_rel_l2`，仅标出有记录的宽频采样点。
  设 `history_band="stage"` 后按阶段分别画 `stage_band_rel_l2`，不跨段连接。
- D02 使用共同掩膜内连续全宽矩形，裁去固定水层，不置零。DC 进入最长波长组，
  径向波数区间左闭右开。分组均方和与全域 RMSE 平方差的绝对值须小于
  1e-8 m²/s²。二维谱采用共同显示范围，显示下限不影响数值积分。
- D03 原始幅值要求同一接受步、相同梯度单位，梯度与速度更新各列独立共享尺度。
  `normalize_gradient_panels=true` 时各面板除以各自绝对峰值，仅比较空间形态。

## 文件保护与复现

输出目录默认须为空或不存在。命令行 `--overwrite` 仅允许原文件集合一致、
已有图表哈希匹配的模块报告。输入和冻结目录及其内部路径始终禁止输出，
包括符号链接。改选图件或格式时另用新目录。

`summary_metrics.csv` 固定列顺序为
`experiment_id,method_id,state,domain,region,shot_set,band_hz,step,metric,value,unit,n_valid`。
`state` 为 initial、start、final。相对 L2 的数据域分母是观测整体范数，
`n_valid` 记录采样点数，Mean CC 记录有效道数。配置、输入和代码指纹、掩膜、
历史、剔除阈值、诊断数据、截断比例、缺失项与输出校验和见 `metrics.json`。

## CPU 验证

从仓库根目录运行。V4-DW 回归在有归档时只读运行，其余测试用人工数据。
迁移测试只复制独立包到临时目录，清空 PYTHONPATH 后运行 CLI。

```bash
CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg python -B -m pytest -p no:cacheprovider -q tests/test_fwi_eval*.py
CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_fwi_eval*.py'
```
