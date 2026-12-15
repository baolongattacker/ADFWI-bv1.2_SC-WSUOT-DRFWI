# 新统一反演工作流 S0 GPU 数值与工程验收报告

- **验收日期**：2026-12-14 ~ 2026-12-15
- **独立输出目录**：`examples/DR-FWI/experiments/s0_gpu_acceptance_20261214/`
- **总体结论**：**通过（GO）** — 统一反演工作流（`workflow/engine.py` + 现有 CLI + `workflow_adapter` / `fwi_eval`）在 NVIDIA A10 GPU 环境下数值与工程验收全部通过，具备进入下一阶段受控科学实验（S1 失配机制研究 / S2 CNN 重参数化诊断）的条件。

---

## 一、数值验收汇总表

| 验收项目 | 验证方式 / 复用基准 | 核心实测结果 | 结论 |
| --- | --- | --- | --- |
| 现有自动化测试全集（含 GPU 慢测） | `RUN_SLOW_GPU_TESTS=1 pytest -v tests/`（单卡 A10） | **70 passed, 0 skipped, 66 subtests passed**（含 `M4DeepwaveRegression::test_native_grid_one_step` 逐比特压力/梯度/更新与零显存漂移回归、`test_cuda_zero_leak_*`、`test_cuda_memory_governance_*`、`test_multistage_relay_*`） | ✅ 通过 |
| 1. Deepwave 正演、散射场及原始/预处理一致性 | V4-DW 冻结 221×601 数据，对比 `a100_multiscale_v4_dw/common.py` 及 `obs_preprocessed=False/True` | 正演压力最大绝对差 `0.0`；散射场最大绝对差 `0.0`；原始 vs 预处理观测：`l2_peak` 目标差 `0.0` / 梯度差 `0.0`，`ws_duot` 与 `hybrid` 目标差 `0.0` / 梯度相对 L2 差 `2.03e-7`（与同输入重复调用 CUDA 归约噪声 `1.97e-7` 一致） | ✅ 通过 |
| 2. L2、WS-dUOT、Hybrid 目标值与物理梯度 | 221×601 全 24 炮历史比对（`pilot_stage2a` / `pilot_stage2a_cnn_diag`）+ 2 炮 GPU 方向有限差分 | 全 24 炮 WS-dUOT `J0=146.97792816`（与历史 16 位一致）、`‖g‖=0.01886130`；Hybrid `λ_base=0.34464447`（目标梯度比精确 `0.25`、`cos=0.2991`、合成梯度相对差 `1.87e-7`）；GPU 有限差分相对误差：`grid_l2=3.44e-6`、`grid_ws=8.75e-3`、`grid_hybrid=7.69e-3`，水层梯度 `0.0` | ✅ 通过 |
| 3. WS-dUOT 实际频率、ε、ρ、J、分箱及归一化 | `resolve_ws_params` + GPU `Misfit_WS_dUOT` + V2 冻结配置 | `[2.5, 8.5] Hz` 默认标定：`frequencies=(4.4, 6.4, 8.0)`, `J=8`, `ε=0.01320054 s²`, `ρ=0.33001358 s²`, `time_bin=69`, `pre_trace_normalize=True`, `trace_normalize=False`, `chunk_size=128`；单改 `ρ/ε/J/time_bin` 仅改变目标字段；显式 V2 频率 `(3.5, 5.5, 7.5)` 不取整且默认 `pre_trace_normalize=True`；V2 全参数 GPU 正反传有限且非零（`loss=0.00614`, `‖g‖=0.00383`）；4 组 WS/Hybrid 均写出 `report/ws_params_stage_1.json` | ✅ 通过 |
| 4. CNN 参数梯度及实际 Vp 更新 | 221×601 GPU 参数空间有限差分 + 物理梯度钩子比对 + 3 步实跑 | GPU 参数空间有限差分相对误差：`cnn_l2=3.37e-4`、`cnn_ws=7.95e-3`；CNN 与 Grid 捕获的物理 `dJ/dVp` 最大绝对差 `1.16e-10`；水层最大变动 `0.0 m/s`；实际 Vp 更新 RMS 与 `pilot_stage2a` 历史基准吻合 | ✅ 通过 |
| 5. 首步物理标定、后续步长保护及拒步回滚 | 221×601 GPU 实测 `_first_step` 与 `guarded_step` | 首步物理保护拒步后权重、梯度、空 Adam 与调度器（`last_epoch=0`）逐比特恢复；正常首步满足 ±5% RMS 容差且目标严格下降；后续步 `max_loss_multiple=0.5` 触发 `[["objective"], ["objective"]]` 并逐比特恢复权重、梯度、Adam 动量/步数/LR 及调度器；`max_loss_multiple=1.05` 精确按 `1.05×loss_before` 生效 | ✅ 通过 |
| 6. 多阶段模型接力与独立复测 | 2 阶段配置（省略 `training.updates` 自动求和为 2：`band_8p5 -> band_11`）+ 历史 `grid_ws_20` 检查点 `--relay-from` + `cli/eval_run.py` | 阶段交接 `max_absolute_m_s=0.0`；`--relay-from` 历史 `grid_ws_20`（20 步 8.5 Hz WS）至 11 Hz L2 物理速度差 `0.0 m/s` 并重新标定首步；`eval_run.py` 自动识别多阶段检查点阶段及裸 `final_model.npz --stage band_11` 复测留出 L2 均为 `0.816098 -> 0.799364`（与训练内评测逐比特一致） | ✅ 通过 |
| 7. 检查点恢复及优化器、调度器状态 | `e_grid_hybrid`（2+1 vs 3）、`f_cnn_hybrid`（2+1 vs 3）、CLI `launch_experiment + run_stage --resume`（1+1） | `e_grid_hybrid` 终态 `vp` 相对 L2 差 `1.16e-8`、Adam 张量最大差 `7.49e-10`、调度器完全一致（`last_epoch=3`）、`λ_base` 差 `3.0e-10`；`f_cnn_hybrid` 终态 `vp` 相对 L2 差 `5.83e-7`、调度器 `last_epoch=3`（LR 差 `7.6e-12`）；CLI `--resume` 通过 `policy_version=2` 与 `manifest.json` 校验并完整恢复诊断与梯度快照 | ✅ 通过 |
| 8. 真实物理梯度、速度快照与留出波形保存 | 6 组 3 步最小反演产物核查 | 6 组全部写出 `artifacts/gradient_snapshot.npz`（`[221, 601]`，`step=1`，SHA256 写入 `metrics.jsonl`）、`artifacts/final_model.npz` 与 `report/holdout_prediction.npz`（`[4, 5501, 151]`，SHA256 写入 `holdout_metrics.json`） | ✅ 通过 |
| 9. `workflow_adapter` 与 `fwi_eval` 统一离线评价 | `evaluation/evaluate_workflow.py` 对 6 组 3 步产物及历史 `pilot_stage2a/{ws_ext,hybrid_ext}` | 6 组产物零跳过（`skipped {}`）生成 `metrics.json`、`summary_metrics.csv` 及全部 8 张科研图件，所有模型/留出指标与引擎输出精确一致；历史归档兼容通过，缺失波形/梯度明确报告跳过而不重算 | ✅ 通过 |

---

## 二、运行配置、源码指纹与数据指纹

### 运行环境
- **GPU**：2 × NVIDIA A10（23,028 MiB），UUID：`GPU-a73531db-f258-696a-7e8f-042e6a0da27f`（GPU 0）、`GPU-98dd48d0-b95d-0ccc-d1a7-f5ee5cbefecb`（GPU 1）
- **软件栈**：Python `3.11.18`（`deepwave01`），PyTorch `2.14.1+cu132`（CUDA `13.2`，`tf32_matmul=False`，`tf32_cudnn=False`），Deepwave `0.1.0`，NumPy `2.4.6`，SciPy `1.17.1`，Matplotlib `3.11.2`
- **Git HEAD**：`6d45deb61954e18d130b1995dd793c0ccbd4175d`（在六阶段本地修改工作树上运行，未提交或推送）

### 核心源码 SHA-256 指纹
- `examples/DR-FWI/workflow/config.py`: `ea2000ba26b6c5e18621d77ced2ddfb1212b33543b9a5a7dbab51a4b8903dd8b`
- `examples/DR-FWI/workflow/data_io.py`: `255c3dc910d4db6e5465734ac6e377015f62ba05408087df00be7604fb365074`
- `examples/DR-FWI/workflow/model_loss.py`: `215569bb4f4ebdfedc3a570787b4191e4c9f7c1bad159321195b0862c6f67554`
- `examples/DR-FWI/workflow/engine.py`: `70bd9ed5f87c201dec09129c2976fba2f3b39707c4d7d5454016090dd7b27cbb`
- `examples/DR-FWI/workflow/evaluate.py`: `0c690b6430533445c6e09c186e548c85cc79c2ee0b8cb058ea0d6bbffabfe353`
- `examples/DR-FWI/workflow/_step_guard.py`（冻结）: `f9615b23c0781f54698b07a7821e4f053099149510a7291e425026c6ac752906`
- `examples/DR-FWI/workflow/experiment_checks.py`: `b5b40ba06ad99306ac59bf4e2e338f3b9162c0b0081ad591df93e286a11ef733`
- `examples/DR-FWI/cli/eval_run.py`: `5de43d70fe99df71a90f1512baf337cd89facd1911d783115873a9ac08928268`
- `examples/DR-FWI/cli/run_batch.py`: `3f293a28f83d2358860751b2e4ece4418c39028e0d0165670cd502a95848b953`
- `examples/DR-FWI/evaluation/workflow_adapter.py`: `22458c298eb4ee94b7f9a97c1afbfeb97081e7a216c30c3c88e0c270c900edf3`
- `examples/DR-FWI/evaluation/evaluate_workflow.py`: `f1968517f95f7193da6af6dbeb9da08eabdc97a76427a48c4cfc4aad2abc7367`
- `examples/DR-FWI/configs/ablation/marmousi_six.yaml`: `fcc17316389c8a6b2b9389100bbcbb74123ab83cc12907ff728050c506547a2e`

### 冻结数据 SHA-256 指纹（`examples/DR-FWI/a100_multiscale_v4_dw/frozen`）
- `manifest.json`: `b8fd9f0e2684ece1de3ac09477c084d7a2dbf87571a4962924077d0f40f39c3d`
- `models_and_geometry.npz`: `b5c5f2b7e931a0f6970b7644a9c193b34355c3c18d8a0b4c2d1a09430e29f7c7`
- `bands/band_8p5.npz`: `3196b32051d01cd9189d78666c3327199ceb9822d07c25703103b139695900a6`
- 公共炮集：训练炮 1–24（24 炮）、留出炮 25–28（4 炮），每炮 151 道，`nt=5501`, `dt=1 ms`，20 格 Deepwave CPML（`pml_freq_hz=10.0`, `max_vel_m_s=4800.0`, `accuracy=4`, `strict_step_ratio_one=True`），`subtract_direct=True`, `record_taper_s=0.25`，`seed=1234`，`batch_size=12`, `checkpoint_segments=16`，`center_sediment=False`，无额外 Grid 平滑。

---

## 三、六组 3 步最小 GPU 反演统计

原始 `marmousi_six.yaml` 已通过 `cli/prepare_ablation.py` 展开并核验 `controls.json`；实际 GPU 运行采用同控制变量的 3 步版本（`updates=3`, `diagnostics={save_waveforms: true, gradient_step: 1, every: 1}`），全部开启 `ADFWI_ABLATION_CONTROLS` 运行时防篡改核对。所有组水层最大变化均为 `0.0 m/s`，拒步重试次数均为 `0`，无显存回退（`memory_fallback=None`），稳态步 2→3 `post_allocated_bytes` 漂移为 `0 B`。

| 组别 | 参数化 / 目标 | 标定首步 LR | Step 1 目标（前→后） | Step 3 目标（前→后） | Step 1 / 3 梯度 L2 | Step 1 / 2 / 3 ΔVp RMS (m/s) | 终态沉积层 RMSE (m/s) | 留出相对 L2（初→终） | 单步耗时 (s) | 峰值显存 Allocated / Fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `a_grid_l2` | Grid / L2-peak | `2.0` | `171.425 → 167.596` | `164.315 → 162.015` | `0.01368 / 0.01327` | `1.977 / 1.718 / 1.221` | `414.096` | `0.79968 → 0.77993` | `12.3–12.5` | `6.08 GiB / 40.9%` |
| `b_grid_ws` | Grid / WS-dUOT | `2.0` | `146.978 → 140.015` | `133.986 → 129.886` | `0.01886 / 0.01943` | `1.994 / 1.665 / 1.177` | `413.393` | `0.79968 → 0.79412` | `69.2–69.6` | `8.01 GiB / 50.6%` |
| `c_cnn_l2` | DeepCNN / L2-peak | `1.3826e-4` | `171.425 → 168.578` | `165.236 → 162.095` | `109.6 / 234.7` | `2.004 / 2.343 / 2.237` | `414.261` | `0.79968 → 0.77866` | `12.3–12.4` | `6.19 GiB / 41.3%` |
| `d_cnn_ws` | DeepCNN / WS-dUOT | `1.4213e-4` | `146.978 → 146.005` | `144.915 → 143.907` | `35.84 / 74.35` | `1.962 / 2.264 / 2.136` | `414.250` | `0.79968 → 0.77924` | `69.2–70.1` | `8.12 GiB / 50.9%` |
| `e_grid_hybrid` | Grid / Hybrid | `2.0` | `176.519 → 169.349` | `279.099 → 274.127` | `0.01970 / 0.02489` | `1.995 / 1.657 / 1.163` | `413.370` | `0.79968 → 0.79001` | `69.7–120.0` | `8.01 GiB / 50.5%` |
| `f_cnn_hybrid` | DeepCNN / Hybrid | `1.3828e-4` | `176.519 → 175.089` | `287.579 → 284.212` | `54.45 / 268.7` | `1.961 / 2.188 / 2.015` | `414.248` | `0.79968 → 0.77988` | `70.1–120.1` | `8.12 GiB / 50.6%` |

注：Hybrid 组的 `e_grid_hybrid` 与 `f_cnn_hybrid` 标定出一致的 `hybrid_lambda_base = 0.344653`，有效权重按调度 `[0.5, 2.5]` 依次推进为 `0.172326 → 0.516979 → 0.861632`（因此步间总目标数值随权重增加而抬升，但每步内均为严格下降）。

---

## 四、检查点恢复结果

| 测试场景 | 终态 `vp` 相对 L2 差 / 最大绝对差 | Adam 状态最大张量差 / LR 差 | 调度器状态 | Hybrid `λ_base` 差 | 末步目标差（前 / 后） | 诊断历史 & 梯度快照 |
| --- | --- | --- | --- | --- | --- | --- |
| `e_grid_hybrid`（2+1 步 vs 连续 3 步，同 GPU 0） | `1.16e-8` / `1.83e-3 m/s` | `7.49e-10` / `0.0`（`param_groups` 完全相等） | 完全相等（`last_epoch=3`） | `3.00e-10` | `1.53e-5` / `3.05e-5` | 步 `0–3` 完整；梯度快照差 `2.79e-9` |
| `f_cnn_hybrid`（2+1 步 vs 连续 3 步，同 GPU 1） | `5.83e-7` / `1.00e-2 m/s` | `1.05e-3` / `7.60e-12` | `last_epoch=3`（`base_lr` 差 `1.52e-11`） | `7.19e-10` | `1.53e-5` / `9.16e-5` | 步 `0–3` 完整；梯度快照差 `1.40e-9` |
| CLI `launch_experiment + run_stage --resume`（`step_lr` 1→2 步，GPU 0） | 通过 `policy_version=2` 与 `manifest.json` 校验 | 完整恢复 | `last_epoch=2`，`completed` | N/A | Step 1 历史完全一致；Step 2 `167.596 → 163.852` | 步 `0–2` 完整；梯度快照 SHA256 完全一致 |

---

## 五、统一评价模块生成报告

1. **六组 3 步验收统一离线报告**：`examples/DR-FWI/experiments/s0_gpu_acceptance_20261214/eval_six_3step_report/`
   - 跳过项：`{}`（零跳过）
   - 产物：`metrics.json`（含 52 个输入与配置 SHA-256 指纹及 `adapter_sha256`）、`summary_metrics.csv` 及全部 8 张图件（`velocity_comparison.png`、`velocity_error.png`、`velocity_profiles.png`、`waveform_comparison.png`、`convergence.png`、`depth_error.png`、`wavenumber_error.png`、`gradient_update.png`）。
2. **历史归档兼容性离线报告**：`examples/DR-FWI/experiments/s0_gpu_acceptance_20261214/eval_historical_pilot_ext/`
   - 成功读取 `pilot_stage2a/{ws_ext,hybrid_ext}`，明确跳过缺失的 `waveform` 与 `gradient`，生成 `metrics.json`、`summary_metrics.csv` 及 6 张有效图件。

---

## 六、非阻塞观察项与最小建议

本次无核心数值或工程验收未通过项目，记录两项非阻塞观察供后续参考：

1. **6 组并排绘图排版警告（非阻塞）**：`fwi_eval/report.py:175` 在输出 6 组完整图件时出现一次 `UserWarning: constrained_layout not applied because axes sizes collapsed to zero`。所有 8 张 PNG 均正常落盘，建议后续正式 6 组论文出图前目视复核图件边距，如多子图过于紧凑，可最小化增大 `PlotStyle` 图高或微调子图网格间距。
2. **CUDA WS-dUOT 浮点归约微小非确定性（预期现象）**：在 NVIDIA A10 上对完全相同输入连续两次调用 WS-dUOT 反向传播存在约 `2.0e-7` 相对 L2 的 CUDA FP32 归约噪声，这是 `raw vs preprocessed` 梯度相对差（`2.03e-7`）与 2+1 续跑相对速度差（`1.16e-8 ~ 5.83e-7`）的物理来源，并非代码缺陷。

---

## 七、准入结论

**结论：具备进入下一阶段科学实验的条件（GO）。** 按任务停止条件，本次验收已完成并立即停止，未启动任何正式 20/120 步消融、未修改核心数学定义或网络架构、未修改历史结果、未提交或推送 Git。
