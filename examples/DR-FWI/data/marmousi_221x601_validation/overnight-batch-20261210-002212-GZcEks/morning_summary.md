# Marmousi 221×601 夜间试验总汇

北京时间 2026-12-10T03:55:05.776185+08:00。监督器状态 **COMPLETED**。
10 Hz 接力判定 **DIAGNOSTIC_RELAY**。
中心化 CNN 判定 **FNN_IN_DIAGNOSTIC**。

WS-dUOT 远偏移失败率高于 10%，本轮 10 Hz 接力按诊断门控执行。

| 任务 | GPU | 状态 | 结果或门控原因 |
|---|---:|---|---|
| N1_stripe | 0 | COMPLETED | [日志](N1_stripe/run.log) |
| N1_bins | 0 | COMPLETED | 75 ms 通过，35 ms 通过，25 ms 通过，[日志](N1_bins/run.log) |
| N1_initial | 0 | COMPLETED | [日志](N1_initial/run.log) |
| N1_ws40 | 0 | COMPLETED | [日志](N1_ws40/run.log) |
| N1_cosine | 0 | COMPLETED | 右翼深部余弦 -0.0741，峰值显存 19.88 GB，[日志](N1_cosine/run.log) |
| N1_cosine_microbatch | 0 | SKIPPED_GATE | 25 炮余弦已保存 |
| N2_l2 | 0 | COMPLETED | ≥4 km 失败 56/845 (6.63%)，[5–6 km / >6 km 定位](N2_l2/failure_locations.json)，第 60 步沉积层 RMSE 274.79 m/s，[日志](N2_l2/run.log) |
| N2_ws_duot | 1 | COMPLETED | ≥4 km 失败 99/845 (11.72%)，[5–6 km / >6 km 定位](N2_ws_duot/failure_locations.json)，第 60 步沉积层 RMSE 285.03 m/s，[日志](N2_ws_duot/run.log) |
| N3_A_preflight | 0 | FAILED_SAFE | RuntimeError: 接力首步 RMS 或目标下降预检未通过，首步 RMS 10.000 m/s，[日志](N3_A_preflight/run.log) |
| N3_A | 0 | SKIPPED_GATE | 第 1 步预检未通过或缺少完整检查点 |
| N3_B_preflight | 1 | COMPLETED | 首步 RMS 10.000 m/s，第 1 步沉积层 RMSE 284.60 m/s，[日志](N3_B_preflight/run.log) |
| N3_B | 1 | COMPLETED | 第 20 步沉积层 RMSE 282.12 m/s，[日志](N3_B/run.log) |
| N3_C_preflight | 0 | COMPLETED | 首步 RMS 10.000 m/s，第 1 步沉积层 RMSE 283.44 m/s，[日志](N3_C_preflight/run.log) |
| N3_C | 0 | COMPLETED | 第 20 步沉积层 RMSE 278.40 m/s，[日志](N3_C/run.log) |
| N3_uncentered | 1 | SKIPPED_GATE | DIAGNOSTIC_RELAY |
| N4_l2_20 | 0 | SKIPPED_GATE | FNN_IN_DIAGNOSTIC |
| N4_ws_duot_20 | 1 | SKIPPED_GATE | FNN_IN_DIAGNOSTIC |
| N4_l2_40 | 0 | SKIPPED_GATE | FNN_IN_DIAGNOSTIC |
| N4_ws_duot_40 | 1 | SKIPPED_GATE | FNN_IN_DIAGNOSTIC |
| N4_diagnostic | 0 | COMPLETED | 沉积层 RMSE 344.68 m/s，[日志](N4_diagnostic/run.log) |
| N3_B2_preflight | 1 | SKIPPED_GATE | A/B/C 完成与 35 ms 全批显存门控未同时满足 |
| N3_B2 | 1 | SKIPPED_GATE | A/B/C 完成与 35 ms 全批显存门控未同时满足 |
| N5_tnl2 | 0 | COMPLETED | ≥4 km 失败 139/845 (16.45%)，[5–6 km / >6 km 定位](N5_tnl2/failure_locations.json)，第 40 步沉积层 RMSE 300.46 m/s，[日志](N5_tnl2/run.log) |

数值指标、检查点和详细结果见各任务子目录及 [morning_summary.json](morning_summary.json)。
