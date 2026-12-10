# DR-FWI 一次性脚本归档

下列脚本在迁移时通过了外部引用核查，源码按字节保留。关联脚本成组迁移。

- 数值和边界验算：`bench_marmousi_split_pml.py`、`verify_12p5m_split_pml.py`、`verify_20m_split_pml.py`、`verify_step3_hardening.py`、`verify_marmousi_boundary_and_cross_grid.py`、`verify_marmousi_25m_closeout.py`。
- 分阶段诊断：`diagnose_s4_kinematics.py`。
- 过渡期反演：`run_s2_fast_benchmark.py`、`run_s4_clean_ablation.py`、`run_s4_deep_relay.py`。

这里用于查阅原实现。脚本仍保留原来基于 `__file__` 的仓库路径、相邻导入和参数。需要执行历史命令时，从对应归档提交的独立检出运行。新实验使用 [配置工作流](../configs/README.md)。
