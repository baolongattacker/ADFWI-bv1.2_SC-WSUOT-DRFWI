# DR-FWI 数据与实验产物

本目录保存观测缓存、冻结配置、模型、检查点、日志、结果图和已有实验归档。已有路径和历史文件按原样保留，旧脚本继续服务原归档复现。后续在本目录创建独立输出目录，避免覆盖已有实验。

新实验的可执行代码放在上一级的入口或 `workflow/`，配置放在 `configs/`。产物目录禁止新增 `.py`、`*_source.py` 或源码快照文件夹。新入口由 `launch_experiment.py` 记录冻结的 `config.yaml`、`manifest.json` 和有改动时的 `artifacts/git_diff.patch`。配置与产物之间的关系见 [工作流](../configs/README.md)。
