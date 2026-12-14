# 科研开发与复现说明

当前科研开发目录已原地接入 GitHub 私有仓库。main 跟踪 origin/main，核心源码和正式实验入口可以通过 VS Code 暂存、提交与推送。

## 开发与版本记录

保持 `main` 可拉取和运行。新方法和大型消融在独立分支验证，例如 `feat/ws-duot-calibration` 和 `exp/marmousi-tv-ablation`。提交用 `type(scope): summary`，例如 `fix(wavelet): guard dead trace division` 或 `exp(marmousi): archive 11hz tv results`。论文定稿和关键基线用带注释的标签标识经验证的提交，例如 `v1.2-marmousi-s3`。已发布标签作为固定引用使用。

新文件和实验目录使用小写 ASCII `snake_case`，长期实验可加 `YYYYMMDD_` 前缀，批量序号统一补零，例如 `stage_01`、`iter_0001.png`。分支、标签及 CLI 的多词部分使用 `kebab-case`。延续项目既有文件名 `RUN_MEMO.md`。历史路径照旧用于复现，本机草稿放在 `scratch/` 或列入 `.git/info/exclude`。

## 已验证的实验归档

既有冻结配置、QC、指标与代表性图件保存在 [归档分支](https://github.com/baolongattacker/ADFWI-bv1.2_SC-WSUOT-DRFWI/tree/archive/sc-wsuot-20261203)。main 同时保留各实验目录的轻量科研证据和两份 representative_models.npz。代表模型速度单位为 m/s，坐标单位为 m，速度数组为 [深度,横向]。

## 双后端声学工作流

SC-WSUOT-DRFWI 基于原作者 Liu Feng 等的 ADFWI，迁移范围为二维各向同性变密度声波。工作流用 `backend: "deepwave"` 与 `pml.type: "deepwave_cpml"` 选择 Deepwave 0.1.0，用 `backend: "adfwi"` 与 `pml.type: "split_pml"` 选择历史 ADFWI。观测清单校验后端、PML 和采样配方。声学模板直接读取 V4-DW 冻结的 221×601 原生网格、24 训练炮和 4 留出炮，默认使用 20 格 CPML、12 炮微批与 16 段检查点。

配置在 `examples/DR-FWI/configs/marmousi_12p5m_dw/`。六份单阶段模板从 1D 线性初模起步。多阶段 L2 模板支持把 `training.parameterization` 设为 `grid` 或 `deep_cnn`，并按 20/40/60 步依次使用 2.5–8.5、2.5–11、2.5–15 Hz。可用 `initial_vp` 读取配套网格上的 FP32 `.npy` 热起点，工作流核验水层与速度界限并保存输入指纹。

Hybrid 可使用历史常值 `hybrid_weight`，也可选 `hybrid_calibration`。自动标定以阶段初模上的原始沉积层物理梯度计算 λ₀ = `target_ratio` × ‖∇Vp WS‖₂ / ‖∇Vp L2‖₂。两端乘子在第 1 到第 N 个接受步间线性插值。单步阶段取首端。检查点保存阶段 λ₀，阶段内续跑直接恢复。每步记录有效权重和两项损失，第 1 条记录带步 0 梯度诊断，最后一条记录带末步模型的梯度诊断。

从仓库根目录执行下列命令。常规测试默认跳过全尺寸 GPU 用例。没有 SciPy 或 Matplotlib 的环境可运行传播、训练和线搜索，出图与 DCT 复算需要在有相应包的环境运行。当前公共 Deepwave 与旧 adfwi 使用标准库 unittest。

```bash
export PYTHONDONTWRITEBYTECODE=1
dw01=/home1/jiangdx/.conda/envs/deepwave01/bin/python
public_dw=/opt/apps/anaconda3/envs/deepwave/bin/python
legacy_adfwi=/home1/jiangdx/.conda/envs/adfwi/bin/python
"$dw01" -B -m pytest -q -p no:cacheprovider
"$public_dw" -B -m unittest discover -s tests -v
"$legacy_adfwi" -B -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 RUN_SLOW_GPU_TESTS=1 "$dw01" -B -m pytest -s -p no:cacheprovider -m slow
```

```bash
root=examples/DR-FWI
cfg="$root/configs/marmousi_12p5m_dw/deep_cnn_stage1_hybrid.yaml"
CUDA_VISIBLE_DEVICES=0 "$dw01" -B "$root/cli/step1_line_search.py" \
  --config "$cfg" --target-rms 0.25 0.5 1 1.5 2 3 --out /tmp/marmousi-first-step.json
CUDA_VISIBLE_DEVICES=0 "$dw01" -B "$root/cli/launch_experiment.py" \
  --config "$cfg" --seed 1234 --out /tmp/marmousi_low_band -- "$root/cli/run_stage.py"
PYTHONPATH="$root" "$dw01" -B -m workflow.evaluate \
  --input-dirs "$root/a100_multiscale_v4_dw/results" --output-dir /tmp/marmousi-v4dw-replay
```

比较入口也接收多个同观测归档的 workflow 输出目录。用 `--partial` 显式允许中途检查点，用 `--device cuda:0` 重算工作流的阶段边界观测，用 `--broadband-hz 2.5 15` 显式锁定共同宽频。结果包含当前频带和固定宽频两套留出 L2、按总目录和可靠匹配集分别计算的跳周比例，以及 11 张共用物理色标的图。线搜索固定一组训练梯度试探全部目标。自动 Hybrid 在该梯度中包含 WS 与 L2 的两项必要物理伴随，合成后仅回传一次参数化网络。

阶段 2A 的两条 A10 队列记录在 `experiments/pilot_stage2a/manifest.json`。用 `supervisor.json` 查询总状态，用 `logs/*.json` 查每项 PID、设备和日志。15 Hz 接续及 CNN 烟测分别保存 `report/diagnostic_history.jsonl`，线搜索保存 `line_search.json`。两条队列结束后生成 `pilot_summary.json` 与 Grid/CNN 线搜索对照图。

精确环境版本见 [environment-deepwave01.json](environment-deepwave01.json)。Deepwave 0.1.0 的 checkpoint 补丁校验 `checkpointing.py` 的 SHA256 与唯一替换位置。自由面分段反传的末步补丁分别校验 `_engine.py` 和 `acoustic.py` 的 SHA256。两者在进程内幂等加载，源文件不匹配会中止对应路径。历史 `ADFWI/utils/velocityDemo.py` 用 `interp2d` 进行 Marmousi 重采样，在 SciPy 1.17 下无法执行。原生 12.5 m 冻结数据不经过这条重采样路径。

## 元数据暂存与本地运行文件

在 VS Code 暂存时，`research-metadata` 将实验元数据内的服务器项目路径转换为项目相对路径，已识别的服务器 Conda Python 路径转换为 `python`。凭据特征或未识别的服务器路径会阻止该文件暂存。`nbstripout` 过滤器从暂存版本清除 Notebook 执行输出、执行计数和 widget 状态，保留服务器磁盘上的 Notebook。文本统一使用 LF 入库。

每个克隆仓库使用 Python 3.9 或更新版本的独立工具环境安装 Git 过滤器和提交钩子。科学计算环境仍使用 Python 3.8.20。安装程序将工具解释器的绝对路径写入本机 Git 配置，VS Code 暂存时无需先激活工具环境。已安装的提交钩子也会直接审查暂存的实验元数据，即使尚未配置 clean 过滤器，仍会拒绝含服务器路径或凭据特征的暂存文件。

```bash
python -m pip install pre-commit==4.2.0 nbstripout==0.8.1
python examples/DR-FWI/filter_research_metadata.py --install
pre-commit install --install-hooks
```

钩子检查变更的暂存对象，核心代码和元数据单文件小于 1 MB，代表图和 `report/` 中的其他轻量文件小于 2 MB（十进制字节）。通用钩子另设 2048 KiB 上限，并检查私钥、YAML、JSON 和文件末尾换行。主仓库以 300 MB 以内为体积目标。合并前仍须审阅内容。Git 中配置的 SHA256 指向原实验文件，原运行配置和炮集须配套使用。检出另一版本或恢复配置会写入 Git 保存的内容。

## 新实验的目录与启动清单

实验目录根部保留 `manifest.json`、冻结的 `config.yaml` 和人工撰写的 `RUN_MEMO.md`。指标表和代表图放入 `report/`，炮集、权重和全量模型放入 `artifacts/`，逐轮图件放入 `frames/`，日志和监控记录放入 `logs/`。基准数据与大模型在服务器或外部存储归档，仓库收录校验清单。已有两个代表模型属于旧版归档。

新入口从 `ADFWI_EXPERIMENT_DIR` 获取输出根目录，从 `ADFWI_EXPERIMENT_CONFIG` 读取完整冻结配置，并应用 `ADFWI_EXPERIMENT_SEED`。通过 `launch_experiment.py` 启动这类入口，命令形式如下。

```bash
python examples/DR-FWI/launch_experiment.py \
  --out examples/DR-FWI/data/20261210_marmousi_sc_wsuot_tv_adapt_g01 \
  --config path/to/config.yaml --seed 42 -- path/to/new_entrypoint.py
```

启动器使用当前 Python 运行入口，启动前写入完整 `git_sha`、`git_dirty`、porcelain 状态、命令、环境版本、种子及入口和配置 SHA256。暂存、未暂存和未跟踪改动都会置 `git_dirty` 为真，Git 忽略项除外。正式基准优先在已提交的代码上运行。若启动时存在相对 HEAD 的已跟踪改动，启动器将二进制补丁写入本地 `artifacts/git_diff.patch`，并记录补丁 SHA256。补丁受 Git 的 clean 过滤规则约束，未跟踪源码、忽略文件及原始运行输入仍需另行留存。历史入口及其配套结果沿用原布局。

## 提交与推送前核查

1. 用 `git status --short -uall` 检查候选文件，逐项暂存。
2. 按暂存对象字节数检查体积。以下命令在 Bash 中运行。

   ```bash
   git diff --cached --name-only --diff-filter=ACMR -z |
     while IFS= read -r -d '' path; do
       printf '%s\t%s\n' "$(git cat-file -s ":$path")" "$path"
     done | sort -nr
   ```

3. 用 `git diff --cached --stat` 和 `git diff --cached` 核对范围、绝对路径及敏感信息。
4. 提交通过钩子后再推送。发现大文件进入历史时先确认提交是否已发布，另行协调历史修复。

完整环境、原始模型校验值和正式入口说明见下方复现参考。当前目录可能包含正在使用的实验成果，执行 prepare 或反演阶段前，应检查入口的输出目录和已有实验配方。

## 复现参考

### SC-WSUOT-DRFWI 科研归档

本归档基于 Liu Feng 等作者的 ADFWI 与 DR-FWI，研究一阶 Morlet 散射、KL 去偏非平衡最优传输失配与深度重参数化在跳周和速度成像中的作用。原作者声明、MIT 许可证、历史方法说明及源码头部署名均予保留。下方保留原版 README，作为框架来源与方法参考。

#### 核心方法与研究范围

- `ADFWI/fwi/misfit/ws_duot.py` 实现逐道 WS-dUOT。输入压力数组为 `[炮, 时间, 道]`，`dt` 单位为 s，Morlet 中心频率单位为 Hz，`epsilon` 与 `rho` 单位为 s²。
- `run_sc_wsuot_small.py` 提供层状异常体跳周基准、失配与参数化对照、时移梯度检查、CNN/U-Net 与多尺度细化实验。
- `run_sc_wsuot_marmousi.py` 提供 40 m Marmousi-2 的四组网格/CNN × L2/WS-dUOT 对照，以及后续多频段 L2+TV 细化。
- `run_sc_wsuot_marmousi_hd.py` 将 40 m 起点插值到 20 m 网格，进行 1.5–11 Hz 续接，保留有限差分梯度、吸收边界、频谱采样、多卡一致性与测速入口。
- `run_sc_wsuot_wide.py`、`run_sc_wsuot_imaging.py`、`run_sc_wsuot_ablation.py`、`run_sc_wsuot_fast_qc.py` 和 `sc_wsuot_diag_utils.py` 保留长孔径、成像、Oracle、晚时加权、正则化与梯度诊断。

归档中的“新增实现”表示相对本地旧 checkout 的差异。学术原创性及与已有文献的优先权需要独立文献审查。Oracle 使用真值构造诊断初模，解释其结果时应保留这一前提。

#### 目录与保留原则

| 路径 | 内容 |
|---|---|
| `ADFWI/` | 正演、采集、模型、FWI、DIP、失配、正则化、绘图与工具依赖 |
| `examples/DR-FWI/run_sc_wsuot_*.py` | 本研究的正式阶段入口 |
| `examples/DR-FWI/sc_wsuot_diag_utils.py` | 可观测性和梯度诊断依赖 |
| `examples/DR-FWI/data/sc_wsuot_*/` | 已有实验的配置、配方、QC、指标与代表性汇总图 |
| `examples/gradient_checking/` | 自动微分与有限差分的梯度核验 |
| `examples/acoustic/`、`examples/elastic/`、`examples/dip/` 等 | 保留的历史正式对照源码及数据生成 Notebook |
| `requirements.txt` | 原项目依赖定义 |
| `requirements-reproduction.txt` | 归档审查时 adfwi 环境实际安装的对应包版本 |
| `environment-reproduction.json` | Python、CUDA 构建版本及依赖版本快照 |
| `docs/Md_img/` | 原 README 方法图与项目标识 |
| `LICENSE` | 原 MIT 许可证 |

不同网络宽度、深度、初模、正则化及物理参数的历史脚本保留独立入口，便于追踪原始实验定义。相同的空 `__init__.py` 属于包结构的一部分。运行日志中的源码副本、整个旧 checkout、压缩分发包、原始模型、炮集、网络权重、缓存和逐轮大数组在本次清单中排除。

#### 环境与安装

2026-12-03 检查的运行环境为 Python 3.8.20、PyTorch 2.1.0、NumPy 1.24.4、SciPy 1.10.1、ObsPy 1.4.1、GeomLoss 0.2.6，精确版本见环境快照。Marmousi 重采样使用原实现的 `scipy.interpolate.interp2d`，应沿用所列 SciPy 版本。

```bash
conda create -n adfwi-reproduce python=3.8.20
conda activate adfwi-reproduce
python -m pip install -r requirements-reproduction.txt
```

有 GPU 时需按环境快照选择匹配的 PyTorch CUDA 构建，并检查 `torch.cuda.is_available()`。安装清单记录已有环境，归档审查未执行全新环境安装。历史入口中的 GPU 编号须与实际可用设备对应。

#### 从空输出目录复现实验

仓库中的 `data/` 是实验结果证据。大体积 `data.npz`、完整历史与 checkpoint 保留在原服务器，因此直接对该目录执行读取阶段会遇到缺失输入。严格的数据/配置指纹校验要求由 `prepare` 重建本次运行配套文件。

先在新目录中建立相同相对布局，只复制代码和依赖。这样可以保留仓库中的证据，并让新运行使用空输出目录。

```bash
mkdir -p ../adfwi-reproduce/examples/DR-FWI
cp -a ADFWI ../adfwi-reproduce/
cp requirements*.txt environment-reproduction.json ../adfwi-reproduce/
cp examples/DR-FWI/*.py ../adfwi-reproduce/examples/DR-FWI/
cd ../adfwi-reproduce
export PYTHONPATH="$PWD"
```

以下命令均在这一新运行目录中执行。固定随机种子与阶段配方已写在各入口和输出 JSON 中。GPU、CUDA、并行归约及依赖差异可能影响数值复现，比较时应同时检查输入 SHA256、网格、采集、频段、迭代数与指标定义。

##### 小规模基准

```bash
python examples/DR-FWI/run_sc_wsuot_small.py --help
python examples/DR-FWI/run_sc_wsuot_small.py --stage prepare --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage baseline --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage trace-qc --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage ablation --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage report --device cuda:0
```

后续学习率与细尺度对照通过 `--stage phase3-qc`、`--stage phase3 --case ...`、`--stage phase3-report` 运行，合法组名见 `--help` 和 `PHASE3_CASES`。硬基准需增加 `--hard` 并指定独立的 `--out examples/DR-FWI/data/sc_wsuot_hard`。

##### Marmousi-2 原始模型

40 m 和 20 m 实验需要公开 Marmousi-II 模型的三个压缩 SEG-Y 文件，放入 `examples/datasets/marmousi2_source/`。

- `vp_marmousi-ii.segy.gz`
- `vs_marmousi-ii.segy.gz`
- `density_marmousi-ii.segy.gz`

原下载逻辑和来源地址见 `ADFWI/utils/velocityDemo.py` 的 `download_marmousi_model`。本次保存了原服务器文件的 SHA256 到 `examples/datasets/marmousi2_source/checksums.sha256`，取得文件后在该目录执行 `sha256sum -c checksums.sha256`。下载可用性在本次审查中尚未验证。正式 Marmousi 入口会先检查三个文件是否存在。

##### 40 m 正式对照与细化

```bash
python examples/DR-FWI/run_sc_wsuot_marmousi.py prepare --device cuda:0
python examples/DR-FWI/run_sc_wsuot_marmousi.py fast-qc --device cuda:0
for case in grid_l2 dip_l2 grid_ws_duot dip_ws_duot; do
    python examples/DR-FWI/run_sc_wsuot_marmousi.py stage1 --case "$case" --device cuda:0
done
python examples/DR-FWI/run_sc_wsuot_marmousi.py stage2 --device cuda:0
python examples/DR-FWI/run_sc_wsuot_marmousi.py report --device cuda:0
```

`prepare` 和 `fast-qc` 均应先成功。`stage2` 读取 `dip_ws_duot` 的第一阶段终模。`--smoke` 可用于 40 m 自身的独立冒烟流程，正式高清衔接读取默认目录中的正式 40 m 成果。

##### 20 m 高清续接

完成上面的正式 40 m 流程后执行。

```bash
python examples/DR-FWI/run_sc_wsuot_marmousi_hd.py prepare --device cuda:0
python examples/DR-FWI/run_sc_wsuot_marmousi_hd.py fast-qc --device cuda:0
python examples/DR-FWI/run_sc_wsuot_marmousi_hd.py bench --device cuda:0
python examples/DR-FWI/run_sc_wsuot_marmousi_hd.py run --source dip_l2 --device cuda:0
python examples/DR-FWI/run_sc_wsuot_marmousi_hd.py run --source dip_ws_duot --device cuda:0
python examples/DR-FWI/run_sc_wsuot_marmousi_hd.py report --device cuda:0
```

高清输出的 `validation.json` 记录迭代完整性、配方一致性、梯度、频谱采样与吸收边界检查。可通过原有 `torchrun --standalone --nproc_per_node=2` 入口及 `--check-ddp` 检查双卡一致性。正式大算例需要根据炮数、网格、吸收层厚度及 checkpoint 设置评估显存，当前服务器的历史实验使用 A100 80 GB。

#### 代表性结果及解释边界

以下数值读取自服务器已有结果，并在归档审查时从终模重新计算速度 RMSE 核对。审查未重新运行完整反演。

| 算例 | 组别 | 全域 RMSE（m/s） | 中心区 RMSE（m/s） | 压力相对 RMS |
|---|---|---:|---:|---:|
| 40 m Stage 1 | CNN + L2 | 680.8 | 628.5 | 0.20091 |
| 40 m Stage 1 | CNN + WS-dUOT | 553.2 | 458.0 | 0.27583 |
| 40 m Stage 2 | WS 起点 + L2/TV 细化 | 512.8 | 346.5 | 0.02227 |
| 20 m 续接 | 来自 CNN + L2 | 666.76 | 585.87 | 0.039497 |
| 20 m 续接 | 来自 CNN + WS-dUOT | 501.32 | 354.56 | 0.029420 |

40 m 与 20 m 使用各自网格真值及频带，不能直接把跨网格差异归因于单个方法。小模型的 ZeroInit-CNN 在 `1e-4` 学习率下背景 RMSE 为 L2 259.0、WS-dUOT 208.0 m/s，在 `3e-5` 下分别为 250.0、278.2 m/s，结果具有学习率敏感性。

40 m 与 20 m 结果目录各新增 `representative_models.npz`，只提取已有数组中的 `vp_true`、`vp_init`、`x_m`、`z_m` 及各组终模 `vp_*`，用于小体积数值核验。速度单位为 m/s，坐标单位为 m，速度数组形状为 `[深度, 横向]`。它们不包含炮集、网络参数或逐轮历史。

高清配置、汇总和两组配方中原有的服务器绝对路径已在归档副本中转换为项目相对路径。原有 SHA256 值作为历史实验指纹保留，因此这四份脱敏文件的字节指纹与原服务器文件不同。归档 JSON 用于解释历史实验，复现运行应从空目录重新生成配套配置、炮集与配方。已有 `validation.json` 中的通过标志是原实验记录，其含义不扩展到脱敏后的证据副本。

本次完成了全部归档 Python 文件的 AST 语法检查、七个正式入口的 `--help` 导入检查、密钥/Token/凭据 URL 扫描及代表性终模 RMSE 核验。历史参数扫描、全新环境安装、全部 Notebook 与完整 GPU 反演尚未逐项重跑。原 README 中部分图和结果链接指向本次排除的大文件，复现以本节列出的入口为准。

#### 来源与许可证

框架来源为 https://github.com/liufeng2317/ADFWI 。原项目使用 MIT 许可证，版权为 Copyright (c) 2024 Liu Feng。原论文、DR-FWI 论文和作者联系方式见下方原始说明。正式论文写作应保留相应引用。

---
