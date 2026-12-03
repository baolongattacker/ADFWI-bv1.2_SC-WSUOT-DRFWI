# SC-WSUOT-DRFWI 科研归档

本归档基于 Liu Feng 等作者的 ADFWI 与 DR-FWI，研究一阶 Morlet 散射、KL 去偏非平衡最优传输失配与深度重参数化在跳周和速度成像中的作用。原作者声明、MIT 许可证、历史方法说明及源码头部署名均予保留。下方保留原版 README，作为框架来源与方法参考。

## 核心方法与研究范围

- `ADFWI/fwi/misfit/ws_duot.py` 实现逐道 WS-dUOT。输入压力数组为 `[炮, 时间, 道]`，`dt` 单位为 s，Morlet 中心频率单位为 Hz，`epsilon` 与 `rho` 单位为 s²。
- `run_sc_wsuot_small.py` 提供层状异常体跳周基准、失配与参数化对照、时移梯度检查、CNN/U-Net 与多尺度细化实验。
- `run_sc_wsuot_marmousi.py` 提供 40 m Marmousi-2 的四组网格/CNN × L2/WS-dUOT 对照，以及后续多频段 L2+TV 细化。
- `run_sc_wsuot_marmousi_hd.py` 将 40 m 起点插值到 20 m 网格，进行 1.5–11 Hz 续接，保留有限差分梯度、吸收边界、频谱采样、多卡一致性与测速入口。
- `run_sc_wsuot_wide.py`、`run_sc_wsuot_imaging.py`、`run_sc_wsuot_ablation.py`、`run_sc_wsuot_fast_qc.py` 和 `sc_wsuot_diag_utils.py` 保留长孔径、成像、Oracle、晚时加权、正则化与梯度诊断。

归档中的“新增实现”表示相对本地旧 checkout 的差异。学术原创性及与已有文献的优先权需要独立文献审查。Oracle 使用真值构造诊断初模，解释其结果时应保留这一前提。

## 目录与保留原则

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

## 环境与安装

2026-12-03 检查的运行环境为 Python 3.8.20、PyTorch 2.1.0、NumPy 1.24.4、SciPy 1.10.1、ObsPy 1.4.1、GeomLoss 0.2.6，精确版本见环境快照。Marmousi 重采样使用原实现的 `scipy.interpolate.interp2d`，应沿用所列 SciPy 版本。

```bash
conda create -n adfwi-reproduce python=3.8.20
conda activate adfwi-reproduce
python -m pip install -r requirements-reproduction.txt
```

有 GPU 时需按环境快照选择匹配的 PyTorch CUDA 构建，并检查 `torch.cuda.is_available()`。安装清单记录已有环境，归档审查未执行全新环境安装。历史入口中的 GPU 编号须与实际可用设备对应。

## 从空输出目录复现实验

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

### 小规模基准

```bash
python examples/DR-FWI/run_sc_wsuot_small.py --help
python examples/DR-FWI/run_sc_wsuot_small.py --stage prepare --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage baseline --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage trace-qc --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage ablation --device cuda:0
python examples/DR-FWI/run_sc_wsuot_small.py --stage report --device cuda:0
```

后续学习率与细尺度对照通过 `--stage phase3-qc`、`--stage phase3 --case ...`、`--stage phase3-report` 运行，合法组名见 `--help` 和 `PHASE3_CASES`。硬基准需增加 `--hard` 并指定独立的 `--out examples/DR-FWI/data/sc_wsuot_hard`。

### Marmousi-2 原始模型

40 m 和 20 m 实验需要公开 Marmousi-II 模型的三个压缩 SEG-Y 文件，放入 `examples/datasets/marmousi2_source/`。

- `vp_marmousi-ii.segy.gz`
- `vs_marmousi-ii.segy.gz`
- `density_marmousi-ii.segy.gz`

原下载逻辑和来源地址见 `ADFWI/utils/velocityDemo.py` 的 `download_marmousi_model`。本次保存了原服务器文件的 SHA256 到 `examples/datasets/marmousi2_source/checksums.sha256`，取得文件后在该目录执行 `sha256sum -c checksums.sha256`。下载可用性在本次审查中尚未验证。正式 Marmousi 入口会先检查三个文件是否存在。

### 40 m 正式对照与细化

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

### 20 m 高清续接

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

## 代表性结果及解释边界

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

## 来源与许可证

框架来源为 https://github.com/liufeng2317/ADFWI 。原项目使用 MIT 许可证，版权为 Copyright (c) 2024 Liu Feng。原论文、DR-FWI 论文和作者联系方式见下方原始说明。正式论文写作应保留相应引用。

---

# 原项目 README 与作者声明

<!--
 * @Author: LiuFeng(USTC) : 
   * liufeng2317@mail.ustc.edu.cn
   * liufeng1@pjlab.org.cn
 * @Date: 2023-07-03 11:16:43
 * @LastEditors: LiuFeng
 * @LastEditTime: 2024-01-02 13:16:52
 * @FilePath: /ADFWI/README.md
 * @Description: 
 * Copyright (c) 2024 by liufeng2317 email: liufeng1@pjlab.org.cn, All Rights Reserved.
-->

<div align="center">
  <img height="150" src="./docs/Md_img/ADFWI-logo.png" />
</div>
<br/>
<div align="center">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=liufeng2317.liufeng2317&" />
  <img src="https://img.shields.io/github/stars/liufeng2317/ADFWI" />
  <img src="https://img.shields.io/github/forks/liufeng2317/ADFWI" />
</div>
<div align="center">
  <img src="https://img.shields.io/github/license/liufeng2317/ADFWI" />
  <img src="https://img.shields.io/github/repo-size/liufeng2317/ADFWI"/>
  <img src="https://img.shields.io/github/last-commit/liufeng2317/ADFWI"/>
  <img src="https://img.shields.io/badge/lauguage-python-%233572A5"/>
  <img src="https://img.shields.io/badge/lauguage-jupyter-%23F37626"/>
  <img src="https://img.shields.io/badge/lauguage-shell-%2389E051"/>
</div>
<h1 align="center">Automatic Differentiation-Based Full Waveform Inversion</h1>

- [👩‍💻 Introduction](#-introduction)
- [⚡️ Installation](#️-installation)
- [👾 Examples](#-examples)
  - [1. Gradient Comparation between AD \& Central Difference](#1-gradient-comparation-between-ad--central-difference)
  - [2. Iso-acoustic Model Tests](#2-iso-acoustic-model-tests)
  - [3. Iso-elastic \& VTI-elastic Model Tests](#3-iso-elastic--vti-elastic-model-tests)
  - [4. Misfits Tests](#4-misfits-tests)
  - [5. Optimizer Tests](#5-optimizer-tests)
  - [6. Regularization Methods](#6-regularization-methods)
  - [7. Multi-Scale Strategy in FWI](#7-multi-scale-strategy-in-fwi)
  - [8. Deep Reparameterization](#8-deep-reparameterization)
  - [9. Uncertainty Estimation Using Deep Neural Networks (DNNs)](#9-uncertainty-estimation-using-deep-neural-networks-dnns)
  - [10. New Features](#10-new-features)
    - [(1) Source Encoding](#1-source-encoding)
- [📝 Special Features](#-special-features)
- [⚖️ LICENSE](#️-license)
- [🗓️ To-Do List](#️-to-do-list)
- [📬 Contact \& Citation](#-contact--citation)
  - [📩 Contact](#-contact)
  - [📚 ADFWI Related Publications](#-adfwi-related-publications)
    - [ADFWI Paper](#adfwi-paper)
    - [ADFWI Software](#adfwi-software)
    - [Deep Reparameterization for FWI (DR-FWI)](#deep-reparameterization-for-fwi-dr-fwi)

---

:newspaper: **Latest Update (April 2026)**  
A new upgoing multi-agent architecture enables ADFWI to coordinate forward modeling, inversion, and interpretation in FWI, allowing information to flow from low-level simulation agents up to high-level interpretation agents.

:triangular_flag_on_post: **News (June 2025)**  
The DR-FWI paper, *"Deep Reparameterization for Full Waveform Inversion: Architecture Benchmarking, Robust Inversion, and Multiphysics Extension"*, has been published in [Petroleum Science](https://doi.org/10.1016/j.petsci.2025.12.027).

:triangular_flag_on_post: **News (March 2025)**  
The article titled *"Automatic Differentiation-Based Full Waveform Inversion With Flexible Workflows"* has been published in [JGR: Machine Learning & Computation](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JH000542).

:triangular_flag_on_post: **News (February 2025)**  
The detailed document can be found at [http://www.adfwi.cn/](http://www.adfwi.cn/).

---

## 👩‍💻 Introduction
&emsp;&emsp;**ADFWI** is an open-source framework for high-resolution subsurface parameter estimation by minimizing discrepancies between observed and simulated waveform. Utilizing automatic differentiation (AD), ADFWI **simplifies the derivation and implementation of full waveform inversion (FWI)**, enhancing the design and evaluation of methodologies. It supports wave propagation in various media, including isotropic acoustic, isotropic elastic, and both vertical transverse isotropy (VTI) and horizontal transverse isotropy (HTI) medias.

&emsp;&emsp;In addition, **ADFWI** provides a comprehensive collection of **Objective functions**, **regularization techniques**, **optimization algorithms**, and **deep neural networks**. This rich set of tools facilitates researchers in conducting experiments and comparisons, enabling them to explore innovative approaches and refine their methodologies effectively.

![ADFWI](./docs/Md_img/Figure1-AISWIT-Workflow.jpg)
![NNFWI](./docs/Md_img/Figure2_DIP_process.png)

---

## ⚡️ Installation

To install ADFWI, please follow these steps:

1. **Ensure Prerequisites**  
   - **Python 3.8+**: [Python Downloads](https://www.python.org/downloads/).

2. **Create a Virtual Environment (Optional)**
   It is recommended to create a virtual environment using `conda`:
   ```bash
   conda create --name adfwi-env python=3.8
   conda activate adfwi-env
   ```

3. **Install Required Packages**
- Method 1: **Clone the github Repository**
  This method provides the latest version, which may be more suitable for your research:
    ```bash
    git clone https://github.com/liufeng2317/ADFWI.git
    cd ADFWI
    ```
    Then, install the necessary packages:
    ```bash
    pip install -r requirements.txt
    ```
- Method 2: Install via pip
  Alternatively, you can directly install ADFWI from PyPI:
  ```bash
    pip install ADFWI-Torch
  ```
---

## 👾 Examples

Details can be found at the codebook.

### 1. Gradient Comparation between AD & Central Difference
A comparative analysis of gradient calculations obtained through AD and the central difference method.

<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Acoustic (vp)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/gradient_checking/Acoustic-Marmousi2/03_1_compare_gradient.ipynb">Codes</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <!-- <details>
                <summary>Gradient Comparation</summary> -->
                <img src="./examples/gradient_checking/Acoustic-Marmousi2/data/Figure_S1_acoustic_Gradient_Cmp.png" alt="Marmousi2GradientCmp" style="max-width: 120px; height: auto; max-height: 120px;" />
            <!-- </details> -->
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Elastic (vp/vs/rho)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/gradient_checking/Elastic-Marmousi2/03_1_compare_gradient.ipynb">Codes</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Gradient Comparation</summary>
                <img src="./examples/gradient_checking/Elastic-Marmousi2/data/Elastic_vp_grad.png" alt="Marmousi2GradientCmp" style="max-width: 120px; height: auto; max-height: 120px;" />
                <img src="./examples/gradient_checking/Elastic-Marmousi2/data/Elastic_vs_grad.png" alt="Marmousi2GradientCmp" style="max-width: 120px; height: auto; max-height: 120px;" />
                <img src="./examples/gradient_checking/Elastic-Marmousi2/data/Elastic_rho_grad.png" alt="Marmousi2GradientCmp" style="max-width: 120px; height: auto; max-height: 120px;" />
            </details>
        </td>
    </tr>
</table>
</div>

### 2. Iso-acoustic Model Tests

<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Example's Path</th>
        <th style="text-align: center;">Example's Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Marmousi2  (low resulotion)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/01-Marmousi2/02_inversion.ipynb">Example-Marmousi2 (low)</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/01-Marmousi2/data/inversion/inversion_process.gif" alt="Marmousi2" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Marmousi2 (high resulotion)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/06-LargeScaleTest-Marmousi2/02_inversion.ipynb">Example-Marmousi2 (high)</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/06-LargeScaleTest-Marmousi2/data/inversion/inversion_process.gif" alt="Marmousi2" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
        <tr>
        <td style="text-align: center; vertical-align: middle;">Marmousi2 (vp and rho)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/08-Marmousi2-vp-rho/02_inversion.ipynb">Example-vp & rho</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/08-Marmousi2-vp-rho/data/inversion/inversion_process.gif" alt="Anomaly" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">FootHill (low resulotion)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/02-FootHill/02_inversion.ipynb">Example-FootHill (low)</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/02-FootHill/data/inversion/inversion_process.gif" alt="FootHill" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">FootHill (high resulotion)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/07-LargeScaleTest-FootHill/02_inversion.ipynb">Example-FootHill (high)</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/07-LargeScaleTest-FootHill/data/inversion/inversion_process.gif" alt="FootHill" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">SEAM-I</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/03-SEAM-I/02_inversion.ipynb">Example-SEAM-I</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/03-SEAM-I/data/inversion/inversion_process.gif" alt="SEAM-I" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Overthrust-offshore</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/04-Overthrust-offshore/02_inversion.ipynb">Example-Overthrust-offshore</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/04-Overthrust-offshore/data/inversion/inversion_process.gif" alt="Overthrust-offshore" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Anomaly</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;"><a href="./examples/acoustic/01-model-test/05-Anomaly/02_inversion.ipynb">Example-Anomaly</a></td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/01-model-test/05-Anomaly/data/inversion/inversion_process.gif" alt="Anomaly" style="max-width: 300px; height: auto;"/>
            </details>
        </td>
    </tr>
</table>
</div>

****

### 3. Iso-elastic & VTI-elastic Model Tests
<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Iso-elastic Anomaly</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/elastic/Iso-elastic-Anomaly/02_inversion.ipynb">Example-Anomaly</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/elastic/Iso-elastic-Anomaly/data/inversion-Adam/inversion_process.gif" alt="Marmousi2" style="max-height: 600px; width: auto; " />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Iso-elastic Marmousi2-1</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/elastic/Iso-elastic-Marmousi2-shotTop-recTop/02_inversion.ipynb">Shot & Rec on Surface </a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/elastic/Iso-elastic-Marmousi2-shotTop-recTop/data/inversion_tv2/inversion_process.gif" alt="Marmousi2" style="max-height: 600px; width: auto; " />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Iso-elastic Marmousi2-2</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/elastic/Iso-elastic-Marmousi2-shotWater-recWater/02_inversion.ipynb">Shot & Rec Underwater</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/elastic/Iso-elastic-Marmousi2-shotWater-recWater/data/inversion/inversion_process.gif" alt="Marmousi2" style="max-height: 600px; width: auto; " />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">VTI-elastic Anomaly-1</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/elastic/VTI-elastic-Anomaly-eps/02_inversion.py">Inv Epsilon</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/elastic/VTI-elastic-Anomaly-eps/data/inversion/inversion_process.gif" alt="Anomaly" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">VTI-elastic Anomaly-2</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/elastic/VTI-elastic-Anomaly-eps-delta/02_inversion.py">Inv Epsilon & Delta</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/elastic/VTI-elastic-Anomaly-eps-delta/data/inversion/inversion_process.gif" alt="Anomaly" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
</table>
</div>

****

### 4. Misfits Tests

We assess the convexity of different objective functions by simulating seismic records using shifted wavelets. The following table summarizes the results and provides examples for further exploration.

<table>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Convexity</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/00-Ricker-Test/01_misfit_wavelets-shift.ipynb">Example-Ricker Shift</a><br><br>
            <a href="./examples/acoustic/02-misfit-functions-test/00-Ricker-Test/02_misfit_wavelets-shift_and_Amplitude.ipynb">Example-Ricker Shift & vary Amplitude</a><br><br>
            <a href="./examples/acoustic/02-misfit-functions-test/00-Ricker-Test/03_misfit_wavelets-shift_and_f0.ipynb">Example-Ricker Shift & domain Frequency</a><br><br>
            <a href="./examples/acoustic/02-misfit-functions-test/00-Ricker-Test/04_misfit_wavelets-shift_and_Gaussian_noise.ipynb">Example-Ricker Shift & Gaussian noise</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/02-misfit-functions-test/00-Ricker-Test/Figures/misfit_shift.png" alt="Ricker-cmp" style="max-width: 300px; height: auto; " />
        </td>
    </tr>
</table>



It is important to note that we present the performance of various objective functions under **poorer initial models**. When using better initial model conditions, each objective function demonstrates improved performance. Relevant results can be found in [Better Initial Model](./examples/acoustic/02-misfit-functions-test/01-Marmousi2-Test/).


<table style="width: 100%; table-layout: fixed;">
    <tr>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/TestWithDiffMisfit.png" 
                 alt="Optimized_Model" 
                 style="max-height: 150px; width: auto; max-height: 200px;" />
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/MisfitTest_SSIM.png" 
                 alt="Optimized_Model_misfits" 
                 style="max-height: 150px; width: auto; max-height: 200px;" />
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/MisfitTest_MAPE.png" 
                 alt="Optimized_Model_misfits" 
                 style="max-height: 150px; width: auto; max-height: 200px;" />
        </td>
    </tr>
</table>



<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">L1-norm</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_L1.py">Example-L1</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-L1/inversion_process.gif" alt="L1" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">L2-norm</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_L2.py">Example-L2</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-L2/inversion_process.gif" alt="L2" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">T-distribution (StudentT)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_StudentT.py">Example-StudentT</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-StudentT/inversion_process.gif" alt="StudentT" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Envelope</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_Envelope.py">Example-Envelope</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-Envelope/inversion_process.gif" alt="Envelope" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Global Correlation (GC)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_GC.py">Example-GC</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-GC/inversion_process.gif" alt="GC" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Soft Dynamic Time Warping (soft-DTW)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_SoftDTW.py">Example-SoftDTW</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-SoftDTW/inversion_process.gif" alt="SoftDTW" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Wasserstein Distance with Sinkhorn</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_WassersteinSinkhorn.py">Example-Wasserstein</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-Wasserstein_Sinkhorn/inversion_process.gif" alt="Wasserstein" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Hybrid Misfit: Envelope & Global Correlation (WECI)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_WECI.py">Example-WECI</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-WECI/inversion_process.gif" alt="WECI" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
</table>
</div>


The following misfit functions are still in beta version and are undergoing further development and validation. Their performance and reliability will be evaluated in future studies.

<div style="text-align: center;">
<table style="width: 100%;">
    <tr>
        <th style="text-align: center;">Misfit Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Travel Time</td>
        <td style="text-align: center; vertical-align: middle;">🛠️</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_TravelTime.py">Example-TravelTime</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/data/inversion-TravelTime/inversion_process.gif" alt="TravelTime" style="max-width: 300px; height: auto;" />
                <!-- 🖼️ Image under development -->
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Normalized Integration Method (NIM)</td>
        <td style="text-align: center; vertical-align: middle;">🛠️</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/02-misfit-functions-test/02-Marmousi2-Test2/02_inversion_NIM.py">Example-NIM</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <!-- <img src="#" alt="TravelTime" style="max-width: 300px; height: auto;" /> -->
                🖼️ Image under development
            </details>
        </td>
    </tr>
</table>
</div>

***

### 5. Optimizer Tests

The results presented below specifically characterize the impact of using the `L2-norm objective function` in conjunction with the Marmousi2 model. It is important to note that the effects of different optimization algorithms may vary significantly when applied to other objective functions or models. Consequently, the findings should be interpreted within this specific context, and further investigations are recommended to explore the performance of these algorithms across a broader range of scenarios.

<table style="width: 100%; table-layout: fixed;">
    <tr>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/Optimizer_Model.png" 
                 alt="Optimized_Model" 
                 style="height: 100%; width: auto; max-height: 200px;" />
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/Data_and_Model_Misfits.png" 
                 alt="Optimized_Model_misfits" 
                 style="height: 100%; width: auto; max-height: 200px;" />
        </td>
    </tr>
</table>


<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Stochastic Gradient Descent (SGD)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_SGD.py">Example-SGD</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-SGD/inversion_process.gif" alt="SGD" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Average Stochastic Gradient Descent (ASGD)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_ASGD.py">Example-ASGD</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-ASGD/inversion_process.gif" alt="ASGD" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Root Mean Square Propagation (RMSProp)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_RMSProp.py">Example-RMSProp</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-RMSProp/inversion_process.gif" alt="RMSProp" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Adaptive Gradient Algorithm (Adagrad)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_Adagrad.py">Example-Adagrad</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-Adagrad/inversion_process.gif" alt="Adagrad" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Adaptive Moment Estimation (Adam)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_Adam.py">Example-Adam</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-Adam/inversion_process.gif" alt="Adam" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Adam with Weight Decay (AdamW)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_AdamW.py">Example-AdamW</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-AdamW/inversion_process.gif" alt="AdamW" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Nesterov-accelerated Adam (NAdam)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_NAdam.py">Example-NAdam</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-NAdam/inversion_process.gif" alt="NAdam" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Rectified Adam (RAdam)</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_RAdam.py">Example-RAdam</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-RAdam/inversion_process.gif" alt="RAdam" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
</table>
</div>

<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">L-BFGS</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/02_inversion_LBFGS.py">Example-LBFGS</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/03-optimizer-test/01-Marmousi2-Test/data/inversion-LBFGS/inversion_process.gif" alt="L-BFGS" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
</table>
</div>

### 6. Regularization Methods

<table style="width: 100%; table-layout: fixed;">
    <tr>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/data/Regularization_Model.png" 
                 alt="Optimized_Model" 
                 style="height: 100%; height: auto; max-height: 200px;" />
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/data/Regularization_Data_and_Model_misfit.png" 
                 alt="Optimized_Model_misfits" 
                 style="height: 100%; height: auto; max-height: 200px;" />
        </td>
    </tr>
</table>


<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">no-regularization</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/02_inversion_no_regularization.py">no-regular</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/data/inversion-no_regularization/inversion_process.gif" alt="no-regular" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Tikhonov-1st Order</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/02_inversion_Tikhonov-1order.py">Example-Tikhonov1</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/data/inversion-Tikhonov1-order/inversion_process.gif" alt="Tikhonov1" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Tikhonov-2nd Order</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/02_inversion_Tikhonov-2order.py">Example-Tikhonov2</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/data/inversion-Tikhonov2-order/inversion_process.gif" alt="Tikhonov2" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Total Variation-1st Order</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/02_inversion_TV-1order.py">Example-TV1</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/data/inversion-TV1-order/inversion_process.gif" alt="TV1" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Total Variation-2nd Order</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/02_inversion_TV-2order.py">Example-TV2</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/acoustic/04-regularization-techniques-test/01-Marmousi2-Test/data/inversion-TV2-order/inversion_process.gif" alt="TV2" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
</table>
</div>

----

### 7. Multi-Scale Strategy in FWI
Multi-scale strategies play a critical role in FWI as they help to mitigate **non-linearity** issues and enhance convergence, especially for complex models. Multi-scale strategies are currently in development to further improve robustness and efficiency.

<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Iso-elastic Marmousi2</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/multi-scale/Iso-elastic-Marmousi2-multifreq/02_inversion.py">Multi-freq (2Hz,3Hz,5Hz)</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/multi-scale/Iso-elastic-Marmousi2-multifreq/data/inversion/inversion_process.gif" alt="Marmousi2" style="max-height: 600px; width: auto; " />
            </details>
        </td>
    </tr>
</table>
</div>

<div style="text-align: center;">
<table style="width: 100%;">
    <tr>
        <th style="text-align: center;">Multi-Scale Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Multi-Offsets</td>
        <td style="text-align: center; vertical-align: middle;">🛠️</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="#">on-going</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                🖼️ Image under development
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">Multi-scale in Time</td>
        <td style="text-align: center; vertical-align: middle;">🛠️</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="#">on-going</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                🖼️ Image under development
            </details>
        </td>
    </tr>
</table>
</div>

----

### 8. Deep Reparameterization

<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">no-regularization</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/dip/DIP-ADFWI/01_Multi-CNN/02_inversion_no_regularization.py">no-regular</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/dip/DIP-ADFWI/01_Multi-CNN/data/inversion-no_regularization/inversion_process.gif" alt="no-regular" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">2-Layer CNN</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/dip/DIP-ADFWI/01_Multi-CNN/02_inversion_2layer-4-32.py">Example-2LayerCNN</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/dip/DIP-ADFWI/01_Multi-CNN/data/inversion-2layer-4-32/inversion_process.gif" alt="2LayerCNN" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">3-Layer CNN</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/dip/DIP-ADFWI/01_Multi-CNN/02_inversion_3layer-16-32-16.py">Example-3LayerCNN</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/dip/DIP-ADFWI/01_Multi-CNN/data/inversion-3layer-16-32-16/inversion_process.gif" alt="3LayerCNN" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">3-Layer Unet</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/dip/DIP-ADFWI/02_Unet/02_inversion_3layer_64channels.py">Example-3LayerUNet</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/dip/DIP-ADFWI/02_Unet/data/inversion-3layer-64channels/inversion_process.gif" alt="3LayerUNet" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">4-Layer Unet</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/dip/DIP-ADFWI/02_Unet/02_inversion_4layer_64channels.py">Example-4LayerUNet</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <details>
                <summary>Inversion Process</summary>
                <img src="./examples/dip/DIP-ADFWI/02_Unet/data/inversion-4layer-64channels/inversion_process.gif" alt="4LayerUNet" style="max-width: 300px; height: auto;" />
            </details>
        </td>
    </tr>
</table>
</div>

### 9. Uncertainty Estimation Using Deep Neural Networks (DNNs)

We employ DNNs derived from the Deep Image Prior (DIP) test described earlier, to perform uncertainty estimation. The variable `p` represents the dropout ratio applied during both training and inference to evaluate uncertainty.

<div style="text-align: center;">
<table>
    <tr>
        <th style="text-align: center;">Test Name</th>
        <th style="text-align: center;">Status</th>
        <th style="text-align: center;">Path</th>
        <th style="text-align: center;">Figure</th>
    </tr>
    <tr>
        <td style="text-align: center; vertical-align: middle;">2LayerCNN-uncertainty</td>
        <td style="text-align: center; vertical-align: middle;">✅</td>
        <td style="text-align: center; vertical-align: middle;">
            <a href="./examples/dip/DIP-ADFWI/01_Multi-CNN/04_uncertainty_assesment.ipynb">Codes</a>
        </td>
        <td style="text-align: center; vertical-align: middle;">
            <img src="./examples/dip/DIP-ADFWI/01_Multi-CNN/data/inversion-2layer-4-32/Uncertainty_evaluate.png" alt="2LayerCNN-uncertainty" style="max-width: 300px; height: auto;" />
        </td>
    </tr>
</table>
</div>


### 10. New Features

We have introduced more new features

#### (1) Source Encoding

Computational memory consumption and computational efficiency can be greatly reduced by using more seismic sources in a single round of cannon firing. More details can be foudn at jupyter notebook 
* forward modeling: [Forward Modeling](./examples/new_features/source_encoding/01_forward.ipynb)
* inversion: [Source Encoding](./examples/new_features/source_encoding/02_inversion-GC.ipynb)


---

## 📝 Special Features

- **Deep Neural Network Integration**
  - **DNNs Reparameterization**: DNNs reparameterize the Earth model, introducing learnable regularization to improve the inversion process.
  - **Uncertainty estimation using Dropout**: Applied to assess inversion uncertainty by randomly dropping units of neural network.
  - **Multiphysics Joint Inversion (on-going)**: Neural networks are used to fuse data from different physical fields, enabling joint inversion for a more comprehensive and accurate Earth model (**new research is comming soon**).

- **Resource Management**
  - **Mini-batch**: Splitting datasets into mini-batches prevents loading the entire into memory at once.
  - **Checkpointing**: Instead of storing all intermediate results, only a few checkpoints are saved. During backpropagation, missing steps are recomputed, reducing memory usage at the cost of extra computation. ==We emphasise that this approach does not significantly reduce the inversion efficiency while drastically reducing the memory usage.==
  - Multi-Source encoding: a technique in FWI that combines multiple seismic sources into a single simulation to improve computational efficiency. 
  - **boundary saving (on-going)**: methods are being developed to efficiently reduce memory usage by saving only the wavefield boundaries during forward propagation instead of the entire wavefield, allowing for their later use in backpropagation.

- **Acceleration Methods**
  - **matrix operation**: Incorporates shots as extra dimensions into the matrix operation of forward modling, e.g. `[t,wavefiled] -> [shot, t, wavefield]`.
  - **GPU Acceleration**: Multi-GPU version is comming soon.
  - **JIT(Just-in-Time)**: Speeds up code execution by compiling Python code into optimized machine code at runtime, improving performance without modifying the original codebase.
  - **Reconstruction Using Lower-Level Language (C++) (on-going)**

- **Robustness and Portability**
  - Each of the method has proposed a code for testing.

---

## ⚖️ LICENSE

The **Automatic Differentiation-Based Full Waveform Inversion (ADFWI)** framework is licensed under the [MIT License](https://opensource.org/licenses/MIT). This license allows you to:

- **Use**: You can use the software for personal, academic, or commercial purposes.
- **Modify**: You can modify the software to suit your needs.
- **Distribute**: You can distribute the original or modified software to others.
- **Private Use**: You can use the software privately without any restrictions.

---

## 🗓️ To-Do List

- <details>
    <summary><b>Memory Optimization through Boundary and Wavefield Reconstruction</b></summary>
    <b>Objective</b>: Implement a strategy to save boundaries and reconstruct wavefields to reduce memory usage.  

    <b>Explanation</b>: This approach focuses on saving only the wavefield boundaries during forward propagation and reconstructing the wavefields as needed. By doing so, it aims to minimize memory consumption while ensuring the accuracy of wave propagation simulations, particularly in large-scale models.
    
    <b>Related Work</b>: 
    - [1] P. Yang, J. Gao, and B. Wang, *RTM using Effective Boundary Saving: A Staggered Grid GPU Implementation*, Comput. Geosci., vol. 68, pp. 64–72, Jul. 2014. doi: [10.1016/j.cageo.2014.04.004](https://doi.org/10.1016/j.cageo.2014.04.004).
    - [2] Wang, S., Jiang, Y., Song, P., Tan, J., Liu, Z., & He, B., 2023. *Memory Optimization in RNN-Based Full Waveform Inversion Using Boundary Saving Wavefield Reconstruction*, IEEE Trans. Geosci. Remote Sens., 61, 1–12. doi: [10.1109/TGRS.2023.3317529](https://doi.org/10.1109/TGRS.2023.3317529).
    </details>

- <details>
    <summary><b>C++ / C-Based Forward Propagator</b></summary>
    <b>Objective</b>: Develop a forward wave propagation algorithm using C++ or C.  
    
    <b>Explanation</b>: Implementing the forward propagator in lower-level languages like C++ or C will significantly enhance computational performance, particularly for large-scale simulations. The aim is to leverage the improved memory management, faster execution, and more efficient parallel computing capabilities of these languages over Python-based implementations.
  </details>

- <details>
    <summary><b><del>Resource Optimization for Memory Efficiency (2024/12)</del></b></summary>
    <b>Objective</b>: Reduce memory consumption for improved resource utilization.  

    <b>Explanation</b>: The current computational framework may encounter memory bottlenecks, especially when processing large datasets. Optimizing memory usage by identifying redundant storage, streamlining data structures, and using efficient algorithms will help in scaling up the computations while maintaining or even enhancing performance. This task is critical for expanding the capacity of the system to handle larger and more complex datasets.
  </details>

- <details>
    <summary><b><del>Custom Input Data Management System (2025/1)</del></b></summary>
    <b>Objective</b>: Develop a tailored system for managing input data effectively.  
    
    <b>Explanation</b>: A customized data management framework is needed to better organize, preprocess, and handle input data efficiently. This may involve designing workflows for data formatting, conversion, and pre-processing steps, ensuring the consistency and integrity of input data. Such a system will provide flexibility in managing various input types and scales, and it will be crucial for maintaining control over data quality throughout the project lifecycle.
  </details>

- <details>
    <summary><b>Enhanced Gradient Processing</b></summary>
    <b>Objective</b>: Implement advanced techniques for gradient handling.  

    <b>Explanation</b>: Developing a sophisticated gradient processing strategy will improve the inversion results by ensuring that gradients are effectively utilized and interpreted. This may include techniques such as gradient clipping, adaptive learning rates, and noise reduction methods to enhance the stability and convergence of the optimization process, ultimately leading to more accurate inversion outcomes.
  </details>

- <details>
    <summary><b><del>Multi-Scale Inversion Strategies (2024/11)</del></b></summary>
    <b>Objective</b>: Introduce multi-scale approaches for improved inversion accuracy. 

    <b>Explanation</b>: Multi-scale inversion involves processing data at various scales to capture both large-scale trends and small-scale features effectively. Implementing this strategy will enhance the robustness of the inversion process, allowing for better resolution of subsurface structures. Techniques such as hierarchical modeling and wavelet analysis may be considered to achieve this goal, thus improving the overall quality of the inversion results.
  </details>

- <details>
    <summary><b><del>Real Data Testing (2D acoustic land datasets, 2025/1)</del></b></summary>
    <b>Objective</b>: Evaluate the performance and robustness of the developed methodologies using real-world datasets. (we have varified this framework with a 2D land datasets)  
    <b>Explanation</b>: Conducting tests with actual data is crucial for validating the effectiveness of the Status algorithms. This will involve the following steps:
    
    1. <b>Dataset Selection</b>: Identify relevant real-world datasets that reflect the complexities of the target applications. These datasets should include diverse scenarios and noise characteristics typical in field data.

    2. <b>Preprocessing</b>: Apply necessary preprocessing techniques to ensure data quality and consistency. This may include data normalization, filtering, and handling missing or corrupted values.

    3. <b>Implementation</b>: Utilize the developed algorithms on the selected datasets, monitoring their performance metrics such as accuracy, computational efficiency, and convergence behavior.

    4. <b>Comparison</b>: Compare the results obtained from the Status methods against established benchmarks or existing methodologies to assess improvements.

    5. <b>Analysis</b>: Analyze the outcomes to identify strengths and weaknesses, and document any discrepancies or unexpected behaviors. This analysis will help refine the algorithms and inform future iterations.

    6. <b>Reporting</b>: Summarize the findings in a comprehensive report, detailing the testing procedures, results, and any implications for future work.

    This actual data testing phase is essential for ensuring that the developed methodologies not only perform well in controlled environments but also translate effectively to real-world applications. It serves as a critical validation step before broader deployment and adoption.
  </details>

---

## 📬 Contact & Citation

### 📩 Contact
**Principal Developer**  

[Feng Liu](https://liufeng2317.github.io/)  

🏛️ Affiliations:  
- University of Science and Technology of China (Master)  
- Shanghai Jiao Tong University (PhD)  

📧 **Contact Information**:  
- [![Email](https://img.shields.io/badge/Email-liufeng2317@sjtu.edu.cn-blue?style=flat&logo=gmail)](mailto:liufeng2317@sjtu.edu.cn)  
- [![Alt Email](https://img.shields.io/badge/Alt_Email-liufeng2317@mail.ustc.edu.cn-blue?style=flat&logo=gmail)](mailto:liufeng2317@mail.ustc.edu.cn)

---

### 📚 ADFWI Related Publications

#### [ADFWI Paper](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JH000542)
**🗞️ Automatic Differentiation-based Full Waveform Inversion with Flexible Workflows**  
**Published in**: [JGR: Machine Learning & Computation](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JH000542)  
```bibtex
@article{liu2025automatic,
  title={Automatic Differentiation-based Full Waveform Inversion with Flexible Workflows},
  author={Liu, Feng and Li, Haipeng and Zou, Guangyuan and Li, Junlun},
  journal={Journal of Geophysical Research: Machine Learning and Computation},
  volume={2},
  pages={e2024JH000542},
  year={2025},
  doi={10.1029/2024JH000542}
}
```

#### [ADFWI Software](https://zenodo.org/records/14261243)
**🖥️ ADFWI Software**  
**Archived in**: [Zenodo](https://zenodo.org/records/14261243)  
```bibtex
@software{liu2024adfwi,
  author       = {Liu, Feng},
  title        = {liufeng2317/ADFWI: Zenodo},
  year         = {2024},
  publisher    = {Zenodo},
  version      = {v1.1.2},
  doi          = {10.5281/zenodo.14261243}
}
```

#### [Deep Reparameterization for FWI (DR-FWI)](https://doi.org/10.1016/j.petsci.2025.12.027)
**📜 Deep Reparameterization for Full Waveform Inversion**  
**Published in**: [Petroleum Science](https://doi.org/10.1016/j.petsci.2025.12.027)  
```bibtex
@article{liu2025deep,
  title={Deep reparameterization for full waveform inversion: Architecture benchmarking, robust inversion, and multiphysics extension},
  author={Liu, Feng and Li, Yaxing and Su, Rui and Huang, Jianping and Bai, Lei},
  journal={Petroleum Science},
  year={2025},
  doi={10.1016/j.petsci.2025.12.027}
}
```

---

**✨ Citation Tips**  
If you use ADFWI in your research, please consider:  

1️⃣ Dual-citation recommended for both paper and software 

2️⃣ Update preprint citations with final published version when available