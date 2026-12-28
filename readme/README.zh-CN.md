# PMCF-Net 使用指南

[English](../README.md)

本项目配套论文 *Physics-informed surrogate modeling and end-to-end optimization for multiwavelength metasurface design*。代码实现多光谱超表面的端到端设计，附带论文的五张 PDF 插图和多光谱、稀疏 RGGB 两种器件的最终 FDTD 工程。

## 选择使用方式

| 目的 | 所需文件 | 从哪里开始 |
| --- | --- | --- |
| 阅读论文插图 | [figure](../figure/) | [图 1](../figure/1.pdf) · [图 2](../figure/2.pdf) · [图 3](../figure/3.pdf) · [图 4](../figure/4.pdf) · [图 5](../figure/5.pdf) |
| 检查模型和梯度 | [code](../code/) 和 [preopt](../preopt/) | [安装与自检](#安装与自检) |
| 运行多光谱优化 | 源码、权重、CUDA 和 Lumerical FDTD | [运行仿真与优化](#运行仿真与优化) |
| 查看已有仿真 | 对应器件的 FSP 和 Lumerical FDTD | [下载并打开仿真工程](#下载并打开仿真工程) |

## 安装与自检

在仓库首页选择 **Code → Download ZIP**，解压后在项目根目录打开 PowerShell。也可以直接运行以下命令克隆仓库。

~~~powershell
git clone https://github.com/jiejinde/PMCF-Net.git
Set-Location PMCF-Net
~~~

建议新建独立的 Conda 环境。以下步骤使用 CPU 自检，无需安装 Lumerical，也无需下载仿真文件。

~~~powershell
conda create -n pmcf python=3.8 -y
conda activate pmcf
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r code/requirements.txt
python -B code/main.py check
~~~

该命令加载预训练权重，计算复场及其对几何变量的导数，检查目标函数、像素功率积分和伴随控制流程。原始训练数据无需随项目下载。

## 运行仿真与优化

完整流程使用 Windows、支持 CUDA 的 NVIDIA 显卡和已授权的 Ansys Lumerical FDTD。请确认安装目录包含 `api/python/lumapi.py` 与 `bin/fdtd-engine.exe`。示例沿用上面的环境，将 CPU 版 PyTorch 换为 CUDA 12.4 版。按实际安装位置修改 `LUMERICAL_ROOT`。

~~~powershell
python -m pip install --force-reinstall --no-deps torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
$env:LUMERICAL_ROOT = "C:\Program Files\Lumerical\v241"
$env:PMCF_RUN_DIR = Join-Path (Split-Path -Parent $PWD.Path) "PMCF-Net-runs"
python -B code/main.py check --cuda --solver
~~~

检查通过后，在同一窗口依次执行以下命令。正向求解会保存整器件的近场、焦面场和体积场，建议将工作目录放在有充足空闲空间的磁盘上。

~~~powershell
python -B code/main.py forward
python -B code/main.py optimize
~~~

`forward` 从 `preopt/best.pt` 建立初始器件。`optimize` 在参考结构处计算伴随梯度，用校正后的代理模型更新几何参数，并通过整器件正向 FDTD 验收候选。运行文件保存到仓库外的 `PMCF_RUN_DIR`。查看 `hybrid/run_status.json` 可了解当前阶段，完成后打开 `result/Multispectral_full_FDTD.fsp` 查看本次设计。

- 如需调整外循环预算和每轮的局部更新次数，请运行 `python code/main.py optimize --help`。`--rounds` 表示累计轮数上限。
- 继续中断的优化时，保持工作目录、输入权重和每轮更新次数不变，重新运行 `optimize`。若控制器仍在运行并显示 `NEEDS_ATTENTION`，先查看 `hybrid/attention_required.json`，排除故障后在该目录创建空文件 `RESUME_AFTER_FIX`。
- 若要安全停止，在工作目录的 `hybrid` 子目录中创建空文件 `STOP_AFTER_CURRENT`。待当前阶段退出后，移走该标记即可继续。开启独立实验时请使用新的工作目录。

### 可选的结构预优化

默认流程已提供预优化起点。若要从初始几何参数重新预优化，在新的工作目录下依次执行以下命令。此阶段更新几何变量，网络权重保持冻结。

~~~powershell
python -B code/main.py preopt
python -B code/main.py forward --checkpoint (Join-Path $env:PMCF_RUN_DIR "preopt/best.pt")
python -B code/main.py optimize
~~~

## 下载并打开仿真工程

已有完整 FSP 文件时，在项目根目录执行 `python code/fsp_files.py verify` 即可校验。通过 GitHub 获取时，先在 [Releases](https://github.com/jiejinde/PMCF-Net/releases) 中下载所需器件的全部分卷，放入同一目录并保留文件名。合并仅使用 Python 标准库。

~~~powershell
$parts = Read-Host "输入分卷所在目录"
python code/fsp_files.py join --parts $parts --device multispectral
python code/fsp_files.py join --parts $parts --device rggb
~~~

只下载一个器件时，仅执行对应的合并命令。程序校验文件长度和 SHA-256，通过后将完整工程放入 `report/`。在 Lumerical FDTD 中打开 `Multispectral_full_FDTD.fsp` 或 `RGGB_full_FDTD.fsp` 即可。

## 论文方法与代码位置

从探测器接收到的光功率出发，端到端设计可以把器件目标的梯度传回每个单元的几何变量。这样，超表面的设计同时考虑不同波长的复场响应、单元间耦合和传播过程。

[图 1　端到端设计流程（PDF）](../figure/1.pdf)

| 步骤 | 主要实现 | 作用 |
| --- | --- | --- |
| 几何参数化 | [structure_renderer.py](../code/pmcf/structure_renderer.py) | 用连续变量描述单柱和双柱结构，约束直径、间距和边界留量 |
| 单元复场预测 | [network.py](../code/pmcf/network.py) | 根据几何分布和波长预测复场，利用标量亥姆霍兹方程残差进行修正 |
| 局域耦合与场传播 | [hybrid_surrogate.py](../code/hybrid_surrogate.py)、[hybrid_anchor.py](../code/hybrid_anchor.py) | 校正相邻单元的场响应，结合参考结构的全波场预测焦面功率变化 |
| 多光谱目标 | [common.py](../code/common.py)、[power_budget.py](../code/power_budget.py) | 以整个周期的入射功率归一化各完整像素的接收功率，兼顾谱形、通量、不同目标类别的光谱相似度和响应矩阵的条件性 |
| 伴随梯度校正 | [adjoint.py](../code/adjoint.py)、[adjoint_monochromatic.py](../code/adjoint_monochromatic.py)、[hybrid_local.py](../code/hybrid_local.py) | 逐波长计算伴随灵敏度，在参考结构处对齐全波梯度与代理梯度 |
| 全波验收 | [fdtd.py](../code/fdtd.py)、[hybrid_campaign.py](../code/hybrid_campaign.py) | 通过整器件正向仿真评价候选结构并确定下一轮参考结构 |

`preopt/` 中的 `pmcf_net.pth` 和 `phase_head.pth` 分别为复场网络和相位校准头的权重。`coefficients.pt` 保存单元校准系数。`seed.pt` 和 `best.pt` 分别用于可选预优化和默认正向仿真。
