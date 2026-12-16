# 在 GitHub 发布 PMCF-Net

本地的 `report/` 保留两份完整工程。Git 提交包含代码、权重、说明和插图。仿真文件通过 **GitHub Releases** 提供，使用者可以按器件下载。

## 1. 核对提交内容

在项目根目录打开 PowerShell。若尚未初始化 Git，可执行以下命令。

~~~powershell
git init -b main
git add .gitignore .gitattributes README.md code preopt figure readme
git diff --cached --stat
git status --short
~~~

确认五份权重和五张 SVG 已暂存，提交列表中没有 FSP、分卷、缓存或训练日志。按常规方式将该提交推送到你创建的 GitHub 仓库。

## 2. 准备发布附件

~~~powershell
python code/fsp_files.py split
~~~

脚本先核验原始文件，按器件在仓库同级的 `PMCF-Net-assets` 目录生成分卷。生成全套附件需要约 10 GB 额外磁盘空间。已有同名分卷时，使用 `--parts` 指定新的空目录。请保留本地 `report/` 中的原件。

## 3. 发布与复核

打开 GitHub 仓库，选择 **Releases → Draft a new release**，选择对应的代码提交并创建标签。将下表中的分卷作为附件上传，无需上传整个工程目录。

| 工程 | 附件名 | 数量 |
| --- | --- | --- |
| 多光谱 | `Multispectral_full_FDTD.fsp.part01` 至 `.part04` | 4 |
| 稀疏 RGGB | `RGGB_full_FDTD.fsp.part01` 至 `.part03` | 3 |

发布前检查附件是否齐全。可在新解压的代码副本中按 [下载说明](README.zh-CN.md#下载并打开仿真工程) 合并并校验。程序遇到已存在的 FSP 会先核对文件，不会覆盖原件。

GitHub 对[普通 Git 文件](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)和 [Release 附件](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)分别设有大小限制。发布新的仿真版本时，请同步更新 `code/fsp_files.py` 中对应文件的字节数和 SHA-256，再为新版本生成分卷。
