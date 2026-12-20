# V14 五时段候选论文

[阅读论文（彩色配图）](研究报告-A候选.pdf) · [LaTeX 主文件](研究报告.tex)

正文和三线表采用黑白排版。24 张矢量图采用彩色，多条曲线以线型和标记辅助区分。收益热图与损益柱状图中，蓝色表示正值，赭红色表示负值。

第 1 页为题名、摘要和关键词，第 2 页为主要实证结果，第 3 至 4 页为双栏目录。第 5 至 85 页与彩色长版的小节起始页一致。目录的章节名和小节名可点击。正文页眉左侧的 SX-CH-004 和 V14 分别链接到两页目录。

## 重排

在本目录执行以下 PowerShell 命令。需要 XeLaTeX、ctex、宋体、黑体、Times New Roman 及 Consolas。请保持解压后的相对目录结构。原文表格数据位于相邻的 `../长版/evidence/`，预绘矢量图位于 `figs/`。

```powershell
New-Item -ItemType Directory -Force -Path build | Out-Null
xelatex -halt-on-error -interaction=nonstopmode -output-directory=build 研究报告.tex
xelatex -halt-on-error -interaction=nonstopmode -output-directory=build 研究报告.tex
```

## 图表与研究资料

正文各章见 `chapters/01.tex` 至 `chapters/15.tex`，附录见 `chapters/16.tex`。使用 Python、Matplotlib、NumPy 和支持 ME 月末频率的 pandas 时，可从本目录执行 `python figures.py` 重新绘制 24 张图。脚本读取原研究的派生数据，不运行选策或回测。

压缩包保留项目所需的相对路径。主档净值位于 `runs/a-v14-five-20261217T104830936330Z/curves.csv.gz`。文件校验清单 `SHA256SUMS.txt` 的路径相对于压缩包根目录。回测与跨平台核验见根目录《V14复现说明》。市场快照及来源原文不随论文分发。

本版重算了退出、扰动、迁移、随机检验和 DSR，优先查阅研究报告-A候选.pdf。其他同名旧论文均属历史归档。
