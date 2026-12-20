# 研究报告修订版

从 [研究报告](研究报告.pdf) 首页的阅读路径可直达各页。主报告不使用内部版本名，研究对象为项目根目录 A-priority.json 指定的原版 V14，不含 EWMA 增强。旧版原稿和技术说明仍在上级目录。

## 如何核对

- 第 2 至 7 页的净值、费用和状态取自主档 runs/a-v14-20261216T203013499463Z。monthly.csv 为小数形式的月净收益，state_daily.csv 为各状态的日均收益。图表脚本只读取历史结果，不训练或选择策略。
- 第 10 页采用 runs/v4-20261216T145231Z-acb063ed/factors/increment.csv。早期筛查未支持正式晋级，后续人工选择已披露。
- 第 11 页区分 v14-results/trials.csv 的 75 行与历史矩阵的 834 条非常数曲线。原档 history/returns.csv.gz 中主收益对应 review/joint。调用 task7_analysis.dsr_stats，先对全部列计算，再按 history/catalog.csv 中 canonical 首次出现的列名归并计算。完整性声明以现存记录可核验范围为限。
- 第 14 页对两个已指定参数做独立纠错，原档中的 equal=0.32 和 equal=0.48 仍是旧结果。策略函数读取模块常量 EQUAL，原复核脚本只改变参数 equal。check_weights.py 在独立进程临时同步两者并恢复原值，原脚本、策略和原始账本均未改动。B* 不依赖家族混合比例，脚本检查了两组原始基线与主基线逐日相等。新结果保存在 weights/。这两项没有用于改选主策略或替换旧的 DSR 矩阵。
- 第 16 页复现入口依赖原项目及其本地行情。原先 v14/reproduce.py 未调用 main，且把仓库相对路径拼到了运行目录下。本次只修复该入口和路径。主档校验返回 62 项相符，历史目录 19 项相符，权重复核 9 项相符。单独构造的错误哈希返回非零退出码。

## 编译和复核

随附 PDF 矢量图可直接使用，无需数据即可编译正文。需要 XeLaTeX、ctex、微软雅黑、Arial 与 Consolas。请在本目录连续执行两遍以下命令。

```powershell
xelatex -halt-on-error -interaction=nonstopmode 研究报告.tex
```

在原仓库根目录，使用当前 Python 研究环境执行下列命令。权重复核输出目录必须尚未存在。

```powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
& $py -B report/修订版/charts.py
& $py -B report/修订版/check_weights.py runs/check-weights-repeat
& $py -B report/reproduce.py verify report/修订版/weights
& $py -B report/reproduce.py verify runs/a-v14-20261216T203013499463Z
& $py -B report/reproduce.py verify runs/a-v14-20261216T203013499463Z/history
& $py -B report/reproduce.py tests
```

随附压缩包用于阅读、改稿和检查补测结果，未包含完整仓库或行情缓存。正式登记、授权与独立评测需要另外完成。
