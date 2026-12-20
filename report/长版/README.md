# 原版 V14 跨资产策略筛选与动态组合研究

[阅读 85 页研究报告](研究报告.pdf) · [可编辑主文件](研究报告.tex) · [补充分析登记](补充分析登记.md)

研究范围为 2023 年 12 月至 2026 年 11 月的历史模拟。当前为研究候选，待正式评审、独立复现与前瞻。报告保留原始候选及未通过的对照。研究者已接触历史结果。

## 按问题阅读

| 想了解的问题 | 页码 | 可查的结果文件 |
|---|---|---|
| 历史表现与主要限制 | 2、65–66 | [情景总表](evidence/scenarios.csv) |
| 为何采用这 20 个配置 | 12–17 | [单配置与补测](补测/metrics.csv) |
| 因子研究怎样影响交易 | 18–24、69–74 | [208 项诊断](evidence/overview.csv)、[412 项叠加](evidence/screen.csv) |
| 家族预算为什么不同于实际成交 | 25–34、76–77 | [月度配置](evidence/selection.csv)、[账户日表](evidence/daily_check.csv) |
| 回撤、逐年与多空损益 | 35–40、78–80 | [年度收益](evidence/years.csv)、[月收益](evidence/monthly.csv)、[永续归因](evidence/sides.csv) |
| 强基线与核心消融 | 41–49 | [配对检验](evidence/paired.csv) |
| 搜索修正、台账与随机试验 | 50–53、75 | [台账](evidence/trial_index.csv)、[路径索引](evidence/history_index.csv)、[DSR](evidence/dsr.json)、[随机对照](evidence/random.csv) |
| 起点、参数、成本与容量如何影响结果 | 54–60、82–83 | [补测净值](补测/nav.csv.gz)、[参数扰动](evidence/perturbations.csv)、[成本](evidence/cost.csv) |
| 如何接手与独立复核 | 61–64、81、84–85 | [候选配置副本](evidence/config.json)、[迁移结果](evidence/migration.csv) |

## 重排 PDF

在本目录执行。需要 XeLaTeX、ctex、Microsoft YaHei、Arial 和 Consolas。图表和表格已经随附，重排不运行策略。编译两次以更新目录和页码。

```powershell
New-Item -ItemType Directory -Force -Path build | Out-Null
xelatex -halt-on-error -interaction=nonstopmode -output-directory=build 研究报告.tex
xelatex -halt-on-error -interaction=nonstopmode -output-directory=build 研究报告.tex
```

主文件定义封面、摘要、导航与版式。正文放在 `chapters/01.tex` 至 `chapters/15.tex`，附录位于 `chapters/16.tex`。表格和图形分别从 `evidence` 和 `figs` 读取。

## 在原项目中核对研究结果

以下命令在项目根目录运行。本机采用项目已有的 Python 虚拟环境和行情快照。独立压缩包不包含整个项目、原始市场快照、运行镜像或账户凭据。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B report/reproduce.py verify runs/a-v14-20261216T203013499463Z
& $py -B report/reproduce.py verify runs/a-v14-20261216T203013499463Z/history
& $py -B report/reproduce.py verify report/修订版/weights
& $py -B report/reproduce.py verify report/长版/补测
& $py -B report/reproduce.py tests
```

四份清单分别列出 62、19、9 和 47 个校验项，部分引用共同依赖。校验通过只表示内容与当前清单一致。历史路径依赖原项目归档，不能由摘要表恢复全部人工选择。

- `diagnostics.py` 从现有行情重放补测。为避免覆盖，输出目录必须是新目录。下例把重放与本次归档分开。
- `evidence.py` 读取本次固定补测、主档、第二次本机运行、修订版权重对照、原始因子表及早期随机与迁移结果，重新生成派生表格及矢量图。运行会刷新本目录下的派生文件，正文中的解释和手写数字需要另行核对。
- 原始优先版本由项目 `A-priority.json` 指定。重排报告与新增补测均未改变该文件。

```powershell
$run = 'runs/report-check-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
& $py -B report/长版/diagnostics.py $run
& $py -B report/reproduce.py verify $run
& $py -B report/长版/evidence.py
```

## 复核包的额外材料

压缩包内的 `主档摘录` 提供主档派生净值、日差值、强基线选择和历史收益矩阵。可直接比较 `curves.csv.gz` 的 joint 列与 `补测/nav.csv.gz` 的 phase0 列。历史收益矩阵与 `evidence/history_index.csv` 对应。原环境的哈希清单按项目根目录解析，包内独立的 `SHA256SUMS.txt` 按解压目录解析。

正式要求见[挑战题面](https://github.com/SingularityX-Evolution/.github/blob/main/profile/challenge-board/tasks/SX-CH-004-public-alpha-selection.md)和[V2.0 测评标准](https://github.com/SingularityX-Evolution/.github/blob/main/profile/challenge-board/tasks/SX-CH-004-evaluation-standard.md)。
