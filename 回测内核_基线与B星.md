# 回测内核 · 基线集合与逐月 B*（任务 4）

2026-12-16。`baselines.py` 实现测评标准 §5.1/§5.2 的强制基线中可独立确定的部分、风险平价求解器与 B* 选择工具；测试 `test_baselines.py`。全套 69 项 unittest 通过。

## 已实现基线（共用同一账户、撮合、费用、风控）

| id（`BASELINE_ORDER` 固定序） | 状态 | 信号/目标权重 |
|---|---|---|
| `original_T / original_R / original_X / original_C` | 待任务 5 接入策略原版实现 | 原版规则输出目标权重 |
| `family_equal` | 待任务 5 | 各家族（等权，按家族而非参数变体计数） |
| `risk_parity` | ✅ | 主池 8 资产（SPY IEF TIP LQD GLD PDBC BTCUSDT ETHUSDT）**每月首个 UTC 日**重算：最近 60 自然日收益（`risk.return_matrix`）× 年化 ×365 → 向对角收缩 20% → 正权重等风险贡献解；月内沿用当月权重（非月内漂移重算，由风控层 2% 漂移带/超限处理） |
| `buy_hold` | ✅ | 8 个主池资产各 1/8 等名义目标，从第一天起持有（仍受同一风控层 30%/100%/永续子账户/波动 8% 规则与漂移带约束） |
| `train_winner` | 待任务 5 | 同研究预算训练期赢家 |
| `no_trade` | ✅ | 常数 `K0` 权益（净收益 0、Sharpe NA、比较分值 0） |

固定平局序：`original_T → original_R → original_X → original_C → family_equal → risk_parity → buy_hold → train_winner → no_trade`（同分取靠前者）。

### 风险平价求解器（冻结参数）

- 目标：`min 0.5·wᵀΣw − Σ (1/n)·ln wᵢ, wᵢ>0`（等价于等风险贡献 `wᵢ(Σw)ᵢ` 全相等）。
- 算法：循环坐标下降，单坐标闭式正根 `wᵢ = (−c + √(c² + 4σᵢᵢ/n)) / (2σᵢᵢ)`，`tol=1e-12`、`max_iter=10000`，输出归一化和为 1。
- **回退规则**：任一对角方差 ≤0、非有限、矩阵无效、不收敛（`None`），或 60 日收益矩阵缺失（数据不足）→ 等权 `1/len(symbols)`。数据不足时风控层波动预测也会返回 `None` 并把目标清零（禁止增险）。

### 披露的占位假设

`PAY` 仅 SPY/XLE 有存档（数据组装备忘）；`baselines.replay_baseline` 对其余 ETF 显式传 `default_pay_lag = 7` 天（`PAY_LAG_ASSUMPTION`），仅在 `PAY` 缺失时生效，不覆盖已核实值；这是待任务 9 一手证据替换的占位。

## B* 选择工具

- `window_rows(month)`：返回 24 个月窗口起点、后 6 个月验证起点、评分月起点三个 UTC 日行号（日钟全天覆盖校验，非法月份报错）。
- `segment_sharpe(equity, begin, end)`：取 `[begin, end)` 内日净收益的 `metrics.annualized_sharpe`（√365、ddof=1）；样本 <2 或零波动 → NA。
- `choose_baseline(scores)`：`no_trade` 固定按 0 参与；其他 `None/NaN` 剔除；取最高分，同分按 `BASELINE_ORDER` 靠前者；全部剔除返回 `None, {}`。
- `bstar_scores(market, month, names=("risk_parity","buy_hold","no_trade"))`：对每个基线在 `[month−24m, month)` 用同一 K0/风控回放，取最后 6 个月的阶段 Sharpe，再调 `choose_baseline`。单月 2 基线实测约 2 秒；冒烟：2024-06 评分月 validation Sharpe risk_parity ≈ −0.296、buy_hold ≈ −0.296、no_trade 0.0 → 选 `no_trade`（仅为管线冒烟，非最终结果）。
- 策略类基线接入后，`BASELINE_ORDER`、`window_rows`、`choose_baseline` 直接复用构成完整强制集合（排除随机对照）。

## 本轮修复

`Portfolio.__init__` 用 `start_row` **之前** 的有效收盘价/标记价预填 `etf.last_price` 与 `perp.mark`，使首个决策日就能按前收对 ETF  sizing 与估值（此前首日 ETF 因缺 `last_price` 被跳过）；只读 `rows < start_row`，无前视。

## 校验（`test_baselines.py`，6 项）

- ERC 求解：对角协方差给出逆波动权重 `[1/7,2/7,4/7]`；随机 SPD 协方差等风险贡献相对偏差 <1e-6、和为 1；坏输入返回 `None`。
- 市场风险平价权重：与手工 60 日协方差+20% 收缩+求解器逐位一致、等 RC；跨月权重变化；2021-01 数据不足回退等权。
- `buy_hold` 回放 45 天：首日 `weights_in` 全 1/8；最终权重满足 30%/100%/永续子账户约束；ETF 与永续均成交。
- `risk_parity` 回放 2023-12-01..2024-01-02：12 月内权重不变，2024-01-01（休市日仍按月初更新决策，订单等下一交易时段）权重切换为 1 月解。
- `no_trade` 常数权益、Sharpe NA；`choose_baseline` 平局顺序、No Trade 记 0、无效值剔除。
- `window_rows` 边界与非法月份报错；`segment_sharpe` 与手工日收益年化 Sharpe 一致。

## 尚未覆盖

- 策略驱动基线（原版 T/R/X/C、家族等权、训练期赢家）→ 任务 5。
- 随机同换手对照 → 任务 6；36 个月完整 B* 曲线与统计门槛 → 任务 5/7。
