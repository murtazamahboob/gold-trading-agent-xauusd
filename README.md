# Gold Trading Agent — XAUUSD

**Research-grade gold (XAUUSD) trading agent: triple-barrier labels, a gradient-boosted signal model, a regime detector, a meta-model, strict risk rules with an independent governor, and walk-forward validation with an honest report card.**

**Paper trading only. Not financial advice. No live money, no broker connection, no real orders — the broker adapter is paper-only by design and `enable_live_mode()` refuses outright.** All bundled results are on seeded synthetic data unless you load real history with `--csv`; re-run on real history before trusting any number here.

## Results (measured, not claimed)

| Metric | Measured |
|---|---|
| Test suite | **47/47 tests pass**, verified in a fresh venv (21 Nov 2026) |
| Demo (train 70% / test 30%, 8,000 synthetic hourly bars) | 273 trades, win rate **0.553**, profit factor **1.484**, expectancy **0.287R**, total return **+76.30%**, max drawdown **12.56%**, Sharpe **4.239**, final equity **$17,629.61** from $10,000 |
| Walk-forward, pooled out-of-sample (6 windows) | 217 trades, win rate **0.539**, profit factor **2.155**, expectancy **0.445R**, total return **+104.29%**, max drawdown **10.54%**, Sharpe **2.431**, final equity **$20,429.11** |
| Signal accuracy (walk-forward) | **0.546** — inside the realistic 50–58% band; the leakage audit passes (threshold 0.70) |
| Cost stress (1.5× costs) | 270 trades, profit factor **1.418**, total return **+65.47%**, max drawdown 14.22% |
| Monte Carlo (2,000 trade-order shuffles) | median max drawdown **5.19%**, p95 **8.61%**, worst **15.45%**, probability of a 10% ruin **1.8%** |

### The honest part — read this before the pooled numbers

The pooled walk-forward return looks strong, but the per-window picture does not:

- Only **3 of 6 walk-forward windows were profitable** (target: at least 70%). One window went 0-for-16 (win rate 0.000, profit factor 0.0); another returned −10.54%.
- **Parameter stability: FAIL.** Varying the signal threshold ±20% gives profit factors of 1.239 and **0.0** — the system is sensitive to that threshold.
- The shadow league still promotes the GBM + meta-model champion (profit factor 1.484) over the EMA-trend rule (1.184) and RSI mean-reversion (0.401) on the same out-of-sample block — but a champion that fails stability is a candidate for more work, not a finished system.

This is the blueprint's own standard: judge by profit factor, Sharpe and drawdown, never by accuracy alone — and never claim high accuracy. The report card (`goldtrader report`, written to `outputs/report.md`) prints every window, the stress test, the stability check and the leakage audit with no cherry-picking.

```bash
python examples/demo.py
# Gold Trading Agent — demo (synthetic XAUUSD, paper only)
# bars: 8000  train rows: 5425  test rows: 2325
# trades: 273  win rate: 0.553  profit factor: 1.484  expectancy: 0.287R
# total return: 76.30%  max drawdown: 12.56%  Sharpe: 4.239  final equity: $17629.61
# risk governor vetoes: 5  engine halted: False
```

## Install & use

```bash
pip install -e .
goldtrader demo          # train on 70%, backtest the last 30% (paper only)
goldtrader backtest      # base costs vs 1.5x cost stress
goldtrader walkforward   # 6 walk-forward windows, writes outputs/walkforward.json
goldtrader report        # full honest report card, writes outputs/report.md
goldtrader replay --bar 6000 --bars-count 24   # bar-by-bar replay of one day
goldtrader paper         # simulated paper session; live mode is refused
goldtrader demo --csv path/to/history.csv      # real OHLCV instead of synthetic data
```

Pure NumPy + stdlib — no LightGBM, no scikit-learn, no PyTorch, no GPU, no network. Python 3.10+.

## How it works

| Stage | Module | What it does |
|---|---|---|
| Data | `data.py` | Seeded synthetic XAUUSD bars (trend / range / crash / rally regimes) or real history via `--csv`; quality checks (duplicates, gaps, bad ticks) |
| Features | `features.py` | 46 features — EMA slopes/distances, ADX, RSI, MACD, stochastics, ATR, Bollinger, prev-day/week highs/lows, VWAP, multi-horizon returns/volatility, time, DXY correlation/beta, yield change, event timers, spread, tick volume, sentiment, VIX. Every row is shifted one bar so no row can see its own bar's close |
| Labels | `labels.py` | Triple-barrier labels: TP +1.5 ATR, SL −1.0 ATR, 24-bar horizon; both barriers in one bar counts as a stop (conservative) |
| Signal model | `gbm.py` | Gradient-boosted trees from scratch (depth 3, lr 0.05, 200 trees), one model over (features, side) pairs |
| Regime | `regime.py` | 3-state Gaussian HMM from scratch (range / trend / high-volatility), fitted on train rows only |
| Meta-model | `meta.py` | Logistic regression over signal probability + regime + context; approves only above its threshold |
| Risk | `risk.py` | 0.75% risk per trade, ATR stops, max 2 open trades, 3% daily / 6% weekly loss limits, 10% drawdown kill switch, news blackout, spread filter, max 5× leverage |
| Risk governor | `risk.py` | Independent veto — re-checks the engine's counters and vetoes on abnormal spread/volatility (z > 3) or a tripped kill switch |
| Validation | `validation.py` | Purged splits, walk-forward windows, deflated Sharpe, Monte Carlo drawdown, parameter stability |
| Execution | `execution.py` | Paper-only broker, Telegram alerts (no token needed for the demo path), PSI/KS drift reports, per-trade explainer, shadow league, leakage audit, honest report card |
| Pipeline | `pipeline.py` | One training recipe shared by demo, walk-forward and the CLI |

## Tests

```bash
pytest -q
# 47 passed
```

The suite covers feature shift / leakage, triple-barrier edge cases (take-profit, stop-loss, timeout, both-touched-is-stop), position sizing, every risk limit (including the daily-loss limit — a −3.5% day blocks the next trade), the drawdown kill switch, governor vetoes, the backtester, purged splits, walk-forward windows, deflated Sharpe, Monte Carlo drawdown, the paper-only broker, drift detection and the shadow league.

Caught and fixed during this build: (1) the daily-loss limit could be bypassed — a day rollover inside `check()` reset the day-start equity to the already-reduced equity, so a −3.5% day did not block trading; day-start equity is now derived from the day's realised pnl; (2) two test expectations were inconsistent with the code's own conventions — the triple-barrier take-profit test expected bar 3 when bar 2's high already touches TP exactly (inclusive, like the stop-loss test), and the feature-shift test asserted the first row is all zeros when it legitimately carries 249 bars of warm-up history — both now assert the real invariant (changing a bar's own close leaves its feature row unchanged).

## What this does not claim

- No accuracy above the realistic 50–58% band is claimed; signal accuracy is 0.546.
- No live money is involved; there is no code path that can place a real order.
- Results are on synthetic data unless a real CSV was loaded; re-run on real history before trusting any number here.
- Walk-forward stability is **not** established: 3/6 windows profitable, parameter stability fails. Treat this as a research system, not a trading strategy.
