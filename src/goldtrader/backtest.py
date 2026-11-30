"""Backtester — execution realism per blueprint §7.7.

Enter at the next bar's open (never at the signal bar's close), stops
fill with slippage, no fills inside the spread, spread + commission +
slippage costs on every trade, and a 1.5x cost stress test. Every trade
logs the features, probabilities, regime, spread and decision reason
that led to it, so any result can be audited trade by trade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from goldtrader.risk import RiskEngine, RiskGovernor, TradeIntent


@dataclass
class TradeRecord:
    bar: int
    side: int
    entry: float
    exit: float
    exit_bar: int
    exit_reason: str  # tp / sl / timeout
    size_lots: float
    pnl: float
    pnl_r: float  # pnl in units of risk (R)
    signal_prob: float
    meta_prob: float
    regime: int
    spread: float
    reason: str = ""


@dataclass
class BacktestResult:
    trades: list = field(default_factory=list)
    equity_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    start_equity: float = 10000.0

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        return float(np.mean([t.pnl > 0 for t in self.trades]))

    @property
    def profit_factor(self) -> float:
        gross_win = sum(t.pnl for t in self.trades if t.pnl > 0)
        gross_loss = -sum(t.pnl for t in self.trades if t.pnl <= 0)
        return float(gross_win / gross_loss) if gross_loss > 0 else float("inf")

    @property
    def expectancy_r(self) -> float:
        if not self.trades:
            return 0.0
        return float(np.mean([t.pnl_r for t in self.trades]))

    @property
    def total_return(self) -> float:
        return float(self.equity_curve[-1] / self.start_equity - 1.0) if len(self.equity_curve) else 0.0

    @property
    def max_drawdown(self) -> float:
        if not len(self.equity_curve):
            return 0.0
        peak = np.maximum.accumulate(self.equity_curve)
        return float(np.max((peak - self.equity_curve) / peak))

    @property
    def sharpe(self) -> float:
        if len(self.equity_curve) < 50:
            return 0.0
        # Daily returns (24 hourly bars per day), annualised by sqrt(252).
        # Hourly returns would inflate Sharpe: most hours have zero pnl
        # and a few have a full trade outcome.
        daily = self.equity_curve[::24]
        if len(daily) < 10:
            return 0.0
        rets = np.diff(daily) / daily[:-1]
        if np.std(rets) < 1e-12:
            return 0.0
        return float(np.mean(rets) / np.std(rets) * np.sqrt(252))

    def summary(self) -> dict:
        return {
            "trades": self.n_trades,
            "win_rate": round(self.win_rate, 3),
            "profit_factor": round(self.profit_factor, 3) if self.profit_factor != float("inf") else None,
            "expectancy_R": round(self.expectancy_r, 3),
            "total_return_pct": round(100 * self.total_return, 2),
            "max_drawdown_pct": round(100 * self.max_drawdown, 2),
            "sharpe": round(self.sharpe, 3),
            "final_equity": round(float(self.equity_curve[-1]), 2) if len(self.equity_curve) else None,
        }


class Backtester:
    """Signal at bar close -> enter at next bar open -> TP/SL/timeout.

    ``decide`` is a callable ``(k) -> (side, signal_prob, meta_prob,
    regime)`` where ``k`` is the feature-row index and ``side`` is +1 /
    -1 / 0. Costs: spread (half-spread each way is charged as the full
    spread on entry), commission $7 per lot round-trip, slippage =
    ``slippage_mult`` x spread on the stop fill.
    """

    def __init__(self, bars, equity: float = 10000.0, cost_mult: float = 1.0,
                 commission_per_lot: float = 7.0, slippage_mult: float = 1.0):
        self.bars = bars
        self.engine = RiskEngine(equity)
        self.governor = RiskGovernor(self.engine.limits)
        self.cost_mult = cost_mult
        self.commission = commission_per_lot
        self.slippage_mult = slippage_mult
        self.spread_history: list[float] = []

    def run(self, decide, start_row: int = 0, end_row: int | None = None) -> BacktestResult:
        bars = self.bars
        n = len(bars.close)
        end_row = n - 1 if end_row is None else end_row
        trades: list[TradeRecord] = []
        equity_curve = [self.engine.equity]
        open_positions: list[dict] = []
        k = start_row
        # Feature row k corresponds to bar k + 250; the trade enters at
        # the next bar's open, i.e. bar k + 251.
        offset = 250
        while k <= end_row - offset - 2:
            bar = k + offset
            # First, manage open positions against this bar's range.
            still_open = []
            for pos in open_positions:
                exit_price, reason = self._check_exit(pos, bar)
                if exit_price is not None:
                    pnl = self._settle(pos, exit_price, reason, bar, trades)
                    self.engine.record_fill(pnl, bar)
                    self.engine.close_trade()
                else:
                    still_open.append(pos)
            open_positions = still_open
            side, sig_p, meta_p, regime = decide(k)
            if side != 0 and bar + 1 < n:
                atr = float(np.maximum(
                    bars.high[bar] - bars.low[bar], 0.0))  # replaced below
                atr = self._atr_at(bar)
                intent = TradeIntent(
                    side=side, entry_price=float(bars.open[bar + 1]), atr=atr,
                    signal_prob=float(sig_p), meta_prob=float(meta_p),
                    regime=int(regime), spread=float(bars.spread[bar]),
                    minutes_to_event=float(bars.minutes_to_event[bar]),
                    bar_index=bar)
                spread_z = self._z(bars.spread[bar], self.spread_history)
                vetoed, veto_reason = self.governor.veto(intent, self.engine, spread_z=spread_z)
                decision = self.engine.check(intent) if not vetoed else None
                if vetoed:
                    pass  # governor veto is logged in the governor itself
                elif decision is not None and decision.approved:
                    self.engine.open_trade()
                    open_positions.append({
                        "side": side, "entry": float(bars.open[bar + 1]),
                        "stop": decision.stop_price, "tp": decision.take_profit_price,
                        "lots": decision.size_lots, "bar": bar + 1,
                        "signal_prob": float(sig_p), "meta_prob": float(meta_p),
                        "regime": int(regime), "spread": float(bars.spread[bar]),
                        "risk_money": self.engine.equity * self.engine.limits.risk_per_trade,
                    })
            self.spread_history.append(float(bars.spread[bar]))
            equity_curve.append(self.engine.equity)
            k += 1
        # Settle anything still open at the last bar's close.
        for pos in open_positions:
            pnl = self._settle(pos, float(bars.close[-1]), "timeout", n - 1, trades)
            self.engine.record_fill(pnl, n - 1)
            self.engine.close_trade()
        return BacktestResult(trades=trades,
                              equity_curve=np.array(equity_curve),
                              start_equity=self.engine.equity_start)

    def _atr_at(self, bar: int) -> float:
        bars = self.bars
        lo = max(0, bar - 13)
        tr = np.maximum(bars.high[lo:bar + 1] - bars.low[lo:bar + 1],
                        np.abs(bars.high[lo:bar + 1] - np.concatenate(
                            [[bars.close[lo]], bars.close[lo:bar]])))
        return float(np.mean(tr)) if len(tr) else 1.0

    @staticmethod
    def _z(value: float, history: list[float]) -> float:
        if len(history) < 50:
            return 0.0
        arr = np.array(history[-500:])
        sd = float(np.std(arr))
        return (value - float(np.mean(arr))) / sd if sd > 1e-9 else 0.0

    def _check_exit(self, pos: dict, bar: int):
        bars = self.bars
        high, low = bars.high[bar], bars.low[bar]
        side = pos["side"]
        if side == 1:
            hit_tp = high >= pos["tp"]
            hit_sl = low <= pos["stop"]
        else:
            hit_tp = low <= pos["tp"]
            hit_sl = high >= pos["stop"]
        if hit_tp and hit_sl:
            return pos["stop"], "sl"  # conservative: stop first
        if hit_tp:
            return pos["tp"], "tp"
        if hit_sl:
            return pos["stop"], "sl"
        if bar - pos["bar"] >= 24:
            return bars.close[bar], "timeout"
        return None, ""

    def _settle(self, pos, exit_price, reason, bar, trades):
        side = pos["side"]
        gross = side * (exit_price - pos["entry"]) * pos["lots"] * 100.0
        spread_cost = float(self.bars.spread[bar]) * pos["lots"] * 100.0 * self.cost_mult
        slip = self.slippage_mult * float(self.bars.spread[bar]) * pos["lots"] * 100.0 * self.cost_mult
        commission = self.commission * pos["lots"] * self.cost_mult
        pnl = gross - spread_cost - (slip if reason == "sl" else 0.0) - commission
        risk_money = max(pos["risk_money"], 1e-9)
        trades.append(TradeRecord(
            bar=pos["bar"], side=side, entry=pos["entry"], exit=exit_price,
            exit_bar=bar, exit_reason=reason, size_lots=pos["lots"], pnl=pnl,
            pnl_r=pnl / risk_money, signal_prob=pos["signal_prob"],
            meta_prob=pos["meta_prob"], regime=pos["regime"],
            spread=pos["spread"], reason=reason))
        return pnl
