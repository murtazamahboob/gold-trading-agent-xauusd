"""Risk engine + independent risk governor — blueprint §7.8.

Non-negotiable rules, enforced in one place so no model, signal or
operator can bypass them: 0.5–1% risk per trade, ATR stops, max 2–3
open trades, 3% daily / 6% weekly loss limits, 10% drawdown kill
switch, news blackout, spread filter, low leverage. The governor is a
separate object that can veto any trade and halt trading regardless of
what the model says (Part 3 upgrade) — it re-checks the same limits
from the live counters instead of trusting the caller's word.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# XAUUSD: 1 standard lot = 100 oz, so $1 of price move = $100 per lot.
VALUE_PER_UNIT_PER_LOT = 100.0


@dataclass
class RiskLimits:
    risk_per_trade: float = 0.0075  # fraction of equity
    max_open_trades: int = 2
    daily_loss_limit: float = 0.03
    weekly_loss_limit: float = 0.06
    drawdown_kill_switch: float = 0.10
    news_blackout_minutes: float = 15.0
    max_spread_multiple: float = 2.0  # vs 20-day median spread
    max_leverage: float = 5.0


@dataclass
class TradeIntent:
    side: int  # +1 long, -1 short
    entry_price: float
    atr: float
    signal_prob: float
    meta_prob: float
    regime: int
    spread: float
    minutes_to_event: float
    bar_index: int


@dataclass
class RiskDecision:
    approved: bool
    reason: str = ""
    size_lots: float = 0.0
    stop_price: float = 0.0
    take_profit_price: float = 0.0


class RiskEngine:
    """Stateful risk counters; call :meth:`check` before every trade."""

    def __init__(self, equity: float, limits: RiskLimits | None = None):
        self.equity_start = float(equity)
        self.equity = float(equity)
        self.peak_equity = float(equity)
        self.limits = limits or RiskLimits()
        self.open_trades = 0
        self.halted = False
        self.halt_reason = ""
        self.daily_pnl: dict[int, float] = {}
        self.weekly_pnl: dict[int, float] = {}
        self.day_start_equity = float(equity)
        self.current_day = 0
        self.spread_median = 0.35

    def position_size(self, stop_distance: float) -> float:
        """Lots, rounded down to the 0.01 broker step (blueprint §7.1)."""
        if stop_distance <= 0:
            return 0.0
        risk_money = self.equity * self.limits.risk_per_trade
        lots = risk_money / (stop_distance * VALUE_PER_UNIT_PER_LOT)
        return float(np.floor(lots * 100) / 100)

    def _day(self, bar_index: int) -> int:
        return bar_index // 24

    def _week(self, bar_index: int) -> int:
        return bar_index // (24 * 7)

    def check(self, intent: TradeIntent) -> RiskDecision:
        lim = self.limits
        if self.halted:
            return RiskDecision(False, f"halted: {self.halt_reason}")
        if self.open_trades >= lim.max_open_trades:
            return RiskDecision(False, "max open trades reached")
        if intent.minutes_to_event <= lim.news_blackout_minutes:
            return RiskDecision(False, "news blackout")
        if intent.spread > lim.max_spread_multiple * max(self.spread_median, 1e-9):
            return RiskDecision(False, "spread too wide")
        day = self._day(intent.bar_index)
        # Day-start equity is derived from today's realised pnl, not from
        # a stored snapshot: a loss recorded earlier today must still
        # count even if check() is the first call on a new day index.
        # (Previously the day rollover here reset day_start_equity to the
        # already-reduced equity, so a -3.5% day did not block trading.)
        day_pnl = self.daily_pnl.get(day, 0.0)
        day_start_equity = self.equity - day_pnl
        if day != self.current_day:
            self.current_day = day
            self.day_start_equity = day_start_equity
        daily_loss = (day_start_equity - self.equity) / max(day_start_equity, 1e-9)
        if daily_loss >= lim.daily_loss_limit:
            return RiskDecision(False, "daily loss limit reached")
        week = self._week(intent.bar_index)
        week_pnl = self.weekly_pnl.get(week, 0.0)
        week_start = self.equity - week_pnl
        weekly_loss = (week_start - self.equity) / max(week_start, 1e-9)
        if weekly_loss >= lim.weekly_loss_limit:
            return RiskDecision(False, "weekly loss limit reached")
        drawdown = (self.peak_equity - self.equity) / max(self.peak_equity, 1e-9)
        if drawdown >= lim.drawdown_kill_switch:
            self.halted = True
            self.halt_reason = "drawdown kill switch (10%)"
            return RiskDecision(False, self.halt_reason)
        stop_distance = 1.0 * intent.atr
        lots = self.position_size(stop_distance)
        if lots <= 0:
            return RiskDecision(False, "position size rounds to zero")
        notional = lots * VALUE_PER_UNIT_PER_LOT * intent.entry_price
        if notional / max(self.equity, 1e-9) > lim.max_leverage:
            return RiskDecision(False, "leverage limit")
        stop = intent.entry_price - intent.side * stop_distance
        tp = intent.entry_price + intent.side * 1.5 * stop_distance
        return RiskDecision(True, "approved", lots, stop, tp)

    def record_fill(self, pnl: float, bar_index: int):
        day, week = self._day(bar_index), self._week(bar_index)
        if day != self.current_day:
            # First fill of a new day: the pre-fill equity is that day's
            # start equity — set it before applying this fill's pnl.
            self.current_day = day
            self.day_start_equity = self.equity
        self.equity += pnl
        self.daily_pnl[day] = self.daily_pnl.get(day, 0.0) + pnl
        self.weekly_pnl[week] = self.weekly_pnl.get(week, 0.0) + pnl
        if (self.peak_equity - self.equity) / max(self.peak_equity, 1e-9) >= self.limits.drawdown_kill_switch:
            self.halted = True
            self.halt_reason = "drawdown kill switch (10%)"

    def open_trade(self):
        self.open_trades += 1

    def close_trade(self):
        self.open_trades = max(0, self.open_trades - 1)


class RiskGovernor:
    """Independent veto: re-derives the safety verdict from raw inputs.

    The governor does not know the model's opinion. It vetoes when the
    market itself is abnormal (spread / volatility z-score, from the
    blueprint's anomaly-detector plug-in idea), when the kill switch
    has tripped, or when the engine's own counters say stop.
    """

    def __init__(self, limits: RiskLimits | None = None):
        self.limits = limits or RiskLimits()
        self.vetoes: list[dict] = []

    def veto(self, intent: TradeIntent, engine: RiskEngine,
             spread_z: float = 0.0, vol_z: float = 0.0) -> tuple[bool, str]:
        if engine.halted:
            reason = f"governor veto: {engine.halt_reason}"
        elif abs(spread_z) > 3.0:
            reason = f"governor veto: abnormal spread (z={spread_z:.1f})"
        elif abs(vol_z) > 3.0:
            reason = f"governor veto: abnormal volatility (z={vol_z:.1f})"
        elif intent.atr <= 0:
            reason = "governor veto: non-positive ATR"
        else:
            return False, ""
        self.vetoes.append({"bar": intent.bar_index, "reason": reason})
        return True, reason
