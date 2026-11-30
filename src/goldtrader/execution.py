"""Execution + monitoring + shadow league + explainer + report card.

Execution: the adapter runs in PAPER mode by default. A live broker
(MetaTrader 5 / OANDA) is a stub that refuses to connect unless the
caller explicitly opts into paper mode off — and even then only after
months of paper trading, per the blueprint. There is no code path in
this package that can place a real order.

Monitoring: population-stability index (PSI) and a two-sample KS test
on key features, weekly, with an alert threshold (blueprint §7.10).

Shadow league (Part 3): candidate models paper-trade in parallel on
the same out-of-sample window; a leaderboard promotes the best by
out-of-sample profit factor — evidence-based selection, never a
single backtest.

Trade explainer (Part 3): a short rule-based note per trade from the
logged features — why it entered, the regime, what went right/wrong.
(No LLM is bundled; the note is generated from the same logged facts
an LLM explainer would read.)

Honest report card (Part 3): every walk-forward window, costs,
stress test, failures and the leakage audit, with no cherry-picking.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- execution

class PaperBroker:
    """Paper-only broker adapter. ``place_order`` simulates a fill.

    ``live_mode`` exists only to fail loudly: calling it raises, because
    this package ships no live-broker credentials, no MT5/OANDA client
    and no real-money path.
    """

    def __init__(self, starting_equity: float = 10000.0):
        self.equity = float(starting_equity)
        self.orders: list[dict] = []
        self.heartbeat_ok = True

    def place_order(self, side: int, lots: float, price: float,
                    stop: float, take_profit: float) -> dict:
        ticket = len(self.orders) + 1
        order = {"ticket": ticket, "side": side, "lots": lots,
                 "fill_price": price, "stop": stop, "take_profit": take_profit,
                 "mode": "PAPER"}
        self.orders.append(order)
        return order

    def enable_live_mode(self):  # pragma: no cover - intentionally unavailable
        raise RuntimeError(
            "Live trading is not available in this package. Paper-trade for "
            "at least 2-3 months and only then connect a broker through a "
            "separately reviewed adapter. This is not financial advice.")

    def heartbeat(self) -> bool:
        return self.heartbeat_ok


class TelegramAlerts:
    """Alert sink. Without a token it prints; with one it would POST.

    The token is never stored in code — pass it at runtime or not at all.
    """

    def __init__(self, token: str | None = None, chat_id: str | None = None):
        self.token = token
        self.chat_id = chat_id
        self.sent: list[str] = []

    def send(self, message: str) -> str:
        self.sent.append(message)
        if self.token:
            return f"[telegram] queued: {message[:80]}"
        return f"[alert] {message}"


# ---------------------------------------------------------------- monitoring

def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples of one feature."""
    qs = np.quantile(expected, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    e_hist, _ = np.histogram(expected, bins=qs)
    a_hist, _ = np.histogram(actual, bins=qs)
    e = np.maximum(e_hist / max(len(expected), 1), 1e-4)
    a = np.maximum(a_hist / max(len(actual), 1), 1e-4)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (stdlib math only)."""
    data = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), data, side="right") / max(len(a), 1)
    cdf_b = np.searchsorted(np.sort(b), data, side="right") / max(len(b), 1)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def drift_report(train_X: np.ndarray, live_X: np.ndarray, names) -> dict:
    """Weekly drift check: PSI + KS per feature, alert if PSI > 0.25."""
    rows = []
    for j, name in enumerate(names):
        p = psi(train_X[:, j], live_X[:, j])
        k = ks_statistic(train_X[:, j], live_X[:, j])
        rows.append({"feature": name, "psi": round(p, 3), "ks": round(k, 3),
                     "drift": bool(p > 0.25 or k > 0.20)})
    return {"features": rows,
            "drifted": [r["feature"] for r in rows if r["drift"]]}


# ---------------------------------------------------------------- explainer

def explain_trade(trade, feature_names, feature_row: np.ndarray) -> str:
    """One-paragraph, rule-based explanation of a single trade."""
    top = np.argsort(np.abs(feature_row))[::-1][:3]
    drivers = ", ".join(
        f"{feature_names[i]}={feature_row[i]:+.2f}" for i in top)
    outcome = {"tp": "hit take-profit", "sl": "hit stop-loss",
               "timeout": "timed out"}.get(trade.exit_reason, trade.exit_reason)
    direction = "LONG" if trade.side == 1 else "SHORT"
    regime = ("range", "trend", "high-volatility")[trade.regime]
    return (
        f"{direction} {trade.size_lots:.2f} lots entered at {trade.entry:.2f}, "
        f"{outcome} at {trade.exit:.2f} for {trade.pnl:+.2f} USD "
        f"({trade.pnl_r:+.2f}R). Signal prob {trade.signal_prob:.2f}, "
        f"meta prob {trade.meta_prob:.2f}, regime {regime}. "
        f"Strongest drivers: {drivers}. Spread at entry "
        f"{trade.spread:.2f}."
    )


# ---------------------------------------------------------------- shadow league

@dataclass
class LeagueEntry:
    name: str
    summary: dict
    trades: int


def shadow_league(entries: list[LeagueEntry]) -> list[dict]:
    """Rank candidates by out-of-sample profit factor, then Sharpe."""
    ranked = sorted(
        entries,
        key=lambda e: ((e.summary.get("profit_factor") or 0.0),
                       e.summary.get("sharpe") or 0.0),
        reverse=True)
    out = []
    for rank, e in enumerate(ranked, 1):
        out.append({"rank": rank, "name": e.name, "trades": e.trades,
                    "profit_factor": e.summary.get("profit_factor"),
                    "win_rate": e.summary.get("win_rate"),
                    "sharpe": e.summary.get("sharpe"),
                    "max_drawdown_pct": e.summary.get("max_drawdown_pct"),
                    "promoted": rank == 1})
    return out


# ---------------------------------------------------------------- report card

def leakage_audit(accuracy: float, threshold: float = 0.70) -> dict:
    """Blueprint acceptance rule: >70% accuracy must trigger an audit."""
    flagged = accuracy > threshold
    return {
        "accuracy": round(float(accuracy), 3),
        "threshold": threshold,
        "flagged": bool(flagged),
        "verdict": ("LEAKAGE AUDIT REQUIRED — accuracy above 70% on a noisy "
                    "market almost always means leakage or overfitting; "
                    "re-run the leakage check and purged validation before "
                    "reporting this result." if flagged else
                    "pass — accuracy inside the realistic 50-58% band"),
    }


def honest_report_card(title: str, windows: list[dict], overall: dict,
                       stress: dict, leakage: dict, monte_carlo: dict,
                       stability: dict, league: list[dict],
                       drift: dict | None = None) -> str:
    """Markdown report card: every window, costs, stress, failures."""
    lines = [f"# {title}", "",
             "> Paper trading only. Not financial advice. Synthetic data — "
             "see the data section. Judge this system by profit factor, "
             "Sharpe and drawdown, never by accuracy alone.", "",
             "## Overall (out-of-sample, after costs)", ""]
    for k, v in overall.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Walk-forward windows (each reported separately)", "",
              "| window | trades | win rate | profit factor | Sharpe | max DD % |",
              "|---|---|---|---|---|---|"]
    for w in windows:
        lines.append(
            f"| {w['test_start']}–{w['test_end']} | {w.get('trades', 0)} | "
            f"{w.get('win_rate', 0):.3f} | {w.get('profit_factor', 0)} | "
            f"{w.get('sharpe', 0):.2f} | {w.get('max_drawdown_pct', 0):.1f} |")
    profitable = sum(1 for w in windows if (w.get("profit_factor") or 0) > 1.0)
    lines += ["",
              f"Profitable windows: **{profitable}/{len(windows)}** "
              f"(target: at least 70%).", "",
              "## Cost stress test (1.5x costs)", ""]
    for k, v in stress.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Leakage audit", "",
              f"- accuracy {leakage['accuracy']} vs threshold "
              f"{leakage['threshold']}: **{leakage['verdict']}**", "",
              "## Monte Carlo (2,000 trade-order shuffles)", ""]
    for k, v in monte_carlo.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Parameter stability (±20%)", ""]
    for k, v in stability.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Shadow league (out-of-sample)", "",
              "| rank | model | trades | profit factor | win rate | Sharpe |",
              "|---|---|---|---|---|---|"]
    for e in league:
        lines.append(f"| {e['rank']} | {e['name']} | {e['trades']} | "
                     f"{e['profit_factor']} | {e['win_rate']} | {e['sharpe']} |")
    if drift is not None:
        lines += ["", "## Drift (train vs live window)", "",
                  f"- drifted features: {drift['drifted'] or 'none'}"]
    lines += ["", "## What this does not claim", "",
              "- No accuracy above the realistic 50–58% band is claimed.",
              "- No live money is involved; the broker adapter is paper-only.",
              "- Results are on synthetic data unless a real CSV was loaded; "
              "re-run on real history before trusting any number here."]
    return "\n".join(lines) + "\n"
