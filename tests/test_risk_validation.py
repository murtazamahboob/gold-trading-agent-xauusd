"""Tests: risk engine, governor, backtester, validation, execution."""

import numpy as np

from goldtrader.backtest import Backtester
from goldtrader.data import generate_synthetic_bars
from goldtrader.execution import (PaperBroker, TelegramAlerts, drift_report,
                                  explain_trade, leakage_audit, psi,
                                  shadow_league, LeagueEntry, ks_statistic)
from goldtrader.risk import (RiskEngine, RiskGovernor, RiskLimits,
                             TradeIntent)
from goldtrader.validation import (deflated_sharpe, monte_carlo_drawdown,
                                   purged_split, walk_forward_windows)


def _intent(**over):
    base = dict(side=1, entry_price=2000.0, atr=4.0, signal_prob=0.6,
                meta_prob=0.7, regime=1, spread=0.35,
                minutes_to_event=500.0, bar_index=100)
    base.update(over)
    return TradeIntent(**base)


def test_position_size_math():
    eng = RiskEngine(10000.0)
    # risk 0.75% of 10,000 = $75; stop 4.0 * $100/lot = $400/lot -> 0.18 lots
    assert eng.position_size(4.0) == 0.18


def test_position_size_rounds_down_to_step():
    eng = RiskEngine(10000.0)
    lots = eng.position_size(3.0)
    assert abs(lots * 100 - round(lots * 100)) < 1e-9


def test_news_blackout_blocks():
    eng = RiskEngine(10000.0)
    d = eng.check(_intent(minutes_to_event=10.0))
    assert not d.approved and "blackout" in d.reason


def test_spread_filter_blocks():
    eng = RiskEngine(10000.0)
    eng.spread_median = 0.35
    d = eng.check(_intent(spread=1.0))
    assert not d.approved and "spread" in d.reason


def test_max_open_trades_blocks():
    eng = RiskEngine(10000.0)
    eng.open_trades = 2
    assert not eng.check(_intent()).approved


def test_daily_loss_limit_blocks():
    eng = RiskEngine(10000.0)
    eng.record_fill(-350.0, bar_index=100)  # -3.5% in a day
    assert not eng.check(_intent(bar_index=101)).approved


def test_drawdown_kill_switch_halts():
    eng = RiskEngine(10000.0)
    eng.record_fill(-1100.0, bar_index=100)  # -11% drawdown
    assert eng.halted
    assert "kill switch" in eng.halt_reason
    assert not eng.check(_intent()).approved


def test_governor_vetoes_abnormal_spread():
    gov = RiskGovernor()
    eng = RiskEngine(10000.0)
    vetoed, reason = gov.veto(_intent(), eng, spread_z=4.5)
    assert vetoed and "spread" in reason
    assert len(gov.vetoes) == 1


def test_governor_passes_normal():
    gov = RiskGovernor()
    eng = RiskEngine(10000.0)
    vetoed, _ = gov.veto(_intent(), eng, spread_z=0.5, vol_z=0.5)
    assert not vetoed


def test_backtester_runs_and_reports():
    bars = generate_synthetic_bars(n=1500)
    bt = Backtester(bars)
    res = bt.run(lambda k: (1, 0.6, 0.7, 1) if k % 50 == 0 else (0, 0.5, 0.0, 1),
                 start_row=0, end_row=1200)
    s = res.summary()
    assert s["trades"] >= 0
    assert 0.0 <= s["win_rate"] <= 1.0
    assert len(res.equity_curve) > 0


def test_backtester_costs_reduce_pnl():
    bars = generate_synthetic_bars(n=1500)
    decide = lambda k: (1, 0.6, 0.7, 1) if k % 50 == 0 else (0, 0.5, 0.0, 1)
    base = Backtester(bars, cost_mult=1.0).run(decide, 0, 1200)
    stressed = Backtester(bars, cost_mult=1.5).run(decide, 0, 1200)
    assert sum(t.pnl for t in stressed.trades) <= sum(t.pnl for t in base.trades)


def test_purged_split_removes_overlap():
    train, test = purged_split(1000, 500, 600, horizon=24)
    assert not any(500 - 24 <= i < 600 for i in train)
    assert len(test) == 100


def test_walk_forward_windows_roll():
    wins = walk_forward_windows(7750, n_windows=6)
    assert len(wins) == 6
    starts = [w[1] for w in wins]
    assert starts == sorted(starts)
    assert all(w[2] > w[1] > w[0] for w in wins)


def test_deflated_sharpe_finite():
    rng = np.random.default_rng(0)
    rets = rng.normal(0.001, 0.01, 500)
    ds = deflated_sharpe(rets, 24)
    assert np.isfinite(ds)


def test_monte_carlo_drawdown():
    rng = np.random.default_rng(0)
    pnl = rng.normal(20, 80, 200)
    mc = monte_carlo_drawdown(pnl, n_sims=100)
    assert 0 <= mc["prob_ruin_10pct"] <= 1
    assert mc["worst_max_dd"] >= mc["p95_max_dd"] >= mc["median_max_dd"] >= 0


def test_paper_broker_paper_only():
    broker = PaperBroker()
    order = broker.place_order(1, 0.1, 2000.0, 1996.0, 2006.0)
    assert order["mode"] == "PAPER"
    assert broker.heartbeat() is True
    try:
        broker.enable_live_mode()
        raise AssertionError("live mode must refuse")
    except RuntimeError:
        pass


def test_telegram_alerts_without_token():
    alerts = TelegramAlerts()
    msg = alerts.send("kill switch tripped")
    assert "kill switch" in msg and len(alerts.sent) == 1


def test_psi_and_ks():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 1000)
    b = rng.normal(0, 1, 1000)
    assert psi(a, b) < 0.1
    assert ks_statistic(a, b) < 0.15
    c = rng.normal(3, 1, 1000)
    assert psi(a, c) > 0.25
    assert ks_statistic(a, c) > 0.5


def test_leakage_audit_flags_high_accuracy():
    assert leakage_audit(0.92)["flagged"] is True
    assert leakage_audit(0.54)["flagged"] is False


def test_shadow_league_ranks_by_profit_factor():
    entries = [LeagueEntry("a", {"profit_factor": 1.1, "sharpe": 0.5,
                                 "win_rate": 0.5, "max_drawdown_pct": 5.0}, 10),
               LeagueEntry("b", {"profit_factor": 2.0, "sharpe": 1.5,
                                 "win_rate": 0.6, "max_drawdown_pct": 3.0}, 12)]
    ranked = shadow_league(entries)
    assert ranked[0]["name"] == "b" and ranked[0]["promoted"] is True
    assert ranked[1]["name"] == "a" and ranked[1]["promoted"] is False


def test_explain_trade_text():
    from goldtrader.backtest import TradeRecord
    trade = TradeRecord(bar=300, side=1, entry=2000.0, exit=2006.0,
                        exit_bar=305, exit_reason="tp", size_lots=0.1,
                        pnl=60.0, pnl_r=1.3, signal_prob=0.6, meta_prob=0.7,
                        regime=1, spread=0.35)
    text = explain_trade(trade, ["ema20_slope_atr", "rsi14", "adx14"],
                         np.array([0.5, -0.2, 0.1]))
    assert "LONG" in text and "take-profit" in text and "trend" in text


def test_drift_report_flags_shifted_feature():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (500, 2))
    live = np.column_stack([rng.normal(0, 1, 500), rng.normal(3, 1, 500)])
    rep = drift_report(train, live, ["f1", "f2"])
    assert rep["drifted"] == ["f2"]
