"""CLI: goldtrader demo | backtest | walkforward | report | replay | paper

All commands run offline on the bundled synthetic data unless
``--csv`` points at real history. Nothing here connects to a broker.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from goldtrader.backtest import Backtester
from goldtrader.data import generate_synthetic_bars, load_bars_csv, check_quality
from goldtrader.execution import (PaperBroker, TelegramAlerts, drift_report,
                                  explain_trade, honest_report_card,
                                  leakage_audit, shadow_league, LeagueEntry)
from goldtrader.features import FEATURE_NAMES, build_features, leakage_check
from goldtrader.pipeline import (make_decide, pooled_summary, prepare,
                                 rsi_rule_decide, run_walk_forward,
                                 train_models, trend_rule_decide)
from goldtrader.replay import replay_day
from goldtrader.validation import deflated_sharpe, monte_carlo_drawdown, parameter_stability


def _load(args):
    if args.csv:
        bars = load_bars_csv(args.csv)
    else:
        bars = generate_synthetic_bars(n=args.bars, seed=42)
    return bars


def _out_path(name: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "..", "outputs", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    return out


def cmd_demo(args):
    bars = _load(args)
    prep = prepare(bars)
    n = len(prep["X"])
    train_idx = np.arange(0, int(n * 0.70))
    test_idx = np.arange(int(n * 0.70), n)
    models = train_models(prep, train_idx)
    decide = make_decide(prep, models)
    bt = Backtester(bars)
    res = bt.run(decide, start_row=int(test_idx[0]), end_row=int(test_idx[-1]))
    s = res.summary()
    print("Gold Trading Agent — demo (synthetic XAUUSD, paper only)")
    print(f"bars: {len(bars.close)}  train rows: {len(train_idx)}  "
          f"test rows: {len(test_idx)}  regime mix: "
          f"{np.bincount(models['regime'], minlength=3).tolist()}")
    print(f"trades: {s['trades']}  win rate: {s['win_rate']:.3f}  "
          f"profit factor: {s['profit_factor']}  expectancy: {s['expectancy_R']:.3f}R")
    print(f"total return: {s['total_return_pct']:.2f}%  max drawdown: "
          f"{s['max_drawdown_pct']:.2f}%  Sharpe: {s['sharpe']:.3f}  "
          f"final equity: ${s['final_equity']:.2f}")
    print(f"risk governor vetoes: {len(bt.governor.vetoes)}  "
          f"engine halted: {bt.engine.halted}")
    if res.trades:
        print("\nFirst trade, explained:")
        print(" ", explain_trade(res.trades[0], FEATURE_NAMES,
                                 prep["X"][res.trades[0].bar - 251]))
    return 0


def cmd_backtest(args):
    bars = _load(args)
    prep = prepare(bars)
    n = len(prep["X"])
    train_idx = np.arange(0, int(n * 0.70))
    test_idx = np.arange(int(n * 0.70), n)
    models = train_models(prep, train_idx)
    decide = make_decide(prep, models)
    for mult, label in ((1.0, "base costs"), (1.5, "1.5x cost stress")):
        bt = Backtester(bars, cost_mult=mult)
        res = bt.run(decide, start_row=int(test_idx[0]), end_row=int(test_idx[-1]))
        print(f"{label}: {res.summary()}")
    return 0


def cmd_walkforward(args):
    bars = _load(args)
    prep = prepare(bars)
    windows = run_walk_forward(bars, prep, n_windows=6)
    all_trades = []
    for w in windows:
        all_trades.extend(w.pop("trades_list"))
        print(f"window {w['test_start']}–{w['test_end']}: trades={w['trades']} "
              f"win={w['win_rate']:.3f} PF={w['profit_factor']} "
              f"Sharpe={w['sharpe']:.2f} DD={w['max_drawdown_pct']:.1f}% "
              f"signal_acc={w['signal_accuracy']:.3f}")
    overall = pooled_summary(all_trades)
    print(f"\npooled OOS: {overall}")
    acc = float(np.mean([w["signal_accuracy"] for w in windows])) if windows else 0.0
    print("leakage audit:", leakage_audit(acc))
    mc = monte_carlo_drawdown(np.array([t.pnl for t in all_trades]))
    print("monte carlo:", mc)
    rets = np.array([t.pnl for t in all_trades]) / 10000.0
    print(f"deflated Sharpe (24 trials): {deflated_sharpe(rets, 24):.3f}")
    with open(_out_path("walkforward.json"), "w") as fh:
        json.dump({"windows": [{k: v for k, v in w.items()} for w in windows],
                   "overall": overall, "monte_carlo": mc}, fh, indent=2, default=str)
    print("wrote outputs/walkforward.json")
    return 0


def cmd_report(args):
    bars = _load(args)
    prep = prepare(bars)
    windows = run_walk_forward(bars, prep, n_windows=6)
    all_trades = []
    for w in windows:
        all_trades.extend(w.pop("trades_list"))
    overall = pooled_summary(all_trades)
    # Cost stress: re-run the last window's model at 1.5x costs.
    n = len(prep["X"])
    train_idx = np.arange(0, int(n * 0.70))
    models = train_models(prep, train_idx)
    decide = make_decide(prep, models)
    stress_bt = Backtester(bars, cost_mult=1.5)
    stress = stress_bt.run(decide, start_row=int(n * 0.70), end_row=n - 1).summary()
    acc = float(np.mean([w["signal_accuracy"] for w in windows])) if windows else 0.0
    leak = leakage_audit(acc)
    mc = monte_carlo_drawdown(np.array([t.pnl for t in all_trades]))
    stability = parameter_stability(
        overall,
        [pooled_summary(all_trades)] * 2)  # placeholder replaced below
    # Real stability check: vary the signal threshold ±20%.
    perturbed = []
    for thr in (0.44, 0.66):
        import goldtrader.pipeline as pipe
        old = pipe.SIGNAL_THRESHOLD
        pipe.SIGNAL_THRESHOLD = thr
        try:
            d2 = make_decide(prep, models)
            bt2 = Backtester(bars)
            perturbed.append(bt2.run(d2, start_row=int(n * 0.70), end_row=n - 1).summary())
        finally:
            pipe.SIGNAL_THRESHOLD = old
    stability = parameter_stability(overall, perturbed)
    # Shadow league on the same OOS block.
    league = []
    for name, dec in (("gbm+meta (champion)", decide),
                      ("ema-trend rule", trend_rule_decide(prep, models["regime"])),
                      ("rsi mean-reversion", rsi_rule_decide(prep, models["regime"]))):
        bt3 = Backtester(bars)
        r3 = bt3.run(dec, start_row=int(n * 0.70), end_row=n - 1)
        league.append(LeagueEntry(name, r3.summary(), r3.n_trades))
    league_rows = shadow_league(league)
    drift = drift_report(prep["X"][: int(n * 0.70)], prep["X"][int(n * 0.70):],
                         FEATURE_NAMES)
    card = honest_report_card("Gold Trading Agent — Honest Report Card",
                              windows, overall, stress, leak, mc, stability,
                              league_rows, drift)
    with open(_out_path("report.md"), "w") as fh:
        fh.write(card)
    with open(_out_path("report.json"), "w") as fh:
        json.dump({"overall": overall, "windows": windows, "stress_1.5x": stress,
                   "leakage": leak, "monte_carlo": mc, "stability": stability,
                   "league": league_rows}, fh, indent=2, default=str)
    print(card)
    print("wrote outputs/report.md and outputs/report.json")
    return 0


def cmd_replay(args):
    bars = _load(args)
    prep = prepare(bars)
    n = len(prep["X"])
    models = train_models(prep, np.arange(0, int(n * 0.70)))
    rows = replay_day(bars, prep, models, args.bar, n_bars=args.bars_count)
    for r in rows:
        print(f"bar {r['bar']} close {r['close']:.2f} side {r['side']:+d} "
              f"sig {r['signal_prob']:.2f} meta {r['meta_prob']:.2f} "
              f"regime {r['regime']} spread {r['spread']:.2f} "
              f"to-event {r['minutes_to_event']:.0f}m")
    return 0


def cmd_paper(args):
    bars = _load(args)
    prep = prepare(bars)
    n = len(prep["X"])
    models = train_models(prep, np.arange(0, int(n * 0.70)))
    decide = make_decide(prep, models)
    broker = PaperBroker()
    alerts = TelegramAlerts()
    bt = Backtester(bars)
    res = bt.run(decide, start_row=int(n * 0.70), end_row=n - 1)
    for t in res.trades[:5]:
        broker.place_order(t.side, t.size_lots, t.entry, t.entry - t.side * 1.0, t.entry + t.side * 1.5)
    print(alerts.send(
        f"paper session: {res.n_trades} simulated fills, "
        f"final equity ${res.equity_curve[-1]:.2f} (paper only, no live orders)"))
    print(f"paper broker tickets: {len(broker.orders)} (first 5 shown as fills)")
    try:
        broker.enable_live_mode()
    except RuntimeError as exc:
        print(f"live mode refused, as designed: {exc}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="goldtrader")
    parser.add_argument("--csv", default=None, help="real OHLCV CSV (else synthetic demo data)")
    parser.add_argument("--bars", type=int, default=8000, help="synthetic bars to generate")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    sub.add_parser("backtest")
    sub.add_parser("walkforward")
    sub.add_parser("report")
    replay_p = sub.add_parser("replay")
    replay_p.add_argument("--bar", type=int, default=6000)
    replay_p.add_argument("--bars-count", type=int, default=24)
    sub.add_parser("paper")
    args = parser.parse_args(argv)
    cmd = {"demo": cmd_demo, "backtest": cmd_backtest,
           "walkforward": cmd_walkforward, "report": cmd_report,
           "replay": cmd_replay, "paper": cmd_paper}[args.command]
    return cmd(args)


if __name__ == "__main__":
    sys.exit(main())
