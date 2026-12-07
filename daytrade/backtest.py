"""Walk-forward intraday backtest of Kronos signals on US tickers.

At every `--step` bars during the session, Kronos sees only the past
`--lookback` bars and samples `--paths` forecasts `--horizon` bars ahead.
  * go long  if P(up) >= --threshold and expected return > cost
  * go short if P(up) <= 1 - --threshold and expected return < -cost (with --allow-short)
The position is held exactly `--horizon` bars and is never held overnight:
signals whose exit would fall after the close are skipped.

Costs: --cost-bps is charged per side (so a round trip costs 2x). For SPY/QQQ
with a commission-free broker, 1 bp per side is a reasonable spread+slippage guess.

Compares against two baselines over the same windows:
  * always_long: take every window long (tells you if it's just market drift)
  * momentum:    go with the sign of the last `horizon` bars

Example:
    python daytrade/backtest.py SPY --interval 5m --days 20 --horizon 6 --step 6
"""
import argparse
import os

import numpy as np
import pandas as pd

from common import MODELS, SESSIONS, fetch_bars, forecast_paths, load_predictor


def stats(rets, label):
    rets = np.asarray(rets, dtype=float)
    if len(rets) == 0:
        return {"strategy": label, "trades": 0}
    eq = np.cumprod(1 + rets)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    return {
        "strategy": label,
        "trades": len(rets),
        "win_rate_%": round(100 * np.mean(rets > 0), 1),
        "avg_trade_bps": round(1e4 * rets.mean(), 2),
        "total_ret_%": round(100 * (eq[-1] - 1), 2),
        "max_dd_%": round(100 * dd, 2),
        "t_stat": round(rets.mean() / (rets.std(ddof=1) / np.sqrt(len(rets))), 2) if len(rets) > 1 else np.nan,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbol")
    ap.add_argument("--interval", default="5m", choices=["1m", "2m", "5m", "15m", "30m", "60m"])
    ap.add_argument("--days", type=int, default=10, help="most recent sessions to test")
    ap.add_argument("--horizon", type=int, default=6, help="bars to hold each trade")
    ap.add_argument("--step", type=int, default=6, help="bars between decisions")
    ap.add_argument("--lookback", type=int, default=None, help="history bars (default: model max)")
    ap.add_argument("--paths", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.6, help="min P(up) to go long")
    ap.add_argument("--session", default="regular", choices=list(SESSIONS),
                    help="regular = 09:30-16:00 ET; extended = 04:00-20:00 ET (pre/after-hours)")
    ap.add_argument("--cost-bps", type=float, default=None,
                    help="cost per side in bp (default 1 regular, 3 extended)")
    ap.add_argument("--allow-short", action="store_true")
    ap.add_argument("--model", default="small", choices=list(MODELS))
    ap.add_argument("--csv", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="CSV path for per-signal results")
    args = ap.parse_args()

    if args.cost_bps is None:
        args.cost_bps = 1.0 if args.session == "regular" else 3.0
    bars = fetch_bars(args.symbol, args.interval, args.csv, args.session)
    predictor, ctx = load_predictor(args.model, args.device)
    lookback = min(args.lookback or ctx, ctx)

    sessions = sorted(set(bars.index.date))
    test_days = set(sessions[-args.days:])
    day = np.array(bars.index.date)
    close = bars["close"].to_numpy()

    # Decision points: in a test session, enough history, exit in the same session.
    decisions = []
    for d in sorted(test_days):
        idx = np.where(day == d)[0]
        for j in range(0, len(idx), args.step):
            i = idx[j]  # decide at the close of bar i
            exit_i = i + args.horizon
            if i + 1 < lookback or exit_i > idx[-1]:
                continue
            decisions.append((i, exit_i))
    if not decisions:
        raise SystemExit("No decision points: not enough history for the lookback, or too few days.")
    print(f"{args.symbol}: {len(bars)} bars, {len(sessions)} sessions; "
          f"testing {len(decisions)} decisions over {len(test_days)} sessions "
          f"({len(decisions) * args.paths} forecasts)...")

    windows = [bars.iloc[i + 1 - lookback:i + 1] for i, _ in decisions]
    ystamps = [pd.Series(bars.index[i + 1:e + 1]) for i, e in decisions]
    pc = forecast_paths(predictor, windows, ystamps, args.horizon, args.paths)

    cost = args.cost_bps / 1e4
    rows = []
    for (i, e), paths in zip(decisions, pc):
        entry = close[i]
        fwd = close[e] / entry - 1
        f_rets = paths[:, -1] / entry - 1
        exp_ret, p_up = f_rets.mean(), (f_rets > 0).mean()
        side = 0
        if p_up >= args.threshold and exp_ret > 2 * cost:
            side = 1
        elif args.allow_short and p_up <= 1 - args.threshold and exp_ret < -2 * cost:
            side = -1
        past = close[i] / close[max(i - args.horizon, 0)] - 1
        rows.append({"time": bars.index[i], "entry": entry, "exit": close[e], "actual_ret": fwd,
                     "exp_ret": exp_ret, "p_up": p_up, "side": side,
                     "pnl": side * fwd - (2 * cost if side else 0),
                     "momentum_pnl": np.sign(past) * fwd - 2 * cost,
                     "long_pnl": fwd - 2 * cost})
    res = pd.DataFrame(rows)

    traded = res[res["side"] != 0]
    direction_hit = np.mean(np.sign(res["exp_ret"]) == np.sign(res["actual_ret"]))
    corr = res["exp_ret"].corr(res["actual_ret"])
    table = pd.DataFrame([
        stats(traded["pnl"], "kronos"),
        stats(res["long_pnl"], "always_long"),
        stats(res["momentum_pnl"], "momentum"),
    ])
    pd.set_option("display.width", 200)
    print(f"\nForecast quality over all {len(res)} decisions:")
    print(f"  direction hit rate: {100 * direction_hit:.1f}%  (50% = coin flip)")
    print(f"  corr(expected, actual return): {corr:.3f}")
    print(f"\nSession {args.session}, after {args.cost_bps} bp/side costs, {args.horizon}-bar holds:")
    print(table.to_string(index=False))
    print("\n|t_stat| below ~2 means the result is indistinguishable from luck.")

    out = args.out or f"backtest_{args.symbol}_{args.interval}.csv"
    res.to_csv(out, index=False)
    print(f"Per-decision details: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
