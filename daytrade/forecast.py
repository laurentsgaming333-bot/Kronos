"""Forecast the next few intraday bars for US tickers with Kronos.

Example:
    python daytrade/forecast.py SPY QQQ IWM --interval 5m --horizon 6 --paths 30

Prints, per ticker: last close, median forecast close `horizon` bars ahead,
a 10-90% range across sampled paths, expected return and P(up).
This is a forecast, not a trade recommendation. Check daytrade/backtest.py
before trusting it with money.
"""
import argparse

import pandas as pd

from common import MODELS, SESSIONS, fetch_bars, forecast_paths, future_timestamps, load_predictor, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--interval", default="5m", choices=["1m", "2m", "5m", "15m", "30m", "60m"])
    ap.add_argument("--session", default="regular", choices=list(SESSIONS),
                    help="regular = 09:30-16:00 ET; extended = 04:00-20:00 ET (pre/after-hours)")
    ap.add_argument("--horizon", type=int, default=6, help="bars ahead to forecast")
    ap.add_argument("--lookback", type=int, default=None, help="history bars (default: model max)")
    ap.add_argument("--paths", type=int, default=30, help="sampled paths per ticker")
    ap.add_argument("--model", default="small", choices=list(MODELS))
    ap.add_argument("--csv", default=None, help="use a local CSV instead of Yahoo (single symbol)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    predictor, ctx = load_predictor(args.model, args.device)
    lookback = min(args.lookback or ctx, ctx)

    rows, windows, ystamps, lasts = [], [], [], []
    for sym in args.symbols:
        bars = fetch_bars(sym, args.interval, args.csv, args.session)
        w = bars.iloc[-lookback:]
        windows.append(w)
        ystamps.append(future_timestamps(w.index[-1], args.horizon, args.interval, args.session))
        lasts.append((sym, w.index[-1], w["close"].iloc[-1]))

    closes = forecast_paths(predictor, windows, ystamps, args.horizon, args.paths)
    for (sym, ts, last), pc in zip(lasts, closes):
        s = summarize(last, pc)
        rows.append({"symbol": sym, "last_bar": ts, "last": round(last, 2),
                     "target_bar": ystamps[len(rows)].iloc[-1],
                     "median": round(s["p50"], 2), "p10": round(s["p10"], 2), "p90": round(s["p90"], 2),
                     "exp_ret_%": round(100 * s["exp_ret"], 3), "p_up": round(s["p_up"], 2)})

    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
