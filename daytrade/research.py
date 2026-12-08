"""Generate and save Kronos forecasts for rule research.

Runs Kronos once at every `--step` bars over the last `--days` sessions and
saves, for each decision point, the sampled forecast paths (closes, 1..H bars
ahead) and the actual closes that followed (NaN past the session close). The
saved file can then be scored against many trading rules quickly by
daytrade/analyze.py, without re-running the model.

    python daytrade/research.py SPY --interval 60m --days 600 --model mini --lookback 256
"""
import argparse
import os
import time

import numpy as np

from common import MODELS, SESSIONS, fetch_bars, forecast_paths, future_timestamps, load_predictor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbol")
    ap.add_argument("--interval", default="60m", choices=["1m", "2m", "5m", "15m", "30m", "60m"])
    ap.add_argument("--session", default="regular", choices=list(SESSIONS))
    ap.add_argument("--days", type=int, default=600)
    ap.add_argument("--step", type=int, default=1, help="bars between decision points")
    ap.add_argument("--horizon", type=int, default=6, help="bars ahead to forecast")
    ap.add_argument("--paths", type=int, default=8)
    ap.add_argument("--lookback", type=int, default=None)
    ap.add_argument("--model", default="mini", choices=list(MODELS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--chunk", type=int, default=256, help="decisions per progress save")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or f"../results/fc_{args.symbol}_{args.interval}_{args.session}_{args.model}.npz"
    bars = fetch_bars(args.symbol, args.interval, session=args.session)
    predictor, ctx = load_predictor(args.model, args.device)
    lookback = min(args.lookback or ctx, ctx)
    H = args.horizon

    day = np.array(bars.index.date)
    close = bars["close"].to_numpy()
    sessions = sorted(set(day))
    test_days = set(sessions[-args.days:])

    decisions = []
    for d in sorted(test_days):
        idx = np.where(day == d)[0]
        for j in range(0, len(idx) - 1, args.step):  # need at least one bar after
            i = idx[j]
            if i + 1 >= lookback:
                decisions.append(i)
    print(f"{args.symbol} {args.interval} {args.session}: {len(bars)} bars, {len(decisions)} decisions "
          f"over {len(test_days)} sessions, {args.paths} paths x {H} bars, model {args.model}, "
          f"lookback {lookback}", flush=True)

    times, entry, actual, fc = [], [], [], []
    t0 = time.time()
    for c in range(0, len(decisions), args.chunk):
        chunk = decisions[c:c + args.chunk]
        windows = [bars.iloc[i + 1 - lookback:i + 1] for i in chunk]
        ystamps = [future_timestamps(w.index[-1], H, args.interval, args.session) for w in windows]
        fc.append(forecast_paths(predictor, windows, ystamps, H, args.paths).astype(np.float32))
        for i in chunk:
            fut = np.full(H, np.nan)
            for h in range(1, H + 1):
                if i + h < len(bars) and day[i + h] == day[i]:
                    fut[h - 1] = close[i + h]
            times.append(str(bars.index[i]))
            entry.append(close[i])
            actual.append(fut)
        done = c + len(chunk)
        np.savez_compressed(out, times=np.array(times), entry=np.array(entry), actual=np.array(actual),
                            forecast=np.concatenate(fc), symbol=args.symbol, interval=args.interval,
                            session=args.session, model=args.model, lookback=lookback)
        el = time.time() - t0
        print(f"  {done}/{len(decisions)} decisions, {el / 60:.1f} min elapsed, "
              f"~{el / done * (len(decisions) - done) / 60:.0f} min left", flush=True)
    print(f"Saved {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
