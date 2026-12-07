"""Shared helpers for running Kronos on US intraday bars (SPY, QQQ, ...)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402

MODELS = {
    # name: (model repo, tokenizer repo, max context)
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}

INTERVAL_MINUTES = {"1m": 1, "2m": 2, "5m": 5, "15m": 15, "30m": 30, "60m": 60}
# How far back Yahoo serves each interval.
YF_PERIOD = {"1m": "7d", "2m": "60d", "5m": "60d", "15m": "60d", "30m": "60d", "60m": "730d"}

COLS = ["open", "high", "low", "close", "volume"]

# Trading sessions in New York time, as (start, end) minutes after midnight.
#   regular:  09:30-16:00, the main session (real volume, tightest spreads)
#   extended: 04:00-20:00, pre-market + regular + after-hours. Yahoo reports no
#             volume outside regular hours, so in this mode volume is ignored
#             everywhere and the model sees prices only.
# The new overnight session (21:00-04:00, since Dec 2026) isn't supported:
# Yahoo has no data for it.
SESSIONS = {"regular": (9 * 60 + 30, 16 * 60), "extended": (4 * 60, 20 * 60)}


def session_times(session):
    """(open, close) as (hour, minute) tuples."""
    a, b = SESSIONS[session]
    return divmod(a, 60), divmod(b, 60)


def load_predictor(name="small", device=None):
    model_repo, tok_repo, ctx = MODELS[name]
    tokenizer = KronosTokenizer.from_pretrained(tok_repo)
    model = Kronos.from_pretrained(model_repo)
    model.eval()
    tokenizer.eval()
    return KronosPredictor(model, tokenizer, device=device, max_context=ctx), ctx


def fetch_bars(symbol, interval="5m", csv=None, session="regular"):
    """OHLCV bars for `session`, indexed by naive New York wall-clock time.

    Pass csv=path to use your own data instead of Yahoo. The CSV needs a
    timestamp column (timestamps/datetime/date/time) plus open/high/low/close/volume.
    """
    if csv:
        df = pd.read_csv(csv)
        df.columns = [c.lower() for c in df.columns]
        ts_col = next(c for c in ("timestamps", "timestamp", "datetime", "date", "time") if c in df.columns)
        df.index = pd.to_datetime(df[ts_col])
    else:
        import yfinance as yf
        df = yf.Ticker(symbol).history(period=YF_PERIOD[interval], interval=interval,
                                       prepost=(session != "regular"), auto_adjust=False)
        if df.empty:
            raise RuntimeError(f"No data returned for {symbol} {interval}")
        df.columns = [c.lower() for c in df.columns]
    if df.index.tz is not None:
        df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    df = df[COLS].astype(float).dropna()
    start, end = SESSIONS[session]
    t = df.index.hour * 60 + df.index.minute
    df = df[(t >= start) & (t < end)]
    if session == "regular":
        df = df[df["volume"] > 0] if (df["volume"] > 0).mean() > 0.5 else df
    else:
        df = df.copy()
        df["volume"] = 0.0  # not reported outside regular hours; ignore it consistently
    df.index.name = "timestamps"
    return df


def future_timestamps(last_ts, n, interval, session="regular"):
    """Next n bar timestamps inside `session`.

    Bars that would fall after the session close roll over to the next
    weekday's open. Exchange holidays are not skipped. The model gives nonsense
    if asked about timestamps outside the hours it was shown, so this matters.
    """
    start, end = SESSIONS[session]
    step = pd.Timedelta(minutes=INTERVAL_MINUTES[interval])
    out, ts = [], last_ts
    for _ in range(n):
        ts = ts + step
        m = ts.hour * 60 + ts.minute
        if m >= end or m < start:
            day = ts.normalize() + pd.Timedelta(days=1) if m >= end else ts.normalize()
            while day.weekday() >= 5:
                day += pd.Timedelta(days=1)
            ts = day + pd.Timedelta(minutes=start)
        out.append(ts)
    return pd.Series(out)


def forecast_paths(predictor, windows, y_stamps, horizon, paths=20, T=1.0, top_p=0.9, batch=64):
    """Sample `paths` independent forecasts for each history window.

    windows:  list of DataFrames (equal length) with COLS
    y_stamps: list of Series of future timestamps (length = horizon)
    Returns array of shape (len(windows), paths, horizon) with forecast closes.
    """
    jobs = [(w, y) for w, y in zip(windows, y_stamps) for _ in range(paths)]
    closes = []
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        dfs = [w.reset_index(drop=True) for w, _ in chunk]
        xs = [pd.Series(w.index) for w, _ in chunk]
        ys = [y.reset_index(drop=True) for _, y in chunk]
        preds = predictor.predict_batch(dfs, xs, ys, pred_len=horizon, T=T, top_p=top_p,
                                        sample_count=1, verbose=False)
        closes.extend(p["close"].to_numpy() for p in preds)
    return np.asarray(closes).reshape(len(windows), paths, horizon)


def summarize(last_close, path_closes):
    """Turn sampled closes (paths, horizon) into signal statistics for the final bar."""
    final = path_closes[:, -1]
    rets = final / last_close - 1
    return {
        "exp_ret": float(np.mean(rets)),
        "p_up": float(np.mean(rets > 0)),
        "p10": float(np.percentile(final, 10)),
        "p50": float(np.median(final)),
        "p90": float(np.percentile(final, 90)),
    }
