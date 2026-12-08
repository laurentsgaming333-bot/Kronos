"""Market scanner: narrows ~1,000 US stocks down to a shortlist for Kronos.

Stage 1 (every --refresh minutes): download recent bars for the whole universe
in bulk and keep liquid stocks that are unusually active today:
    activity = relative volume (today vs the same time on prior days, capped at 5x)
               x size of today's move (% from yesterday's close, plus today's range)
Stage 2: pull recent Yahoo Finance headlines for the most active names, keep
only articles that are actually about the stock, and score the tone of the
newest few headlines with FinBERT (a model trained on financial news; downloads
~440 MB once). If `transformers` isn't installed it falls back to VADER, which
is faster but often misreads financial headlines.

Run it alone to see what it picks:
    python daytrade/scanner.py --universe-size 1000 --shortlist 30
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from common import SESSIONS

FIN_WORDS = {
    "beat": 2.0, "beats": 2.0, "upgrade": 2.0, "upgraded": 2.0, "raises": 1.5, "raised": 1.2, "record": 1.5,
    "surge": 2.0, "surges": 2.0, "soar": 2.2, "soars": 2.2, "jump": 1.5, "jumps": 1.5, "rally": 1.5,
    "outperform": 1.8, "buyback": 1.5, "approval": 2.0, "approved": 2.0, "wins": 1.5, "partnership": 1.2,
    "miss": -2.0, "misses": -2.0, "downgrade": -2.0, "downgraded": -2.0, "cuts": -1.5, "cut": -1.2,
    "plunge": -2.5, "plunges": -2.5, "tumble": -2.2, "tumbles": -2.2, "slump": -2.0, "sinks": -2.0,
    "falls": -1.5, "drop": -1.5, "drops": -1.5, "lawsuit": -2.0, "probe": -2.0, "investigation": -2.0,
    "recall": -2.0, "fraud": -3.0, "bankruptcy": -3.5, "layoffs": -1.5, "warns": -2.0, "delay": -1.5,
    "underperform": -1.8, "dilution": -2.0, "offering": -1.0, "halted": -2.0,
}


class Sentiment:
    """score(list of headlines) -> list of tones in [-1, 1]."""

    def __init__(self, engine="auto"):
        self.engine = None
        if engine in ("auto", "finbert"):
            try:
                from transformers import pipeline
                self.clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, device=-1)
                self.engine = "finbert"
            except Exception:  # noqa: BLE001
                if engine == "finbert":
                    raise
        if self.engine is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.vader = SentimentIntensityAnalyzer()
            self.vader.lexicon.update(FIN_WORDS)
            self.engine = "vader"

    def score(self, texts):
        if not texts:
            return []
        if self.engine == "finbert":
            out = self.clf(list(texts), truncation=True)
            return [sum(x["score"] * {"positive": 1, "negative": -1}.get(x["label"], 0) for x in o) for o in out]
        return [self.vader.polarity_scores(t)["compound"] for t in texts]


def load_universe(size=1000, cache="universe.json", min_mcap=2e9, min_avg_vol=500_000):
    """Largest US stocks by market cap from Yahoo's screener, cached for a day."""
    if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < 20 * 3600:
        with open(cache) as f:
            u = json.load(f)
        if len(u) >= size:
            return u[:size]
    import yfinance as yf
    from yfinance import EquityQuery
    q = EquityQuery("and", [EquityQuery("eq", ["region", "us"]),
                            EquityQuery("gt", ["intradaymarketcap", min_mcap]),
                            EquityQuery("gt", ["avgdailyvol3m", min_avg_vol])])
    u = []
    for off in range(0, size + 250, 250):
        r = yf.screen(q, offset=off, size=250, sortField="intradaymarketcap", sortAsc=False)
        quotes = r.get("quotes", [])
        for x in quotes:
            sym = x.get("symbol", "")
            if sym and "." not in sym and "^" not in sym and x.get("quoteType", "EQUITY") == "EQUITY":
                u.append({"symbol": sym, "name": x.get("shortName") or x.get("longName") or sym})
        if len(quotes) < 250 or len(u) >= size:
            break
    u = u[:size]
    with open(cache, "w") as f:
        json.dump(u, f)
    return u


def _download(symbols, interval, session, batch=100):
    import yfinance as yf
    frames = {}
    for i in range(0, len(symbols), batch):
        chunk = symbols[i:i + batch]
        for attempt in range(3):
            try:
                df = yf.download(chunk, period="5d", interval=interval, group_by="ticker", progress=False,
                                 threads=True, prepost=(session != "regular"), auto_adjust=False)
                break
            except Exception:  # noqa: BLE001 - Yahoo hiccup or rate limit
                time.sleep(5 * (attempt + 1))
        else:
            continue
        for s in chunk:
            if s in df.columns.get_level_values(0):
                f = df[s].dropna(how="all")
                if len(f):
                    f.index = f.index.tz_convert("America/New_York").tz_localize(None)
                    frames[s] = f
    return frames


def activity_table(universe, interval="5m", session="regular", min_price=5.0, min_dollar_vol=20e6):
    """Stage 1: score every stock in the universe on today's activity."""
    names = {u["symbol"]: u["name"] for u in universe}
    frames = _download(list(names), interval, session)
    start, end = SESSIONS[session]
    rows = []
    for s, f in frames.items():
        t = f.index.hour * 60 + f.index.minute
        f = f[(t >= start) & (t < end)]
        days = sorted(set(f.index.date))
        if len(days) < 2:
            continue
        today, prev = f[f.index.date == days[-1]], f[f.index.date == days[-2]]
        if today.empty or prev.empty:
            continue
        last, prev_close = float(today["Close"].iloc[-1]), float(prev["Close"].iloc[-1])
        if not np.isfinite(last) or last < min_price:
            continue
        # Dollar volume per day over prior days (regular-hours bars carry the volume).
        dv = [float((g["Close"] * g["Volume"]).sum()) for d, g in f.groupby(f.index.date) if d != days[-1]]
        avg_dv = float(np.mean(dv)) if dv else 0.0
        if avg_dv < min_dollar_vol:
            continue
        n = len(today)
        prior_cum = [float(g["Volume"].iloc[:n].sum()) for d, g in f.groupby(f.index.date) if d != days[-1]]
        base = np.mean(prior_cum) if prior_cum else 0
        rel_vol = float(today["Volume"].sum() / base) if base > 0 else np.nan
        chg = last / prev_close - 1
        rng = float(today["High"].max() / today["Low"].min() - 1)
        move = abs(chg) + 0.5 * rng
        score = move * (min(rel_vol, 5.0) if np.isfinite(rel_vol) and rel_vol > 0 else 1.0)
        rows.append({"symbol": s, "name": names[s], "price": round(last, 2), "chg_%": round(100 * chg, 2),
                     "range_%": round(100 * rng, 2), "rel_vol": round(rel_vol, 2) if np.isfinite(rel_vol) else None,
                     "avg_dollar_vol_m": round(avg_dv / 1e6, 1), "score": score})
    return pd.DataFrame(rows).sort_values("score", ascending=False) if rows else pd.DataFrame()


def news_for(symbol, name, sentiment, hours=24, count=20, max_scored=5):
    """Stage 2: recent articles actually about `symbol`, with a tone score in [-1, 1]."""
    import yfinance as yf
    try:
        items = yf.Ticker(symbol).get_news(count=count)
    except Exception:  # noqa: BLE001
        return {"news_n": 0, "news_sent": 0.0, "headline": ""}
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    key = (name or symbol).split()[0].lower().strip(",.")
    scored = []
    for it in items:
        c = it.get("content", it)
        title = c.get("title") or ""
        try:
            pub = datetime.fromisoformat((c.get("pubDate") or "").replace("Z", "+00:00"))
        except ValueError:
            continue
        if pub < cutoff:
            continue
        tickers = [t.get("symbol") for t in ((c.get("finance") or {}).get("stockTickers") or [])]
        about = (tickers[:1] == [symbol]) or symbol.lower() in title.lower().split() or \
            (len(key) > 3 and key in title.lower())
        if not about:
            continue
        scored.append((pub, title))
    if not scored:
        return {"news_n": 0, "news_sent": 0.0, "headline": ""}
    scored.sort(reverse=True)
    tones = sentiment.score([t for _, t in scored[:max_scored]])
    return {"news_n": len(scored), "news_sent": round(float(np.mean(tones)), 3), "headline": scored[0][1]}


class Scanner:
    def __init__(self, universe_size=1000, shortlist=30, interval="5m", session="regular", refresh_min=30,
                 news_hours=24, min_price=5.0, min_dollar_vol=20e6, cache_dir="."):
        self.size, self.shortlist, self.interval, self.session = universe_size, shortlist, interval, session
        self.refresh = timedelta(minutes=refresh_min)
        self.news_hours, self.min_price, self.min_dollar_vol = news_hours, min_price, min_dollar_vol
        self.cache = os.path.join(cache_dir, "universe.json")
        self.out = os.path.join(cache_dir, "scan_latest.json")
        self.last_run, self.table = None, pd.DataFrame()
        self.sentiment = Sentiment()

    def run(self, now):
        universe = load_universe(self.size, self.cache)
        t0 = time.time()
        act = activity_table(universe, self.interval, self.session, self.min_price, self.min_dollar_vol)
        top = act.head(self.shortlist).copy()
        news = [news_for(r.symbol, r.name, self.sentiment, self.news_hours) for r in top.itertuples()]
        top = pd.concat([top.reset_index(drop=True), pd.DataFrame(news)], axis=1)
        self.table, self.last_run = top, now
        with open(self.out, "w") as f:
            json.dump({"time": now.isoformat(timespec="seconds"), "universe": len(universe),
                       "sentiment": self.sentiment.engine,
                       "scored": len(act), "seconds": round(time.time() - t0, 1),
                       "shortlist": top.drop(columns="score").to_dict("records")}, f, default=str)
        return top

    def get(self, now):
        """Shortlist, refreshed every refresh_min minutes."""
        if self.last_run is None or now - self.last_run >= self.refresh:
            self.run(now)
        return self.table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe-size", type=int, default=1000)
    ap.add_argument("--shortlist", type=int, default=30)
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--session", default="regular", choices=list(SESSIONS))
    args = ap.parse_args()
    sc = Scanner(args.universe_size, args.shortlist, args.interval, args.session)
    t = time.time()
    top = sc.run(datetime.now())
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 70)
    print(top.drop(columns="score").to_string(index=False))
    print(f"\nScanned {args.universe_size} stocks in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
