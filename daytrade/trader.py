"""Kronos intraday trading bot for US stocks/ETFs via Alpaca.

SIMULATED BY DEFAULT (--broker sim: local paper trading, no account needed).
--broker alpaca uses an Alpaca paper account; real money needs --live as well
and typing a confirmation.

Every bar (5 minutes by default) during the chosen --session:
  regular  (default) 09:30-16:00 ET
  extended 04:00-20:00 ET: pre-market, regular and after-hours. Volume is
           ignored (Yahoo doesn't report it outside regular hours), orders are
           limit orders (brokers don't take market orders outside regular hours),
           and the default cost assumption rises to 3 bp per side because spreads
           are wider. The new 21:00-04:00 overnight session isn't supported: Yahoo
           has no data for it.

  1. Close any trade that has been held `--horizon` bars.
  2. For each symbol with no open trade, sample `--paths` Kronos forecasts
     `--horizon` bars ahead. Buy if P(up) >= --threshold and the expected move
     beats round-trip costs (short the mirror case with --allow-short).
These are the same rules daytrade/backtest.py tests, so run that first.

Scan mode (--scan): instead of a fixed list, the bot scans ~1,000 US stocks
every --scan-refresh minutes (daytrade/scanner.py), keeps the --shortlist most
unusually active ones with their recent news tone, forecasts those with Kronos
every bar, and enters the best --max-positions signals ranked by expected
profit after costs. --news-filter decides how news is used:
  agree   (default) don't buy into negative news or short into positive news
  require also require at least one recent article whose tone matches the trade
  off     ignore news

Safety limits:
  --max-notional   dollars per position (default $1,000)
  --max-daily-loss stop trading and close everything once the account is down
                   this many dollars from the day's starting equity (default $1,000)
  --max-positions  most trades open at once (default 5)
  No positions held past the session: no new entries whose exit would be
  less than 10 minutes before the session closes (15:50 or 19:50 ET), and
  everything is closed at that time.
  The bot only ever closes trades it opened itself (tracked in --state).

Quick start (no account): python daytrade/trader.py SPY QQQ

Alpaca setup:
  1. Make a free account at alpaca.markets and create PAPER API keys.
  2. export ALPACA_KEY_ID=...  ALPACA_SECRET_KEY=...
  3. python daytrade/trader.py SPY QQQ --broker alpaca

Every action is appended to --log (CSV).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from common import (INTERVAL_MINUTES, MODELS, SESSIONS, fetch_bars, forecast_paths,
                    future_timestamps, load_predictor, session_times)

ET = ZoneInfo("America/New_York")
PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
EXIT_BUFFER = timedelta(minutes=10)  # flatten this long before the session closes
LIMIT_SLACK = 0.002  # extended-hours limit orders: up to 0.2% through the last price


def now_et():
    return datetime.now(ET).replace(tzinfo=None)


class Alpaca:
    def __init__(self, live=False, session="regular"):
        self.session = session
        key, secret = os.environ.get("ALPACA_KEY_ID"), os.environ.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            sys.exit("Set ALPACA_KEY_ID and ALPACA_SECRET_KEY (paper keys unless you pass --live).")
        self.base = LIVE_URL if live else PAPER_URL
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    def _req(self, method, path, **kw):
        r = self.s.request(method, self.base + path, timeout=20, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"Alpaca {method} {path} -> {r.status_code}: {r.text}")
        return r.json() if r.text else None

    def account(self):
        return self._req("GET", "/v2/account")

    def clock(self):
        if self.session == "regular":
            return self._req("GET", "/v2/clock")
        # Extended hours: use the trading calendar so holidays are skipped.
        n = now_et()
        start, end = SESSIONS[self.session]
        days = self._req("GET", "/v2/calendar", params={
            "start": n.date().isoformat(), "end": (n.date() + timedelta(days=10)).isoformat()})
        for d in days:
            day = datetime.fromisoformat(d["date"])
            o, c = day + timedelta(minutes=start), day + timedelta(minutes=end)
            if n < c:
                return {"is_open": o <= n, "next_open": o.replace(tzinfo=ET).isoformat()}
        raise RuntimeError("no trading days in the next 10 days")

    def position_qty(self, symbol):
        try:
            return float(self._req("GET", f"/v2/positions/{symbol}")["qty"])
        except RuntimeError as e:
            if "404" in str(e):
                return 0.0
            raise

    def order(self, symbol, qty, side, ref_price, extended):
        """Market order in regular hours. Outside them, a marketable limit order
        (up to LIMIT_SLACK through ref_price) flagged for extended hours. An order
        not filled within ~10 seconds is cancelled; filled_qty says how much filled."""
        body = {"symbol": symbol, "qty": str(qty), "side": side, "time_in_force": "day"}
        if extended:
            lim = ref_price * (1 + LIMIT_SLACK if side == "buy" else 1 - LIMIT_SLACK)
            body.update(type="limit", limit_price=f"{lim:.2f}", extended_hours=True)
        else:
            body["type"] = "market"
        o = self._req("POST", "/v2/orders", json=body)
        for _ in range(20):
            o = self._req("GET", f"/v2/orders/{o['id']}")
            if o["status"] in ("filled", "canceled", "rejected", "expired"):
                break
            time.sleep(0.5)
        if o["status"] not in ("filled", "canceled", "rejected", "expired"):
            try:
                self._req("DELETE", f"/v2/orders/{o['id']}")
            except RuntimeError:
                pass  # it may have filled in the meantime
            time.sleep(1)
            o = self._req("GET", f"/v2/orders/{o['id']}")
        return o


class SimBroker:
    """Local paper trading: no account needed. Fills market orders at the latest
    completed bar's close plus --cost-bps slippage, and keeps cash/positions
    in a JSON file so the simulated account survives restarts."""

    def __init__(self, path, interval, cost_bps, session="regular", start_cash=100000.0):
        self.path, self.interval, self.cost, self.session = path, interval, cost_bps / 1e4, session
        self.step = timedelta(minutes=INTERVAL_MINUTES[interval])
        if os.path.exists(path):
            self._load()
        else:
            self.st = {"cash": start_cash, "pos": {}}
            self._save()

    def _load(self):
        # Re-read before every use: another bot may share this account file.
        with open(self.path) as f:
            self.st = json.load(f)

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.st, f, indent=2)
        os.replace(tmp, self.path)

    def _price(self, sym):
        bars = fetch_bars(sym, self.interval, session=self.session)
        bars = bars[bars.index + self.step <= now_et()]
        return float(bars["close"].iloc[-1])

    def account(self):
        self._load()
        eq = self.st["cash"] + sum(q * self._price(s) for s, q in self.st["pos"].items() if q)
        return {"equity": eq, "buying_power": self.st["cash"], "account_number": "SIMULATED"}

    def clock(self):
        n = now_et()
        (oh, om), close = session_times(self.session)
        open_ = n.weekday() < 5 and (oh, om) <= (n.hour, n.minute) < close
        nxt = n.replace(hour=oh, minute=om, second=0, microsecond=0)
        while nxt <= n or nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return {"is_open": open_, "next_open": nxt.replace(tzinfo=ET).isoformat()}

    def position_qty(self, symbol):
        self._load()
        return float(self.st["pos"].get(symbol, 0))

    def order(self, symbol, qty, side, ref_price=None, extended=False):
        px = self._price(symbol) * (1 + self.cost if side == "buy" else 1 - self.cost)
        self._load()
        sign = 1 if side == "buy" else -1
        self.st["pos"][symbol] = self.st["pos"].get(symbol, 0) + sign * qty
        self.st["cash"] -= sign * qty * px
        self._save()
        return {"status": "filled", "side": side, "filled_avg_price": round(px, 4),
                "filled_qty": qty, "id": "sim"}


class Bot:
    def __init__(self, args, broker, predictor, ctx):
        self.a, self.broker, self.predictor = args, broker, predictor
        self.lookback = min(args.lookback or ctx, ctx)
        self.step = timedelta(minutes=INTERVAL_MINUTES[args.interval])
        self.cost = args.cost_bps / 1e4
        self.extended = args.session != "regular"
        self.close_hm = session_times(args.session)[1]
        self.scanner = None
        if args.scan:
            from scanner import Scanner
            self.scanner = Scanner(args.universe_size, args.shortlist, args.interval, args.session,
                                   args.scan_refresh)
        self.trades = self._load_state()  # symbol -> {qty, side, exit_after, entry}
        self.day = None
        self.start_equity = None
        self.halted = False
        self.risk = self._load_risk()  # all-time: {"start_equity": x, "stopped": bool}

    # ---------- state & logging ----------
    def _load_state(self):
        if os.path.exists(self.a.state):
            with open(self.a.state) as f:
                return json.load(f)
        return {}

    def _load_risk(self):
        if os.path.exists(self.a.risk_state):
            with open(self.a.risk_state) as f:
                return json.load(f)
        return {"start_equity": None, "stopped": False}

    def _save_risk(self):
        with open(self.a.risk_state, "w") as f:
            json.dump(self.risk, f, indent=2)

    def _save_state(self):
        with open(self.a.state, "w") as f:
            json.dump(self.trades, f, indent=2)

    def log(self, **row):
        row = {"time": now_et().isoformat(timespec="seconds"), **row}
        print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        new = not os.path.exists(self.a.log)
        with open(self.a.log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["time", "event", "symbol", "side", "qty", "price",
                                              "p_up", "exp_ret_bps", "equity", "note"],
                               extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    # ---------- trading ----------
    def close_trade(self, sym, reason):
        t = self.trades[sym]
        held = self.broker.position_qty(sym)
        # Only close what we opened, and never more than is actually held.
        qty = min(abs(held), t["qty"]) if np.sign(held) == (1 if t["side"] == "buy" else -1) else 0
        if qty > 0:
            ref = self.last_price(sym) if self.extended else None
            o = self.broker.order(sym, qty, "sell" if t["side"] == "buy" else "buy", ref, self.extended)
            filled = float(o.get("filled_qty") or 0)
            if filled < qty:
                # Keep the trade on the books and try again next bar.
                t["qty"] = qty - filled
                self._save_state()
                self.log(event="exit_not_filled", symbol=sym, qty=qty, note=f"{reason}; {o['status']}, "
                         f"filled {filled:g} of {qty:g}; will retry next bar")
                return
            self.log(event="exit", symbol=sym, side=o["side"], qty=qty,
                     price=o.get("filled_avg_price"), note=f"{reason}; entry {t['entry']}")
        else:
            self.log(event="exit_skip", symbol=sym, note=f"{reason}; broker position {held} doesn't match")
        del self.trades[sym]
        self._save_state()

    def flatten(self, reason):
        for sym in list(self.trades):
            self.close_trade(sym, reason)

    def check_risk(self):
        """Daily and all-time loss limits. A breach is re-checked with a fresh
        account read before acting, so one bad price tick can't stop the bot."""
        equity = float(self.broker.account()["equity"])
        if self.start_equity is None:
            self.start_equity = equity
            self.log(event="start_of_day", equity=equity)
        if self.risk["start_equity"] is None:
            self.risk["start_equity"] = equity
            self._save_risk()
        day_pl = equity - self.start_equity
        total_pl = equity - self.risk["start_equity"]
        day_hit = not self.halted and day_pl <= -self.a.max_daily_loss
        total_hit = not self.risk["stopped"] and total_pl <= -self.a.max_total_loss
        if day_hit or total_hit:
            equity = float(self.broker.account()["equity"])  # confirm with fresh prices
            day_pl = equity - self.start_equity
            total_pl = equity - self.risk["start_equity"]
            day_hit = day_hit and day_pl <= -self.a.max_daily_loss
            total_hit = total_hit and total_pl <= -self.a.max_total_loss
        if total_hit:
            self.risk["stopped"] = True
            self._save_risk()
            self.log(event="STOP", equity=equity,
                     note=f"all-time loss ${-total_pl:,.0f} reached the ${self.a.max_total_loss:,.0f} limit; "
                          f"closing all and stopping for good (run reset_loss_limit.bat to start over)")
            self.flatten("all-time loss limit")
        if day_hit and not self.risk["stopped"]:
            self.halted = True
            self.log(event="HALT", equity=equity,
                     note=f"down ${-day_pl:,.0f} today, limit ${self.a.max_daily_loss:,.0f}; "
                          f"closing all, no more trades today")
            self.flatten("daily loss limit")
        return equity

    def last_price(self, sym):
        bars = fetch_bars(sym, self.a.interval, session=self.a.session)
        return float(bars["close"].iloc[-1])

    def latest_window(self, sym, now):
        bars = fetch_bars(sym, self.a.interval, session=self.a.session)
        bars = bars[bars.index + self.step <= now]  # drop the bar still forming
        if len(bars) < self.lookback:
            raise RuntimeError(f"only {len(bars)} bars for {sym}, need {self.lookback}")
        w = bars.iloc[-self.lookback:]
        if now - (w.index[-1] + self.step) > 2 * self.step:
            raise RuntimeError(f"{sym} data is stale (last bar {w.index[-1]})")
        return w

    def on_bar(self):
        now = now_et()
        cutoff = now.replace(hour=self.close_hm[0], minute=self.close_hm[1], second=0,
                             microsecond=0) - EXIT_BUFFER
        equity = self.check_risk()

        for sym in list(self.trades):
            if now >= datetime.fromisoformat(self.trades[sym]["exit_after"]):
                self.close_trade(sym, "horizon reached")
        if now >= cutoff:
            self.flatten("end of day")
            return
        if self.halted or self.risk["stopped"]:
            return

        hold = self.step * self.a.horizon
        if now + hold > cutoff:
            return  # exit would land after the cutoff
        slots = self.a.max_positions - len(self.trades)
        if slots <= 0:
            return
        news = {}
        if self.scanner is not None:
            table = self.scanner.get(now)
            if table.empty:
                self.log(event="data_error", note="scanner returned no stocks")
                return
            news = {r.symbol: (r.news_n, r.news_sent, r.headline) for r in table.itertuples()}
            if self.scanner.last_run == now:  # a fresh scan just ran
                self.log(event="scan", note=f"{len(table)} stocks: {', '.join(table.symbol.head(12))}"
                         f"{'...' if len(table) > 12 else ''}")
            candidates = [s for s in table.symbol if s not in self.trades]
        else:
            candidates = [s for s in self.a.symbols if s not in self.trades]
        if not candidates:
            return

        windows, ystamps, syms = [], [], []
        for sym in candidates:
            try:
                w = self.latest_window(sym, now)
            except Exception as e:  # noqa: BLE001
                self.log(event="data_error", symbol=sym, note=str(e))
                continue
            windows.append(w)
            ystamps.append(future_timestamps(w.index[-1], self.a.horizon, self.a.interval, self.a.session))
            syms.append(sym)
        if not syms:
            return
        paths = forecast_paths(self.predictor, windows, ystamps, self.a.horizon, self.a.paths)

        signals = []
        for sym, w, pc in zip(syms, windows, paths):
            last = float(w["close"].iloc[-1])
            rets = pc[:, -1] / last - 1
            exp_ret, p_up = float(rets.mean()), float((rets > 0).mean())
            side = None
            if p_up >= self.a.threshold and exp_ret > 2 * self.cost:
                side = "buy"
            elif self.a.allow_short and p_up <= 1 - self.a.threshold and exp_ret < -2 * self.cost:
                side = "sell"
            info = dict(symbol=sym, p_up=round(p_up, 2), exp_ret_bps=round(1e4 * exp_ret, 1), price=last)
            n_news, tone, headline = news.get(sym, (0, 0.0, ""))
            if side and self.a.news_filter != "off" and sym in news:
                sign = 1 if side == "buy" else -1
                if sign * tone < -0.2:
                    info["note"] = f"news disagrees (tone {tone:+.2f}): {headline[:80]}"
                    side = None
                elif self.a.news_filter == "require" and not (n_news and sign * tone > 0.2):
                    info["note"] = f"no recent news backing a {'long' if sign > 0 else 'short'} ({n_news} articles, tone {tone:+.2f})"
                    side = None
            if side is None:
                self.log(event="no_signal", **info)
                continue
            if n_news:
                info["note"] = f"news {n_news} articles, tone {tone:+.2f}: {headline[:80]}"
            edge = abs(exp_ret) - 2 * self.cost
            signals.append((edge, sym, side, last, info))

        signals.sort(key=lambda x: x[0], reverse=True)
        for rank, (edge, sym, side, last, info) in enumerate(signals):
            if rank >= slots:
                self.log(event="skip", **{**info, "note": f"max positions ({self.a.max_positions}) reached"})
                continue
            qty = math.floor(self.a.max_notional / last)
            if qty < 1:
                self.log(event="skip", **{**info, "note": "max-notional below one share"})
                continue
            if self.broker.position_qty(sym) != 0:
                self.log(event="skip", **{**info, "note": "account already holds a position in this symbol"})
                continue
            o = self.broker.order(sym, qty, side, last, self.extended)
            filled = int(float(o.get("filled_qty") or 0))
            if filled == 0:
                self.log(event="order_not_filled", side=side, qty=qty, **{**info, "note": o["status"]})
                continue
            qty = filled
            info["price"] = o.get("filled_avg_price")
            filled_at = now_et()  # forecasting many stocks can take a while; time the hold from the fill
            self.trades[sym] = {"qty": qty, "side": side, "entry": filled_at.isoformat(timespec="seconds"),
                                "exit_after": (filled_at + hold - timedelta(seconds=30)).isoformat()}
            self._save_state()
            self.log(event="entry", side=side, qty=qty, equity=equity, **info)

    def run(self):
        mode = "LIVE (real money)" if self.a.live else ("SIMULATED" if self.a.broker == "sim" else "ALPACA PAPER")
        what = (f"scan {self.a.universe_size} stocks -> top {self.a.shortlist}, news={self.a.news_filter}"
                if self.scanner else str(self.a.symbols))
        print(f"Kronos bot [{mode}] {what} {self.a.interval} session={self.a.session} model={self.a.model} "
              f"max {self.a.max_positions} positions "
              f"cost={self.a.cost_bps}bp horizon={self.a.horizon} "
              f"threshold={self.a.threshold} max ${self.a.max_notional}/position, "
              f"max daily loss ${self.a.max_daily_loss}, max all-time loss ${self.a.max_total_loss}", flush=True)
        if self.risk["stopped"]:
            print("All-time loss limit was reached earlier; not trading. "
                  "Run reset_loss_limit.bat to start over.", flush=True)
            return
        while True:
            try:
                clock = self.broker.clock()
                today = now_et().date()
                if self.day != today:
                    self.day, self.start_equity, self.halted = today, None, False
                if not clock["is_open"]:
                    if self.trades:
                        self.flatten("market closed")
                    if self.a.once:
                        return
                    nxt = datetime.fromisoformat(clock["next_open"]).astimezone(ET).replace(tzinfo=None)
                    print(f"Market closed; sleeping until {nxt}", flush=True)
                    time.sleep(min(max((nxt - now_et()).total_seconds(), 30), 3600))
                    continue
                self.on_bar()
                if self.risk["stopped"] and not self.trades:
                    print("All-time loss limit reached; the bot has stopped. "
                          "Run reset_loss_limit.bat to start over.", flush=True)
                    return
            except Exception as e:  # noqa: BLE001 - keep running, but log
                self.log(event="error", note=repr(e))
            if self.a.once:
                return
            # Sleep until just after the next bar closes.
            now = now_et()
            mins = INTERVAL_MINUTES[self.a.interval]
            nxt = now.replace(second=0, microsecond=0) + timedelta(minutes=mins - now.minute % mins)
            time.sleep(max((nxt - now).total_seconds() + 15, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbols", nargs="*", help="fixed symbols to trade (or use --scan)")
    ap.add_argument("--scan", action="store_true", help="scan ~1,000 stocks instead of a fixed list")
    ap.add_argument("--universe-size", type=int, default=1000)
    ap.add_argument("--shortlist", type=int, default=30, help="stocks forecast each bar in scan mode")
    ap.add_argument("--scan-refresh", type=int, default=30, help="minutes between full scans")
    ap.add_argument("--news-filter", default="agree", choices=["agree", "require", "off"])
    ap.add_argument("--max-positions", type=int, default=5)
    ap.add_argument("--interval", default="5m", choices=["1m", "2m", "5m", "15m", "30m"])
    ap.add_argument("--horizon", type=int, default=6, help="bars to hold each trade")
    ap.add_argument("--lookback", type=int, default=None)
    ap.add_argument("--paths", type=int, default=None, help="default 20, or 10 in scan mode")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--session", default="regular", choices=list(SESSIONS),
                    help="regular = 09:30-16:00 ET; extended = 04:00-20:00 ET (pre/after-hours)")
    ap.add_argument("--cost-bps", type=float, default=None,
                    help="assumed cost per side (default 1 regular, 3 extended)")
    ap.add_argument("--allow-short", action="store_true")
    ap.add_argument("--max-notional", type=float, default=1000.0, help="$ per position")
    ap.add_argument("--max-daily-loss", type=float, default=1000.0, help="$ loss that halts the day")
    ap.add_argument("--max-total-loss", type=float, default=1000.0,
                    help="$ loss since the bot first started that stops it for good")
    ap.add_argument("--risk-state", default="risk_state.json",
                    help="remembers the starting equity for --max-total-loss")
    ap.add_argument("--reset-loss-limit", action="store_true",
                    help="forget the all-time starting equity and exit")
    ap.add_argument("--model", default=None, choices=list(MODELS),
                    help="default: small for fixed symbols, mini (4x faster) in scan mode")
    ap.add_argument("--device", default=None)
    ap.add_argument("--broker", default="sim", choices=["sim", "alpaca"],
                    help="sim = local paper trading, no account needed (default)")
    ap.add_argument("--sim-account", default="sim_account.json")
    ap.add_argument("--live", action="store_true", help="trade REAL money (alpaca only)")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit (for testing)")
    ap.add_argument("--state", default="trader_state.json")
    ap.add_argument("--log", default="trader_log.csv")
    args = ap.parse_args()
    if args.reset_loss_limit:
        if os.path.exists(args.risk_state):
            os.remove(args.risk_state)
        sys.exit("All-time loss limit reset: it will count from the account's value when the bot next starts.")
    args.symbols = [s.upper() for s in args.symbols]
    if not args.symbols and not args.scan:
        sys.exit("Give symbols (e.g. SPY QQQ) or --scan.")
    if args.model is None:
        args.model = "mini" if args.scan else "small"
    if args.paths is None:
        args.paths = 10 if args.scan else 20
    if args.scan and args.lookback is None:
        args.lookback = 512  # keeps ~30 forecasts per bar fast enough on a CPU
    if args.cost_bps is None:  # spreads: SPY/QQQ ~1 bp; single stocks and after-hours wider
        args.cost_bps = (3.0 if args.scan else 1.0) if args.session == "regular" else (5.0 if args.scan else 3.0)

    if args.live and args.broker != "alpaca":
        sys.exit("--live only works with --broker alpaca.")
    if args.live:
        print("You are about to trade REAL money. Kronos has no proven edge; you can lose it.")
        if input("Type LIVE to continue: ").strip() != "LIVE":
            sys.exit("Aborted.")
    broker = (SimBroker(args.sim_account, args.interval, args.cost_bps, args.session)
              if args.broker == "sim" else Alpaca(live=args.live, session=args.session))
    acct = broker.account()
    print(f"Account {acct.get('account_number')} equity ${float(acct['equity']):,.2f} "
          f"buying power ${float(acct['buying_power']):,.2f}", flush=True)
    predictor, ctx = load_predictor(args.model, args.device)
    Bot(args, broker, predictor, ctx).run()


if __name__ == "__main__":
    main()
