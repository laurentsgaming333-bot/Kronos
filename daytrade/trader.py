"""Kronos intraday trading bot for US stocks/ETFs via Alpaca.

SIMULATED BY DEFAULT (--broker sim: local paper trading, no account needed).
--broker alpaca uses an Alpaca paper account; real money needs --live as well
and typing a confirmation.

Every bar (5 minutes by default) during regular hours:
  1. Close any trade that has been held `--horizon` bars.
  2. For each symbol with no open trade, sample `--paths` Kronos forecasts
     `--horizon` bars ahead. Buy if P(up) >= --threshold and the expected move
     beats round-trip costs (short the mirror case with --allow-short).
These are the same rules daytrade/backtest.py tests, so run that first.

Safety limits:
  --max-notional   dollars per position (default $1,000)
  --max-daily-loss stop trading and close everything once the account is down
                   this many dollars from the day's starting equity (default $100)
  No overnight positions: no new entries whose exit would be after 15:50 ET,
  and everything is closed at 15:50 ET.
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

from common import (INTERVAL_MINUTES, MODELS, fetch_bars, forecast_paths,
                    future_timestamps, load_predictor)

ET = ZoneInfo("America/New_York")
PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
LAST_EXIT = (15, 50)  # flatten and stop entering by 15:50 ET


def now_et():
    return datetime.now(ET).replace(tzinfo=None)


class Alpaca:
    def __init__(self, live=False):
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
        return self._req("GET", "/v2/clock")

    def position_qty(self, symbol):
        try:
            return float(self._req("GET", f"/v2/positions/{symbol}")["qty"])
        except RuntimeError as e:
            if "404" in str(e):
                return 0.0
            raise

    def market_order(self, symbol, qty, side):
        o = self._req("POST", "/v2/orders", json={
            "symbol": symbol, "qty": str(qty), "side": side, "type": "market", "time_in_force": "day"})
        # Wait briefly for the fill so we can log the price.
        for _ in range(20):
            o = self._req("GET", f"/v2/orders/{o['id']}")
            if o["status"] in ("filled", "canceled", "rejected", "expired"):
                break
            time.sleep(0.5)
        return o


class SimBroker:
    """Local paper trading: no account needed. Fills market orders at the latest
    completed bar's close plus --cost-bps slippage, and keeps cash/positions
    in a JSON file so the simulated account survives restarts."""

    def __init__(self, path, interval, cost_bps, start_cash=100000.0):
        self.path, self.interval, self.cost = path, interval, cost_bps / 1e4
        self.step = timedelta(minutes=INTERVAL_MINUTES[interval])
        if os.path.exists(path):
            with open(path) as f:
                self.st = json.load(f)
        else:
            self.st = {"cash": start_cash, "pos": {}}
            self._save()

    def _save(self):
        with open(self.path, "w") as f:
            json.dump(self.st, f, indent=2)

    def _price(self, sym):
        bars = fetch_bars(sym, self.interval)
        bars = bars[bars.index + self.step <= now_et()]
        return float(bars["close"].iloc[-1])

    def account(self):
        eq = self.st["cash"] + sum(q * self._price(s) for s, q in self.st["pos"].items() if q)
        return {"equity": eq, "buying_power": self.st["cash"], "account_number": "SIMULATED"}

    def clock(self):
        n = now_et()
        open_ = n.weekday() < 5 and (9, 30) <= (n.hour, n.minute) < (16, 0)
        nxt = n.replace(hour=9, minute=30, second=0, microsecond=0)
        while nxt <= n or nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return {"is_open": open_, "next_open": nxt.replace(tzinfo=ET).isoformat()}

    def position_qty(self, symbol):
        return float(self.st["pos"].get(symbol, 0))

    def market_order(self, symbol, qty, side):
        px = self._price(symbol) * (1 + self.cost if side == "buy" else 1 - self.cost)
        sign = 1 if side == "buy" else -1
        self.st["pos"][symbol] = self.st["pos"].get(symbol, 0) + sign * qty
        self.st["cash"] -= sign * qty * px
        self._save()
        return {"status": "filled", "side": side, "filled_avg_price": round(px, 4), "id": "sim"}


class Bot:
    def __init__(self, args, broker, predictor, ctx):
        self.a, self.broker, self.predictor = args, broker, predictor
        self.lookback = min(args.lookback or ctx, ctx)
        self.step = timedelta(minutes=INTERVAL_MINUTES[args.interval])
        self.cost = args.cost_bps / 1e4
        self.trades = self._load_state()  # symbol -> {qty, side, exit_after, entry}
        self.day = None
        self.start_equity = None
        self.halted = False

    # ---------- state & logging ----------
    def _load_state(self):
        if os.path.exists(self.a.state):
            with open(self.a.state) as f:
                return json.load(f)
        return {}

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
            o = self.broker.market_order(sym, qty, "sell" if t["side"] == "buy" else "buy")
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
        equity = float(self.broker.account()["equity"])
        if self.start_equity is None:
            self.start_equity = equity
            self.log(event="start_of_day", equity=equity)
        if not self.halted and equity - self.start_equity <= -self.a.max_daily_loss:
            self.halted = True
            self.log(event="HALT", equity=equity,
                     note=f"daily loss limit ${self.a.max_daily_loss} hit; closing all, no more trades today")
            self.flatten("daily loss limit")
        return equity

    def latest_window(self, sym, now):
        bars = fetch_bars(sym, self.a.interval)
        bars = bars[bars.index + self.step <= now]  # drop the bar still forming
        if len(bars) < self.lookback:
            raise RuntimeError(f"only {len(bars)} bars for {sym}, need {self.lookback}")
        w = bars.iloc[-self.lookback:]
        if now - (w.index[-1] + self.step) > 2 * self.step:
            raise RuntimeError(f"{sym} data is stale (last bar {w.index[-1]})")
        return w

    def on_bar(self):
        now = now_et()
        cutoff = now.replace(hour=LAST_EXIT[0], minute=LAST_EXIT[1], second=0, microsecond=0)
        equity = self.check_risk()

        for sym in list(self.trades):
            if now >= datetime.fromisoformat(self.trades[sym]["exit_after"]):
                self.close_trade(sym, "horizon reached")
        if now >= cutoff:
            self.flatten("end of day")
            return
        if self.halted:
            return

        hold = self.step * self.a.horizon
        if now + hold > cutoff:
            return  # exit would land after the cutoff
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
            ystamps.append(future_timestamps(w.index[-1], self.a.horizon, self.a.interval))
            syms.append(sym)
        if not syms:
            return
        paths = forecast_paths(self.predictor, windows, ystamps, self.a.horizon, self.a.paths)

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
            if side is None:
                self.log(event="no_signal", **info)
                continue
            qty = math.floor(self.a.max_notional / last)
            if qty < 1:
                self.log(event="skip", note="max-notional below one share", **info)
                continue
            if self.broker.position_qty(sym) != 0:
                self.log(event="skip", note="account already holds a position in this symbol", **info)
                continue
            o = self.broker.market_order(sym, qty, side)
            if o["status"] != "filled":
                self.log(event="order_not_filled", side=side, qty=qty, note=o["status"], **info)
                continue
            info["price"] = o.get("filled_avg_price")
            self.trades[sym] = {"qty": qty, "side": side, "entry": now.isoformat(timespec="seconds"),
                                "exit_after": (now + hold - timedelta(seconds=30)).isoformat()}
            self._save_state()
            self.log(event="entry", side=side, qty=qty, equity=equity, **info)

    def run(self):
        mode = "LIVE (real money)" if self.a.live else ("SIMULATED" if self.a.broker == "sim" else "ALPACA PAPER")
        print(f"Kronos bot [{mode}] {self.a.symbols} {self.a.interval} horizon={self.a.horizon} "
              f"threshold={self.a.threshold} max ${self.a.max_notional}/position, "
              f"max daily loss ${self.a.max_daily_loss}", flush=True)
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
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--interval", default="5m", choices=["1m", "2m", "5m", "15m", "30m"])
    ap.add_argument("--horizon", type=int, default=6, help="bars to hold each trade")
    ap.add_argument("--lookback", type=int, default=None)
    ap.add_argument("--paths", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--cost-bps", type=float, default=1.0)
    ap.add_argument("--allow-short", action="store_true")
    ap.add_argument("--max-notional", type=float, default=1000.0, help="$ per position")
    ap.add_argument("--max-daily-loss", type=float, default=100.0, help="$ loss that halts the day")
    ap.add_argument("--model", default="small", choices=list(MODELS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--broker", default="sim", choices=["sim", "alpaca"],
                    help="sim = local paper trading, no account needed (default)")
    ap.add_argument("--sim-account", default="sim_account.json")
    ap.add_argument("--live", action="store_true", help="trade REAL money (alpaca only)")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit (for testing)")
    ap.add_argument("--state", default="trader_state.json")
    ap.add_argument("--log", default="trader_log.csv")
    args = ap.parse_args()
    args.symbols = [s.upper() for s in args.symbols]

    if args.live and args.broker != "alpaca":
        sys.exit("--live only works with --broker alpaca.")
    if args.live:
        print("You are about to trade REAL money. Kronos has no proven edge; you can lose it.")
        if input("Type LIVE to continue: ").strip() != "LIVE":
            sys.exit("Aborted.")
    broker = (SimBroker(args.sim_account, args.interval, args.cost_bps) if args.broker == "sim"
              else Alpaca(live=args.live))
    acct = broker.account()
    print(f"Account {acct.get('account_number')} equity ${float(acct['equity']):,.2f} "
          f"buying power ${float(acct['buying_power']):,.2f}", flush=True)
    predictor, ctx = load_predictor(args.model, args.device)
    Bot(args, broker, predictor, ctx).run()


if __name__ == "__main__":
    main()
