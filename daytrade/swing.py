"""Swing bot: "buy near the day's low, sell the next day" on SPY and QQQ.

SIMULATED BY DEFAULT, like trader.py (same --broker / --live options).

Rule (tested in classic_strategies.py; on 2015+ data it made ~5%/yr on SPY
and ~11%/yr on QQQ after costs, less than simply holding them):
  Once a day, a few minutes before the 16:00 ET close, for each symbol:
    IBS = (price - day's low) / (day's high - day's low)
    IBS < --ibs (0.2)  -> hold it overnight (buy if not already holding)
    otherwise          -> don't hold it (sell if holding)
Trades are held overnight, so they don't count as day trades.

Same loss limits as trader.py: --max-daily-loss and --max-total-loss ($1,000 each).
Logs to swing_log.csv; watch it with start_windows_swing.bat.
"""
import argparse
import os
import sys
import time
from datetime import timedelta

from common import fetch_bars
from trader import Alpaca, Bot, SimBroker, now_et

DECIDE_AT = (15, 55)  # ET; decisions are made once a day from here until 16:00


class SwingBot(Bot):
    def __init__(self, args, broker):  # noqa: D107 - no Kronos model needed
        self.a, self.broker = args, broker
        self.extended = False
        self.trades = self._load_state()
        self.day, self.start_equity, self.halted = None, None, False
        self.risk = self._load_risk()
        self.decided = None

    def ibs(self, sym, now):
        bars = fetch_bars(sym, "5m")
        bars = bars[bars.index.date == now.date()]
        if bars.empty:
            raise RuntimeError(f"no bars for {sym} today")
        hi, lo, last = float(bars["high"].max()), float(bars["low"].min()), float(bars["close"].iloc[-1])
        return (last - lo) / (hi - lo) if hi > lo else 0.5, last

    def on_bar(self):
        now = now_et()
        self.check_risk()
        if self.halted or self.risk["stopped"]:
            return
        if (now.hour, now.minute) < DECIDE_AT or self.decided == now.date():
            return
        self.decided = now.date()
        for sym in self.a.symbols:
            try:
                ibs, last = self.ibs(sym, now)
            except Exception as e:  # noqa: BLE001
                self.log(event="data_error", symbol=sym, note=str(e))
                continue
            want = ibs < self.a.ibs
            info = dict(symbol=sym, price=last, note=f"IBS {ibs:.2f} (buy below {self.a.ibs})")
            if sym in self.trades:
                if want:
                    self.log(event="hold", **{**info, "note": info["note"] + "; keep holding"})
                    self.trades[sym]["exit_after"] = (now + timedelta(days=1)).isoformat()
                    self._save_state()
                else:
                    self.close_trade(sym, f"next-day exit, IBS {ibs:.2f}")
                continue
            if not want:
                self.log(event="no_signal", **info)
                continue
            qty = int(self.a.max_notional // last)
            if qty < 1 or self.broker.position_qty(sym) != 0:
                self.log(event="skip", **{**info, "note": "max-notional below one share or already held"})
                continue
            o = self.broker.order(sym, qty, "buy", last, False)
            filled = int(float(o.get("filled_qty") or 0))
            if not filled:
                self.log(event="order_not_filled", side="buy", qty=qty, **{**info, "note": o["status"]})
                continue
            self.trades[sym] = {"qty": filled, "side": "buy", "entry": now.isoformat(timespec="seconds"),
                                "exit_after": (now + timedelta(days=1)).isoformat()}
            self._save_state()
            self.log(event="entry", side="buy", qty=filled, **{**info, "price": o.get("filled_avg_price")})

    def run(self):
        mode = "LIVE (real money)" if self.a.live else ("SIMULATED" if self.a.broker == "sim" else "ALPACA PAPER")
        print(f"Swing bot [{mode}] {self.a.symbols}: buy if IBS < {self.a.ibs} near the close, "
              f"${self.a.max_notional}/position, max daily loss ${self.a.max_daily_loss}, "
              f"max all-time loss ${self.a.max_total_loss}", flush=True)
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
                if clock["is_open"]:
                    self.on_bar()
                    if self.risk["stopped"] and not self.trades:
                        print("All-time loss limit reached; the bot has stopped.", flush=True)
                        return
                if self.a.once:
                    return
            except Exception as e:  # noqa: BLE001 - keep running, but log
                self.log(event="error", note=str(e))
            time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbols", nargs="*", default=["SPY", "QQQ"])
    ap.add_argument("--ibs", type=float, default=0.2)
    ap.add_argument("--max-notional", type=float, default=1000.0, help="$ per position")
    ap.add_argument("--max-daily-loss", type=float, default=1000.0)
    ap.add_argument("--max-total-loss", type=float, default=1000.0)
    ap.add_argument("--broker", default="sim", choices=["sim", "alpaca"])
    ap.add_argument("--sim-account", default="swing_account.json")
    ap.add_argument("--cost-bps", type=float, default=1.0)
    ap.add_argument("--live", action="store_true", help="trade REAL money (alpaca only)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--state", default="swing_state.json")
    ap.add_argument("--log", default="swing_log.csv")
    ap.add_argument("--risk-state", default="swing_risk.json")
    ap.add_argument("--reset-loss-limit", action="store_true")
    args = ap.parse_args()
    args.symbols = [s.upper() for s in args.symbols]
    if args.reset_loss_limit:
        if os.path.exists(args.risk_state):
            os.remove(args.risk_state)
        sys.exit("Swing bot all-time loss limit reset.")
    if args.live:
        if args.broker != "alpaca":
            sys.exit("--live needs --broker alpaca")
        if input("Type LIVE to trade real money: ").strip() != "LIVE":
            sys.exit("Not confirmed.")
        broker = Alpaca(live=True)
    elif args.broker == "alpaca":
        broker = Alpaca()
    else:
        broker = SimBroker(args.sim_account, "5m", args.cost_bps)
    SwingBot(args, broker).run()


if __name__ == "__main__":
    main()
