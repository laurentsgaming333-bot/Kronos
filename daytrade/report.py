"""Summarize the trading bot's results from trader_log.csv.

    python daytrade/report.py                 # all days
    python daytrade/report.py --log my_log.csv

Shows each completed trade with its profit, a per-day summary and totals.
"""
import argparse
import json
import os

import pandas as pd


def pair_trades(log):
    """Match entries to exits. Returns (completed trades list, {symbol: open entry row})."""
    trades, open_ = [], {}
    for _, r in log.iterrows():
        if r["event"] == "entry":
            open_[r["symbol"]] = r
        elif r["event"] == "exit" and r["symbol"] in open_:
            e = open_.pop(r["symbol"])
            sign = 1 if e["side"] == "buy" else -1
            pnl = sign * (float(r["price"]) - float(e["price"])) * float(e["qty"])
            trades.append({"date": e["time"].date(), "symbol": r["symbol"],
                           "side": "long" if sign == 1 else "short", "qty": int(e["qty"]),
                           "entry_time": e["time"].strftime("%H:%M"), "entry": round(float(e["price"]), 2),
                           "exit_time": r["time"].strftime("%H:%M"), "exit": round(float(r["price"]), 2),
                           "p_up": e["p_up"], "pnl_$": round(pnl, 2),
                           "why_exit": str(r["note"]).split(";")[0],
                           "exit_ts": r["time"].isoformat()})

    return trades, open_


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="trader_log.csv")
    ap.add_argument("--sim-account", default="sim_account.json")
    args = ap.parse_args()

    if not os.path.exists(args.log):
        raise SystemExit(f"No log at {args.log}. Run the bot from this folder first.")
    log = pd.read_csv(args.log, parse_dates=["time"])

    trades, open_ = pair_trades(log)

    pd.set_option("display.width", 200)
    if not trades:
        print("No completed trades yet.")
    else:
        t = pd.DataFrame(trades).drop(columns="exit_ts")
        print("TRADES")
        print(t.to_string(index=False))
        daily = t.groupby("date").agg(trades=("pnl_$", "size"),
                                      wins=("pnl_$", lambda x: int((x > 0).sum())),
                                      pnl_usd=("pnl_$", "sum")).round(2)
        print("\nBY DAY")
        print(daily.to_string())
        print(f"\nTOTAL: {len(t)} trades, win rate {100 * (t['pnl_$'] > 0).mean():.0f}%, "
              f"P&L ${t['pnl_$'].sum():,.2f}")

    errors = log[log["event"].isin(["error", "data_error", "HALT", "order_not_filled"])]
    if len(errors):
        print(f"\nWARNINGS ({len(errors)}):")
        print(errors[["time", "event", "symbol", "note"]].tail(10).to_string(index=False))
    if open_:
        print(f"\nStill open: {', '.join(open_)}")

    if os.path.exists(args.sim_account):
        with open(args.sim_account) as f:
            acct = json.load(f)
        print(f"\nSimulated account: cash ${acct['cash']:,.2f}, positions {({k: v for k, v in acct['pos'].items() if v}) or 'none'} "
              f"(started with $100,000.00)")


if __name__ == "__main__":
    main()
