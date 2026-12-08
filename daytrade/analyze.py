"""Score many trading rules on saved Kronos forecasts, with an honest holdout.

    python daytrade/analyze.py ../results/fc_SPY_60m_regular_mini.npz [more.npz ...]

Each file comes from daytrade/research.py. Days are split by date: the first
--train fraction picks the rules, the rest (never seen while choosing) is
the test. Trades are taken one at a time per symbol, like the bot: no new
entry while a trade is open, and every trade exits within the same session.

A rule is:
  horizon h   hold for h bars
  mode        follow the forecast, or fade it (trade the opposite way)
  sides       long only, short only, or both
  threshold   minimum share of sampled paths agreeing on the direction
"""
import argparse
import itertools

import numpy as np
import pandas as pd


def load(path):
    z = np.load(path, allow_pickle=False)
    times = pd.to_datetime(z["times"])
    entry, actual, fc = z["entry"], z["actual"], z["forecast"]  # fc: (N, paths, H)
    ret_fc = fc / entry[:, None, None] - 1
    return {
        "symbol": str(z["symbol"]), "times": times, "day": np.array(times.date),
        "entry": entry, "act_ret": actual / entry[:, None] - 1,
        "p_up": (ret_fc > 0).mean(axis=1),  # (N, H)
        "exp": ret_fc.mean(axis=1),  # (N, H)
    }


def simulate(d, mask, h, side_of, cost):
    """Walk decisions in time order; enter when flat and the rule fires."""
    pnl, t_idx = [], []
    busy_until = -1
    for i in np.flatnonzero(mask):
        if i <= busy_until:
            continue
        r = d["act_ret"][i, h - 1]
        if np.isnan(r):  # exit would be after the close
            continue
        s = side_of[i]
        pnl.append(s * r - 2 * cost)
        t_idx.append(i)
        busy_until = i + h - 1  # decisions are one bar apart (step 1)
    return np.array(pnl), np.array(t_idx, dtype=int)


def stats(p):
    if len(p) == 0:
        return dict(n=0, win=np.nan, bps=np.nan, t=np.nan, total=np.nan)
    sd = p.std(ddof=1) if len(p) > 1 else np.nan
    return dict(n=len(p), win=100 * (p > 0).mean(), bps=1e4 * p.mean(),
                t=p.mean() / (sd / np.sqrt(len(p))) if sd and sd > 0 else np.nan, total=100 * p.sum())


def rule_signal(d, h, mode, sides, thr):
    pu, ex = d["p_up"][:, h - 1], d["exp"][:, h - 1]
    long_ = (pu >= thr) & (ex > 0)
    short = (pu <= 1 - thr) & (ex < 0)
    side = np.where(long_, 1, np.where(short, -1, 0))
    if mode == "fade":
        side = -side
    if sides == "long":
        side = np.where(side > 0, side, 0)
    elif sides == "short":
        side = np.where(side < 0, side, 0)
    return side


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--train", type=float, default=0.6, help="fraction of days used to choose rules")
    ap.add_argument("--cost-bps", type=float, default=1.0)
    ap.add_argument("--min-trades", type=int, default=40, help="ignore rules with fewer train trades")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    cost = args.cost_bps / 1e4
    pd.set_option("display.width", 220)

    for path in args.files:
        d = load(path)
        days = sorted(set(d["day"]))
        cut = days[int(len(days) * args.train)]
        train, test = d["day"] < cut, d["day"] >= cut
        H = d["p_up"].shape[1]
        print(f"\n=== {d['symbol']} ({path}) ===")
        print(f"{len(d['day'])} decisions over {len(days)} days. Train {days[0]}..{cut} "
              f"({train.sum()}), test {cut}..{days[-1]} ({test.sum()}). Cost {args.cost_bps} bp/side.")

        # Forecast quality, before any rule.
        q = []
        for h in range(1, H + 1):
            ok = ~np.isnan(d["act_ret"][:, h - 1])
            e, a = d["exp"][ok, h - 1], d["act_ret"][ok, h - 1]
            q.append({"h": h, "n": ok.sum(), "dir_hit_%": round(100 * np.mean(np.sign(e) == np.sign(a)), 1),
                      "corr": round(np.corrcoef(e, a)[0, 1], 3)})
        print("\nForecast quality (all days):")
        print(pd.DataFrame(q).to_string(index=False))

        rows = []
        grid = itertools.product(range(1, H + 1), ["follow", "fade"], ["long", "short", "both"],
                                 [0.5, 0.625, 0.75, 0.875, 1.0])
        for h, mode, sides, thr in grid:
            side = rule_signal(d, h, mode, sides, thr)
            r = {"h": h, "mode": mode, "sides": sides, "thr": thr}
            for name, m in (("tr", train), ("te", test)):
                p, _ = simulate(d, m & (side != 0), h, side, cost)
                s = stats(p)
                r.update({f"{name}_{k}": v for k, v in s.items()})
            rows.append(r)
        res = pd.DataFrame(rows)
        n_rules = len(res)
        eligible = res[res["tr_n"] >= args.min_trades].sort_values("tr_bps", ascending=False)

        # Baselines on the test period: always long / always short, same holds.
        base = []
        for h in range(1, H + 1):
            for nm, sgn in (("always_long", 1), ("always_short", -1)):
                side = np.full(len(d["day"]), sgn)
                s = stats(simulate(d, test, h, side, cost)[0])
                base.append({"baseline": nm, "h": h, **{f"te_{k}": v for k, v in s.items()}})
        base = pd.DataFrame(base)

        cols = ["h", "mode", "sides", "thr", "tr_n", "tr_win", "tr_bps", "tr_t", "te_n", "te_win", "te_bps", "te_t"]
        print(f"\nTop {args.top} of {n_rules} rules, ranked on TRAIN avg profit/trade (bp, after costs):")
        print(eligible[cols].head(args.top).round(2).to_string(index=False))
        best = eligible.iloc[0]
        print(f"\nChosen rule (best on train): hold {int(best.h)} bars, {best['mode']}, {best.sides}, "
              f"thr {best.thr}")
        print(f"  TRAIN: {int(best.tr_n)} trades, win {best.tr_win:.1f}%, {best.tr_bps:+.2f} bp/trade, t={best.tr_t:.2f}")
        print(f"  TEST : {int(best.te_n)} trades, win {best.te_win:.1f}%, {best.te_bps:+.2f} bp/trade, t={best.te_t:.2f}")
        top = eligible.head(args.top)
        print(f"  Top-{args.top} train rules on TEST: median {top.te_bps.median():+.2f} bp/trade, "
              f"{(top.te_bps > 0).sum()}/{len(top)} profitable")
        print(f"  Share of ALL {len(eligible)} eligible rules profitable on test: "
              f"{100 * (eligible.te_bps > 0).mean():.0f}%")
        print("\nTest-period baselines:")
        print(base.round(2).to_string(index=False))
        res.to_csv(path.replace(".npz", "_rules.csv"), index=False)


if __name__ == "__main__":
    main()
