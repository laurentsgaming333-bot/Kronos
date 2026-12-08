# Kronos for US intraday trading (SPY, QQQ, ...)

Two scripts that run the pretrained Kronos models on Yahoo Finance intraday bars
(regular hours, New York time). Weights download from Hugging Face on first run.

```bash
pip install torch einops huggingface_hub safetensors tqdm pandas yfinance
```

## 1. Live forecast

```bash
python daytrade/forecast.py SPY QQQ IWM DIA --interval 5m --horizon 6 --paths 30
```

For each ticker: last close, median forecast close `horizon` bars ahead, 10-90%
range across sampled paths, expected return and `p_up` (share of sampled paths
that end above the last close).

## 2. Walk-forward backtest (run this before trading on it)

```bash
python daytrade/backtest.py SPY --interval 5m --days 20 --horizon 6 --step 6 --cost-bps 1
```

Every `step` bars, Kronos sees only past data and forecasts `horizon` bars ahead.
It goes long when `p_up >= --threshold` and the expected move beats round-trip
costs (`--allow-short` adds the mirror image). Trades are held `horizon` bars and
never overnight. Results are compared with `always_long` and a simple `momentum`
rule over the same windows, with a t-stat so you can tell an edge from luck.
Per-decision rows go to `backtest_<SYMBOL>_<interval>.csv`.

Notes
- Yahoo limits: 1m data covers the last 7 days, 2m-30m the last 60 days.
  Use `--csv file.csv` for your own data (timestamp + open/high/low/close/volume).
- `--model mini|small|base`: mini allows 2048 bars of context, small and base allow 512.
- CPU is slow: backtest cost is decisions × paths forecasts. Start with
  `--days 5 --paths 10`, and use a GPU (`--device cuda:0`) for real runs.
- Entries assume a fill at the signal bar's close. `--cost-bps` should cover
  spread and slippage.

## Trading hours (`--session`)

Since Dec 2026, Nasdaq and NYSE Arca trade 23 hours a day on weekdays. The
scripts (`trader.py`, `backtest.py`, `forecast.py`, `dashboard.py`) take:

- `--session regular` (default): 09:30-16:00 ET.
- `--session extended`: 04:00-20:00 ET (pre-market, regular and after-hours).
  Yahoo reports no volume outside regular hours, so in this mode the model
  sees prices only. Brokers only take limit orders outside regular hours, so
  the bot sends limit orders up to 0.2% through the last price and cancels
  any not filled within ~10 s (an unfilled exit is retried next bar). Spreads
  are wider, so the default cost assumption is 3 bp per side instead of 1.
  Everything is closed by 19:50 ET. On Windows, double-click
  `start_windows_extended.bat`.
- The overnight session (21:00-04:00 ET) isn't supported: Yahoo has no data for
  it, so the bot would be trading blind.


## Scan mode: ~1,000 stocks with a news check

```bash
python daytrade/trader.py --scan
```

On Windows, double-click `start_windows_scan.bat`. Every 30 minutes the bot
scans the ~1,000 largest liquid US stocks (Yahoo screener, refreshed daily),
keeps the 30 most unusually active today (volume vs usual × size of the
move), and reads their last 24 hours of Yahoo Finance headlines. Only
articles actually about the stock count, and their tone is scored with
FinBERT, a model trained on financial news (VADER is the fallback if
`transformers` isn't installed). Every bar, Kronos-mini forecasts those 30
stocks. The bot enters the best `--max-positions` (default 5) signals, ranked
by expected profit after costs, and skips any trade the news contradicts
(`--news-filter agree`). Use `--news-filter require` to trade only with
supporting news. The daily loss limit defaults to $1,000. Single stocks have
wider spreads than SPY, so costs default to 3 bp per side in scan mode.
`python daytrade/scanner.py` runs just the scan and prints the shortlist.

Real-money note: US brokers flag accounts under $25,000 that make more than
3 day trades in 5 business days (the pattern day trader rule).

## 3. Trading bot

`daytrade/trader.py` trades the same rules as the backtest, live. It must run
on your own computer or a server for the whole trading day.

**Simulated paper trading (default, no account needed):**

```bash
python daytrade/trader.py SPY QQQ
```

It fills orders at the latest bar's close plus `--cost-bps` slippage and keeps a
fake $100k account in `sim_account.json`.

**Alpaca** (paper account, or real money with `--live`):

```bash
export ALPACA_KEY_ID=...  ALPACA_SECRET_KEY=...
python daytrade/trader.py SPY QQQ --broker alpaca
```

**Robinhood:** Robinhood has no official API for stocks that a script like
this can call. Unofficial libraries log in as you and go against Robinhood's
terms, so the bot doesn't use them.

Each bar it closes trades that have been held `--horizon` bars, then forecasts
and enters new ones. Safety limits:

- `--max-notional`: dollars per position (default $1,000)
- `--max-daily-loss`: once account equity drops this many dollars below the
  day's start, it closes everything and stops for the day (default $1,000)
- `--max-total-loss`: once equity is this many dollars below where it was the
  first time the bot ran, it closes everything and stops for good (default
  $1,000). The starting value is kept in `risk_state.json`; double-click
  `reset_loss_limit.bat` (or run `trader.py --reset-loss-limit`) to start over.
  Before either limit fires, the bot re-reads the account to make sure one bad
  price quote didn't cause it.
- no overnight positions: no entries after about 15:20 ET (with a 30-minute
  hold) and everything is closed by 15:50 ET
- it only closes positions it opened itself (tracked in `trader_state.json`)

**Live dashboard:** in a second terminal, from the same folder, run
`python daytrade/dashboard.py` and open http://localhost:8050. It shows today's
and all-time P&L, a P&L chart, open positions, the latest signal for each
symbol, every closed trade, and warnings (a stopped bot or a loss-limit halt).
It refreshes every 10 seconds and only reads local files. Add `--host 0.0.0.0`
to open it from your phone on the same Wi-Fi, at your computer's IP address
on port 8050.

Every decision goes to `trader_log.csv`; `python daytrade/report.py` summarizes
the trades, daily P&L and any warnings. Paper trade for several weeks and
compare the log with the backtest before risking real money.

## Swing bot (SPY/QQQ, holds overnight)

Day trading SPY and QQQ has earned about nothing for 30 years: their gains come
overnight (see `classic_strategies.py` and `results/classic_strategies.txt`).
`swing.py` trades a rule that held up on unseen years instead: a few minutes
before the 16:00 ET close, if a symbol is trading in the bottom 20% of its day's
range (IBS < 0.2), buy it and hold overnight; sell at the next close unless it
closes near its low again. On 2015+ data this made about 5%/yr on SPY and 11%/yr
on QQQ after costs, with smaller drops than holding, but **less than simply
buying and holding** them.

Windows: double-click `daytrade\start_windows_swing.bat` (dashboard at
http://localhost:8051). Simulated by default, with the same $1,000 daily and
all-time loss limits. Most days it does nothing: it trades only when SPY or QQQ
closes near its low.
