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

## 3. Trading bot (Alpaca, paper by default)

`daytrade/trader.py` trades the same rules as the backtest, live, through
[Alpaca](https://alpaca.markets). It must run on your own computer or a server
for the whole trading day.

```bash
pip install requests
export ALPACA_KEY_ID=your_paper_key
export ALPACA_SECRET_KEY=your_paper_secret
python daytrade/trader.py SPY QQQ --max-notional 1000 --max-daily-loss 100
```

Each bar it closes trades that have been held `--horizon` bars, then forecasts
and enters new ones. Safety limits:

- `--max-notional`: dollars per position (default $1,000)
- `--max-daily-loss`: once account equity drops this many dollars below the
  day's start, it closes everything and stops for the day (default $100)
- no overnight positions: no entries after about 15:20 ET (with a 30-minute
  hold) and everything is closed by 15:50 ET
- it only closes positions it opened itself (tracked in `trader_state.json`)

Every decision goes to `trader_log.csv`. Paper trade for several weeks and
compare the log with the backtest before considering `--live`, which trades
real money and asks you to type `LIVE` to confirm.
