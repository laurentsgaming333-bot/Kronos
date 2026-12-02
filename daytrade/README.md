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
