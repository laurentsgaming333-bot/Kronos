@echo off
REM Double-click to start the SWING bot: SPY and QQQ, buys near the day's low a few
REM minutes before the close and sells the next day. $1,000 per position,
REM $1,000 daily and all-time loss limits. Simulated account (no real money).
REM Its dashboard opens at http://localhost:8051
cd /d "%~dp0.."
start "Swing bot" cmd /k python daytrade\swing.py SPY QQQ
start "Swing dashboard" cmd /k python daytrade\dashboard.py --port 8051 --title "Swing bot (SPY/QQQ)" --log swing_log.csv --state swing_state.json --sim-account swing_account.json --stale-minutes 0
timeout /t 5 /nobreak >nul
start "" http://localhost:8051
