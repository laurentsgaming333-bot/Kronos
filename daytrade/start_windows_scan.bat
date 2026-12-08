@echo off
REM Double-click to start the bot in SCAN mode: ~1,000 stocks, news check, up to 5 positions,
REM $1,000 daily loss limit and $1,000 all-time loss limit. Simulated account (no real money).
cd /d "%~dp0.."
start "Kronos bot (scan)" cmd /k python daytrade\trader.py --scan --max-daily-loss 1000 --max-total-loss 1000
start "Kronos dashboard" cmd /k python daytrade\dashboard.py
timeout /t 5 /nobreak >nul
start "" http://localhost:8050
