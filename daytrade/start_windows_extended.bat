@echo off
REM Double-click to start the bot for pre-market, regular and after-hours (4:00 AM - 8:00 PM ET).
cd /d "%~dp0.."
start "Kronos bot (extended hours)" cmd /k python daytrade\trader.py SPY QQQ --session extended
start "Kronos dashboard" cmd /k python daytrade\dashboard.py --session extended
timeout /t 5 /nobreak >nul
start "" http://localhost:8050
