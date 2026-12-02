@echo off
REM Double-click to start the Kronos paper-trading bot and its dashboard.
cd /d "%~dp0.."
start "Kronos bot" cmd /k python daytrade\trader.py SPY QQQ
start "Kronos dashboard" cmd /k python daytrade\dashboard.py
timeout /t 5 /nobreak >nul
start "" http://localhost:8050
