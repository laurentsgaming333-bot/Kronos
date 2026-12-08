@echo off
REM Clears the all-time $1,000 loss limit so the bot can trade again.
REM Only do this if you understand why it lost that much.
cd /d "%~dp0.."
python daytrade\trader.py --reset-loss-limit
python daytrade\swing.py --reset-loss-limit
pause
