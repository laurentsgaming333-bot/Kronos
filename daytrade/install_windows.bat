@echo off
REM Double-click once to install everything the bot needs.
cd /d "%~dp0.."
python -m pip install -r daytrade\requirements.txt
echo.
echo Done. Now double-click start_windows.bat
pause
