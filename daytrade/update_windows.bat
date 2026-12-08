@echo off
REM Double-click to download the newest version of the bot and copy it over this folder.
REM Your trade logs and simulated accounts are kept. Close the bot windows first.
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -Command "$z=\"$env:TEMP\kronos.zip\"; $d=\"$env:TEMP\kronos_new\"; Invoke-WebRequest 'https://github.com/laurentsgaming333-bot/Kronos/archive/refs/heads/claude/elegant-ritchie-xmy3sh.zip' -OutFile $z; if (Test-Path $d) { Remove-Item $d -Recurse -Force }; Expand-Archive $z $d -Force; Copy-Item \"$d\Kronos-claude-elegant-ritchie-xmy3sh\*\" . -Recurse -Force; Remove-Item $z, $d -Recurse -Force; Write-Host 'Updated.'"
pause
