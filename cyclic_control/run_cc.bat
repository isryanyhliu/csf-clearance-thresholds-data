@echo off
rem run_cc.bat -- entry point; real work is in run_cc.ps1 (detached hidden launcher;
rem wscript hr.vbs was tried first and dropped cmdline args after python.exe -- see run_cc.ps1 header).
set PS=powershell.exe
if exist "%WINDIR%\System32\WindowsPowerShell\v1.0\powershell.exe" set PS=%WINDIR%\System32\WindowsPowerShell\v1.0\powershell.exe
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_cc.ps1" %*
