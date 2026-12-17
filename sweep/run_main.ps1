$ErrorActionPreference = 'Stop'
# 把完整命令先落盘成 bat（含重定向），再让 hr.vbs 无窗执行它
$tmp  = 'C:\Users\email\AppData\Local\Temp\sweep_main2.cmd'
$py   = 'C:\Users\email\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe'
$dir  = 'D:\AGENTW~1\204700~1\num\sweep'
$cs   = '0,0.25,0.5,1,1.5,2,3,4,6,8'
$lines = @(
  '@echo off',
  'set MPLBACKEND=Agg',
  'set PYTHONIOENCODING=utf-8',
  "`"$py`" `"$dir\runner_detached.py`" --cmax $cs --n 128 --l 128 --tend 200 --tmo 900 >> `"$dir\main_run.log`" 2>&1",
  "echo EXITCODE %ERRORLEVEL% %DATE% %TIME% >> `"$dir\main_run.log`""
)
Set-Content -Path $tmp -Value $lines -Encoding ascii
Start-Process -FilePath 'wscript.exe' -WindowStyle Hidden -ArgumentList @(
  '//nologo', 'D:\AgentWork\20261119_full_upgrade\hr.vbs', "`"$tmp`"")
"$((Get-Date -Format 'o')) launched via bat: $tmp" | Add-Content -Path "$dir\runner_launch.log"
