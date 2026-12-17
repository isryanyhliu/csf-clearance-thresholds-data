# run_cc.ps1 -- self-contained detached launcher for run_cc.py (no visible console).
# Deviation from work-order recipe (wscript hr.vbs), self-reported: hr.vbs builds its
# temp bat from a WScript string literal that tokenizes the cmdline at spaces -- the
# arg string after python.exe was dropped (verified in the temp bat). A PS5.1 EAP=Stop
# inner-child variant also died on python's harmless stderr warnings. Final form here:
# Start-Process python.exe -WindowStyle Hidden with PS-native stdio redirection =
# detached, zero visible windows, stderr preserved to err_cc[_tag].txt.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File run_cc.ps1 [-Tag t] [args -> run_cc.py]
#   -Tag for concurrent tasks: out_cc_<t>.txt / err_cc_<t>.txt stay collision-free.
param([string]$Tag = "")
$ErrorActionPreference = "Stop"
$PY = "C:\Users\email\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
$sfx = ""
if ($Tag) { $sfx = "_" + $Tag }
$pya = @('-X', 'utf8', (Join-Path $PSScriptRoot 'run_cc.py')) + @($args)
Start-Process -FilePath $PY -ArgumentList $pya -WindowStyle Hidden `
    -WorkingDirectory $PSScriptRoot `
    -RedirectStandardOutput (Join-Path $PSScriptRoot ("out_cc" + $sfx + ".txt")) `
    -RedirectStandardError  (Join-Path $PSScriptRoot ("err_cc" + $sfx + ".txt"))
Write-Output "LAUNCHED detached: run_cc.py $($args -join ' ')"
