# run_chain.ps1 -- sequential detached chain: order1 -> a98sym -> sea.
# Why: results_cc.csv is appended by one process at a time (no cross-process row race),
# one launch, DONE_CC_<task>.txt per stage for incremental polling.
$ErrorActionPreference = "Stop"
$PY = "C:\Users\email\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
foreach ($task in @('order1', 'a98sym', 'sea')) {
    $pya = @('-X', 'utf8', (Join-Path $PSScriptRoot 'run_cc.py'), '--task', $task)
    Start-Process -FilePath $PY -ArgumentList $pya -WindowStyle Hidden -Wait `
        -WorkingDirectory $PSScriptRoot `
        -RedirectStandardOutput (Join-Path $PSScriptRoot ("out_cc_" + $task + ".txt")) `
        -RedirectStandardError  (Join-Path $PSScriptRoot ("err_cc_" + $task + ".txt"))
}
"DONE_CHAIN " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss") |
    Out-File -FilePath (Join-Path $PSScriptRoot "DONE_CHAIN.txt") -Encoding ascii
