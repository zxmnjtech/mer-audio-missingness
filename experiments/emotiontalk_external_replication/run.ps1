# Start in a NEW experiment folder under the original project with the six .py files and this entry point.
[CmdletBinding()]
param([string]$PythonExe='D:\Anaconda\envs\mer\python.exe')
$ErrorActionPreference='Stop'
$experimentDir=$PSScriptRoot
$env:PATH=(Join-Path (Split-Path $PythonExe) 'Library\bin')+';'+$env:PATH
$env:PYTHONIOENCODING='utf8'
$env:OPENBLAS_NUM_THREADS='2'
$env:OMP_NUM_THREADS='2'
function Invoke-Stage([string]$Program,[string[]]$Arguments) {
    $scriptPath=Join-Path $experimentDir $Program
    $timeStart=[DateTime]::UtcNow
    & $PythonExe -B $scriptPath @Arguments
    $code=$LASTEXITCODE
    $rec=[ordered]@{start_utc=$timeStart.ToString('o');end_utc=[DateTime]::UtcNow.ToString('o');program=$PythonExe;script=$scriptPath;arguments=$Arguments;exit_code=$code}
    ($rec | ConvertTo-Json -Compress) | Add-Content -LiteralPath (Join-Path $experimentDir 'driver_commands.jsonl') -Encoding UTF8
    if ($code -ne 0) {throw "Step $Program failed, exit $code"}
}
if (Test-Path -LiteralPath (Join-Path $experimentDir 'results\evaluation.json')) {throw 'Completed release: create a new sibling result directory before reproducing.'}
if (-not (Test-Path -LiteralPath (Join-Path $experimentDir 'design_lock.json'))) {Invoke-Stage 'design.py' @()}
if (-not (Test-Path -LiteralPath (Join-Path $experimentDir 'construction\split_lock.json'))) {Invoke-Stage 'construct.py' @('manifest')}
if (-not (Test-Path -LiteralPath (Join-Path $experimentDir 'trusted_features\SUCCESS.json'))) {Invoke-Stage 'construct.py' @('extract')}
if (-not (Test-Path -LiteralPath (Join-Path $experimentDir 'construction\deliveries.json'))) {Invoke-Stage 'construct.py' @('deliver')}
Invoke-Stage 'pipeline.py' @()
if (-not (Test-Path -LiteralPath (Join-Path $experimentDir 'predictions_frozen.json'))) {Invoke-Stage 'infer.py' @()}
Invoke-Stage 'score.py' @()
