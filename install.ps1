param(
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [string]$PythonExe,
    [switch]$BaseOnly,
    [switch]$DryRun,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
try {
    if (-not $PythonExe) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $PythonExe = & py -3.11 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -ne 0) { $PythonExe = $null }
        }
        if (-not $PythonExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
            $PythonExe = (Get-Command python).Source
        }
    }
    if (-not $PythonExe) { throw 'Install Python 3.11 (64 bit), then run install.cmd again.' }
    $arguments = @((Join-Path $PSScriptRoot 'scripts\install_dependencies.py'), '--device', $Device)
    if ($BaseOnly) { $arguments += '--base-only' }
    if ($DryRun) { $arguments += '--dry-run' }
    if ($CheckOnly) { $arguments += '--check-only' }
    & $PythonExe @arguments
    exit $LASTEXITCODE
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
