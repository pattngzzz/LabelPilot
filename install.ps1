param(
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [string]$PythonExe,
    [switch]$BaseOnly,
    [switch]$DryRun,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$transcriptStarted = $false
try {
    . (Join-Path $PSScriptRoot 'scripts\bootstrap_python.ps1')
    if (-not $DryRun -and -not $CheckOnly) {
        $logDirectory = Join-Path $PSScriptRoot 'data\install-logs'
        [IO.Directory]::CreateDirectory($logDirectory) | Out-Null
        Start-Transcript -LiteralPath (Join-Path $logDirectory ('bootstrap-' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '.log')) | Out-Null
        $transcriptStarted = $true
    }
    $dependencyStages = if ($BaseOnly) { 1 } else { 3 }
    Write-Host ('[0/' + $dependencyStages + '] Checking Python 3.11 (64 bit), pip, venv and Tk...')
    $PythonExe = Resolve-LPPython311 -Root $PSScriptRoot -Preferred $PythonExe -DryRun:$DryRun -CheckOnly:$CheckOnly
    $arguments = @((Join-Path $PSScriptRoot 'scripts\install_dependencies.py'), '--device', $Device)
    if ($BaseOnly) { $arguments += '--base-only' }
    if ($DryRun) { $arguments += '--dry-run' }
    if ($CheckOnly) { $arguments += '--check-only' }
    if (-not $PythonExe -and $DryRun) {
        Write-Host ('[PLAN] Continue with the dependency installer after Python is available: ' + ($arguments -join ' '))
        exit 0
    }
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
    & $PythonExe -X utf8 @arguments
    exit $LASTEXITCODE
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    if ($transcriptStarted) { Stop-Transcript | Out-Null }
}
