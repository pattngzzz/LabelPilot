# Official full Windows x64 installer. Later 3.11 releases are source-only.
# https://www.python.org/downloads/release/python-3119/
# SHA-256 independently checked against the official .sigstore message digest.
$script:LPPythonVersion = '3.11.9'
$script:LPPythonInstallerHash = '5ee42c4eee1e6b4464bb23722f90b45303f79442df63083f05322f1785f5fdde'
$script:LPPythonInstallerUrl = 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'

function Test-LPPython311 {
    param([string]$Executable, [switch]$Launcher)
    if (-not $Executable -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) { return $null }
    if ($Executable -match '\\Microsoft\\WindowsApps\\[^\\]+\.exe$') { return $null }
    $process = New-Object System.Diagnostics.Process
    try {
        $process.StartInfo.FileName = $Executable
        $code = "import sys,struct,venv,pip,tkinter; assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8; print(sys.executable)"
        $prefix = if ($Launcher) { '-3.11 ' } else { '' }
        $process.StartInfo.Arguments = $prefix + '-X utf8 -I -c "' + $code + '"'
        $process.StartInfo.UseShellExecute = $false
        $process.StartInfo.CreateNoWindow = $true
        $process.StartInfo.RedirectStandardOutput = $true
        $process.StartInfo.RedirectStandardError = $true
        $process.StartInfo.StandardOutputEncoding = [Text.Encoding]::UTF8
        $process.StartInfo.StandardErrorEncoding = [Text.Encoding]::UTF8
        if (-not $process.Start()) { return $null }
        if (-not $process.WaitForExit(10000)) { $process.Kill(); return $null }
        $output = $process.StandardOutput.ReadToEnd().Trim()
        if ($process.ExitCode -eq 0 -and (Test-Path -LiteralPath $output -PathType Leaf)) { return $output }
        return $null
    } catch { return $null } finally { $process.Dispose() }
}

function Get-LPPythonCandidates {
    param([string]$Root)
    if ($env:LABELPILOT_PYTHON) { $env:LABELPILOT_PYTHON }
    foreach ($relative in @('data\python-runtime.json', 'data\ocr_runtime.json', 'data\sam3\config.json')) {
        $runtime = Join-Path $Root $relative
        if (Test-Path -LiteralPath $runtime -PathType Leaf) {
            try { (Get-Content -LiteralPath $runtime -Raw -Encoding UTF8 | ConvertFrom-Json).python_executable } catch { }
        }
    }
    Join-Path $Root '.venv\Scripts\python.exe'
    foreach ($key in @('HKCU:\Software\Python\PythonCore\3.11\InstallPath',
                        'HKLM:\Software\Python\PythonCore\3.11\InstallPath')) {
        if (Test-Path -LiteralPath $key) {
            $value = Get-ItemProperty -LiteralPath $key
            if ($value.ExecutablePath) { $value.ExecutablePath }
            elseif ($value.'(default)') { Join-Path $value.'(default)' 'python.exe' }
        }
    }
    if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe' }
    if ($env:ProgramFiles) { Join-Path $env:ProgramFiles 'Python311\python.exe' }
    foreach ($name in @('python', 'python3')) {
        $command = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue
        if ($command) { $command[0].Source }
    }
}

function Assert-LPPythonInstaller {
    param([string]$Path)
    $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($hash -ne $script:LPPythonInstallerHash) { throw 'Python installer SHA-256 mismatch; the installer will not run.' }
    $signature = Get-AuthenticodeSignature -LiteralPath $Path -ErrorAction Stop
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch '(?:^|,\s*)CN=Python Software Foundation(?:,|$)') {
        throw 'Python installer signature is not valid or not signed by Python Software Foundation; the installer will not run.'
    }
    Write-Host '[PYTHON] Official installer SHA-256 and publisher signature verified.'
}

function Get-LPPythonInstaller {
    param([string]$CacheDirectory)
    [IO.Directory]::CreateDirectory($CacheDirectory) | Out-Null
    $destination = Join-Path $CacheDirectory ('python-' + $script:LPPythonVersion + '-amd64.exe')
    if (Test-Path -LiteralPath $destination -PathType Leaf) {
        Assert-LPPythonInstaller $destination
        Write-Host '[SKIP] Reusing the verified Python installer cache.'
        return $destination
    }
    $temporary = Join-Path $CacheDirectory ([guid]::NewGuid().ToString('N') + '.download')
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Write-Host ('[PYTHON] Downloading from ' + $script:LPPythonInstallerUrl)
        $previousProgress = $ProgressPreference
        try {
            $ProgressPreference = 'Continue'
            Invoke-WebRequest -UseBasicParsing -Uri $script:LPPythonInstallerUrl -OutFile $temporary -ErrorAction Stop
        } finally { $ProgressPreference = $previousProgress }
        Assert-LPPythonInstaller $temporary
        Move-Item -LiteralPath $temporary -Destination $destination -ErrorAction Stop
        return $destination
    } finally {
        if (Test-Path -LiteralPath $temporary -PathType Leaf) { Remove-Item -LiteralPath $temporary -ErrorAction Stop }
    }
}

function Install-LPPython311 {
    param([string]$Installer, [string]$TargetDirectory, [string]$LogDirectory)
    Assert-LPPythonInstaller $Installer
    [IO.Directory]::CreateDirectory($LogDirectory) | Out-Null
    $log = Join-Path $LogDirectory ('python-' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '.log')
    $arguments = @('/quiet', '/norestart', 'InstallAllUsers=0', 'Include_launcher=0',
        'Include_pip=1', 'Include_tcltk=1', 'Include_test=0', 'Include_doc=0',
        'PrependPath=0', 'AppendPath=0', ('TargetDir="' + $TargetDirectory + '"'), '/log', ('"' + $log + '"'))
    Write-Host ('[PYTHON] Installing Python ' + $script:LPPythonVersion + ' x64 for this user. Log: ' + $log)
    $process = Start-Process -FilePath $Installer -ArgumentList $arguments -WindowStyle Hidden -PassThru -ErrorAction Stop
    $elapsed = [Diagnostics.Stopwatch]::StartNew()
    try {
        while (-not $process.WaitForExit(1000)) {
            Write-Progress -Id 311 -Activity 'Installing Python 3.11 (64 bit)' -Status (([int]$elapsed.Elapsed.TotalSeconds).ToString() + ' seconds elapsed; see installer log for details')
            if ([int]$elapsed.Elapsed.TotalSeconds % 10 -eq 0) { Write-Host ('[PYTHON] Installing... ' + [int]$elapsed.Elapsed.TotalSeconds + 's') }
        }
        $exitCode = $process.ExitCode
    } finally {
        Write-Progress -Id 311 -Activity 'Installing Python 3.11 (64 bit)' -Completed
        $elapsed.Stop(); $process.Dispose()
    }
    if ($exitCode -notin @(0, 3010)) { throw ('Python installation failed with exit ' + $exitCode + '. Log: ' + $log) }
    if ($exitCode -eq 3010) { Write-Host '[PYTHON] Windows requested a restart; no automatic restart will be performed.' }
    $python = Test-LPPython311 (Join-Path $TargetDirectory 'python.exe')
    if (-not $python) { throw ('Installed Python failed the 3.11/x64/pip/venv/Tk check. Log: ' + $log) }
    return $python
}

function Resolve-LPPython311 {
    param([string]$Root, [string]$Preferred, [switch]$DryRun, [switch]$CheckOnly)
    if ($Preferred) {
        $python = Test-LPPython311 $Preferred
        if (-not $python) { throw 'The specified -PythonExe must be a working Python 3.11 x64 with pip, venv and Tk.' }
        Write-Host ('[SKIP] Using the specified Python 3.11 x64: ' + $python)
        return $python
    }
    foreach ($candidate in @(Get-LPPythonCandidates $Root | Where-Object { $_ } | Select-Object -Unique)) {
        $python = Test-LPPython311 $candidate
        if ($python) { Write-Host ('[SKIP] Existing Python 3.11 x64 is usable: ' + $python); return $python }
    }
    $launcher = Get-Command py -CommandType Application -ErrorAction SilentlyContinue
    if ($launcher) {
        $python = Test-LPPython311 $launcher[0].Source -Launcher
        if ($python) { Write-Host ('[SKIP] Existing Python 3.11 x64 is usable: ' + $python); return $python }
    }
    if ($CheckOnly) { throw 'No usable Python 3.11 x64 was found. Check-only does not download or install anything.' }
    if ($DryRun) {
        Write-Host ('[PLAN] Download and verify the official Python ' + $script:LPPythonVersion + ' x64 installer, then install pip/venv/Tk for this user.')
        Write-Host '[PLAN] Existing Python versions and PATH are preserved.'
        return $null
    }
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'A 64-bit Windows operating system is required.' }
    if (-not $env:LOCALAPPDATA) { throw 'LOCALAPPDATA is unavailable; cannot select a per-user Python installation directory.' }
    $target = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311'
    if (Test-Path -LiteralPath $target) { throw ('An incomplete Python311 directory already exists. Preserve it and repair it, or select a usable -PythonExe: ' + $target) }
    $installer = Get-LPPythonInstaller (Join-Path $env:LOCALAPPDATA 'LabelPilot\installers')
    return Install-LPPython311 $installer $target (Join-Path $Root 'data\install-logs')
}
