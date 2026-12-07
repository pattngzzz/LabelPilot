. (Join-Path $PSScriptRoot '..\scripts\bootstrap_python.ps1')

Describe 'Python bootstrap discovery and no-write modes' {
    It 'reads configured interpreter paths as UTF-8 on Windows PowerShell' {
        $root=Join-Path $TestDrive 'unicode-config'
        New-Item -ItemType Directory -Path (Join-Path $root 'data') -Force | Out-Null
        $expected='C:\' + [char]0x6807 + [char]0x6ce8 + '\python.exe'
        $json=@{python_executable=$expected} | ConvertTo-Json
        [IO.File]::WriteAllText((Join-Path $root 'data\python-runtime.json'),$json,(New-Object Text.UTF8Encoding($false)))
        @(Get-LPPythonCandidates $root) -contains $expected | Should Be $true
    }

    It 'reuses a working interpreter without downloading or installing' {
        Mock Get-LPPythonCandidates { 'C:\usable\python.exe' }
        Mock Test-LPPython311 { 'C:\usable\python.exe' }
        Mock Get-LPPythonInstaller { throw 'must not download' }
        Mock Install-LPPython311 { throw 'must not install' }
        Resolve-LPPython311 -Root $TestDrive | Should Be 'C:\usable\python.exe'
        Assert-MockCalled Get-LPPythonInstaller -Times 0 -Exactly -Scope It
        Assert-MockCalled Install-LPPython311 -Times 0 -Exactly -Scope It
    }

    It 'validates the explicitly selected interpreter and rejects an invalid one' {
        Mock Test-LPPython311 { $null }
        Mock Get-LPPythonInstaller { throw 'must not download' }
        { Resolve-LPPython311 -Root $TestDrive -Preferred 'C:\wrong\python.exe' } | Should Throw
        Assert-MockCalled Get-LPPythonInstaller -Times 0 -Exactly -Scope It
    }

    It 'skips incompatible candidates and finds a later usable version' {
        Mock Get-LPPythonCandidates { @('C:\wrong-version\python.exe', 'C:\valid\python.exe') }
        Mock Test-LPPython311 { if ($Executable -eq 'C:\valid\python.exe') { 'C:\valid\python.exe' } }
        Resolve-LPPython311 -Root $TestDrive | Should Be 'C:\valid\python.exe'
        Assert-MockCalled Test-LPPython311 -Times 1 -Exactly -Scope It -ParameterFilter { $Executable -eq 'C:\wrong-version\python.exe' }
    }

    It 'dry-run without Python does not create files or download' {
        Mock Get-LPPythonCandidates { @() }
        Mock Test-LPPython311 { $null }
        Mock Get-LPPythonInstaller { throw 'must not download' }
        $before = @(Get-ChildItem -LiteralPath $TestDrive).Count
        $resolved = Resolve-LPPython311 -Root $TestDrive -DryRun
        $resolved | Should BeNullOrEmpty
        @(Get-ChildItem -LiteralPath $TestDrive).Count | Should Be $before
        Assert-MockCalled Get-LPPythonInstaller -Times 0 -Exactly -Scope It
    }

    It 'check-only without Python fails without installing' {
        Mock Get-LPPythonCandidates { @() }
        Mock Test-LPPython311 { $null }
        Mock Get-LPPythonInstaller { throw 'must not download' }
        { Resolve-LPPython311 -Root $TestDrive -CheckOnly } | Should Throw
        Assert-MockCalled Get-LPPythonInstaller -Times 0 -Exactly -Scope It
    }

    It 'installs a missing interpreter and returns it for dependency setup' {
        Mock Get-LPPythonCandidates { @() }
        Mock Test-LPPython311 { $null }
        Mock Get-LPPythonInstaller { 'C:\cache\verified.exe' }
        Mock Install-LPPython311 { 'C:\new\python.exe' }
        $previous = $env:LOCALAPPDATA
        try {
            $env:LOCALAPPDATA = Join-Path $TestDrive 'new-profile'
            Resolve-LPPython311 -Root $TestDrive | Should Be 'C:\new\python.exe'
            Assert-MockCalled Get-LPPythonInstaller -Times 1 -Exactly -Scope It
            Assert-MockCalled Install-LPPython311 -Times 1 -Exactly -Scope It
        } finally { $env:LOCALAPPDATA = $previous }
    }

    It 'preserves an incomplete installation instead of overwriting it' {
        Mock Get-LPPythonCandidates { @() }
        Mock Test-LPPython311 { $null }
        Mock Get-LPPythonInstaller { throw 'must not download' }
        $previous = $env:LOCALAPPDATA
        try {
            $env:LOCALAPPDATA = Join-Path $TestDrive 'partial-profile'
            $target=Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311'
            New-Item -ItemType Directory -Path $target -Force | Out-Null
            Set-Content -LiteralPath (Join-Path $target 'user-file.txt') -Value 'preserve'
            { Resolve-LPPython311 -Root $TestDrive } | Should Throw
            (Get-Content -LiteralPath (Join-Path $target 'user-file.txt')) | Should Be 'preserve'
            Assert-MockCalled Get-LPPythonInstaller -Times 0 -Exactly -Scope It
        } finally { $env:LOCALAPPDATA = $previous }
    }
}

Describe 'Official installer verification' {
    It 'accepts only the pinned hash and a valid PSF signature' {
        Mock Get-FileHash { [pscustomobject]@{Hash=$script:LPPythonInstallerHash} }
        Mock Get-AuthenticodeSignature { [pscustomobject]@{Status='Valid'; SignerCertificate=[pscustomobject]@{Subject='CN=Python Software Foundation, O=Python Software Foundation'}} }
        { Assert-LPPythonInstaller 'C:\verified.exe' } | Should Not Throw
    }

    It 'rejects a changed hash before checking signatures' {
        Mock Get-FileHash { [pscustomobject]@{Hash=('0'*64)} }
        Mock Get-AuthenticodeSignature { throw 'must not check after a bad hash' }
        { Assert-LPPythonInstaller 'C:\bad.exe' } | Should Throw
        Assert-MockCalled Get-AuthenticodeSignature -Times 0 -Exactly -Scope It
    }

    It 'rejects an invalid signature' {
        Mock Get-FileHash { [pscustomobject]@{Hash=$script:LPPythonInstallerHash} }
        Mock Get-AuthenticodeSignature { [pscustomobject]@{Status='NotSigned'; SignerCertificate=$null} }
        { Assert-LPPythonInstaller 'C:\unsigned.exe' } | Should Throw
    }

    It 'rejects a valid signature from another publisher' {
        Mock Get-FileHash { [pscustomobject]@{Hash=$script:LPPythonInstallerHash} }
        Mock Get-AuthenticodeSignature { [pscustomobject]@{Status='Valid'; SignerCertificate=[pscustomobject]@{Subject='CN=Other Publisher'}} }
        { Assert-LPPythonInstaller 'C:\wrong-publisher.exe' } | Should Throw
    }

    It 'reuses an already verified cached installer without a download' {
        $cache = Join-Path $TestDrive 'cached'
        New-Item -ItemType Directory -Path $cache | Out-Null
        $expected = Join-Path $cache 'python-3.11.9-amd64.exe'
        Set-Content -LiteralPath $expected -Value 'fixture'
        Mock Assert-LPPythonInstaller { }
        Mock Invoke-WebRequest { throw 'must not download' }
        Get-LPPythonInstaller $cache | Should Be $expected
        Assert-MockCalled Assert-LPPythonInstaller -Times 1 -Exactly -Scope It
        Assert-MockCalled Invoke-WebRequest -Times 0 -Exactly -Scope It
    }

    It 'verifies downloaded bytes before moving them into the cache' {
        $cache = Join-Path $TestDrive 'download'
        Mock Invoke-WebRequest { Set-Content -LiteralPath $OutFile -Value 'fixture' }
        Mock Assert-LPPythonInstaller { }
        $result = Get-LPPythonInstaller $cache
        Test-Path -LiteralPath $result | Should Be $true
        Assert-MockCalled Assert-LPPythonInstaller -Times 1 -Exactly -Scope It -ParameterFilter { $Path.EndsWith('.download') }
        @(Get-ChildItem -LiteralPath $cache -Filter '*.download').Count | Should Be 0
    }

    It 'does not publish a failed download and cleans only its temporary file' {
        $cache = Join-Path $TestDrive 'failed'
        Mock Invoke-WebRequest { Set-Content -LiteralPath $OutFile -Value 'bad fixture' }
        Mock Assert-LPPythonInstaller { throw 'invalid hash' }
        { Get-LPPythonInstaller $cache } | Should Throw
        Test-Path -LiteralPath (Join-Path $cache 'python-3.11.9-amd64.exe') | Should Be $false
        @(Get-ChildItem -LiteralPath $cache -Filter '*.download').Count | Should Be 0
    }
}

Describe 'Python installation result handling' {
    BeforeEach {
        Mock Assert-LPPythonInstaller { }
    }

    It 'does not continue after an installer error' {
        Mock Start-Process {
            $p=[pscustomobject]@{ExitCode=1603}
            $p | Add-Member ScriptMethod WaitForExit { param($milliseconds) $true }
            $p | Add-Member ScriptMethod Dispose { }
            $p
        }
        Mock Test-LPPython311 { throw 'must not probe after installation failure' }
        { Install-LPPython311 'C:\fixture.exe' (Join-Path $TestDrive 'python') (Join-Path $TestDrive 'logs') } | Should Throw
        Assert-MockCalled Test-LPPython311 -Times 0 -Exactly -Scope It
    }

    It 'checks the installed interpreter and includes pip and Tk without modifying PATH' {
        Mock Start-Process {
            $p=[pscustomobject]@{ExitCode=0}
            $p | Add-Member ScriptMethod WaitForExit { param($milliseconds) $true }
            $p | Add-Member ScriptMethod Dispose { }
            $p
        }
        Mock Test-LPPython311 { 'C:\installed\python.exe' }
        Install-LPPython311 'C:\fixture.exe' (Join-Path $TestDrive 'folder with spaces') (Join-Path $TestDrive 'logs-ok') | Should Be 'C:\installed\python.exe'
        Assert-MockCalled Start-Process -Times 1 -Exactly -Scope It -ParameterFilter {
            $ArgumentList -contains 'Include_pip=1' -and $ArgumentList -contains 'Include_tcltk=1' -and
            $ArgumentList -contains 'InstallAllUsers=0' -and $ArgumentList -contains 'PrependPath=0' -and
            $ArgumentList -contains 'AppendPath=0' -and $WindowStyle -eq 'Hidden' -and
            @($ArgumentList | Where-Object { $_ -like 'TargetDir="*folder with spaces"' }).Count -eq 1
        }
    }

    It 'fails when installation succeeds but Python is unusable' {
        Mock Start-Process {
            $p=[pscustomobject]@{ExitCode=0}
            $p | Add-Member ScriptMethod WaitForExit { param($milliseconds) $true }
            $p | Add-Member ScriptMethod Dispose { }
            $p
        }
        Mock Test-LPPython311 { $null }
        { Install-LPPython311 'C:\fixture.exe' (Join-Path $TestDrive 'unusable') (Join-Path $TestDrive 'logs-invalid') } | Should Throw
    }
}
