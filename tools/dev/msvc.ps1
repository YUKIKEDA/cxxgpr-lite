# SPDX-License-Identifier: Apache-2.0
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$InvocationArgs
)

$ErrorActionPreference = 'Stop'

if (-not $InvocationArgs -or $InvocationArgs.Count -eq 0) {
    throw 'Usage: msvc.ps1 <command> [args...]'
}

function Compress-PathList {
    param(
        [string]$PathValue,
        [string[]]$Prepend = @()
    )
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    $result = New-Object 'System.Collections.Generic.List[string]'
    foreach ($raw in (@($Prepend) + @($PathValue -split ';'))) {
        if ([string]::IsNullOrWhiteSpace($raw)) { continue }
        $trimmed = $raw.Trim()
        $key = $trimmed.TrimEnd('\', '/')
        if ($key.Length -eq 0) { continue }
        if ($seen.Add($key)) {
            $result.Add($trimmed)
        }
    }
    return ($result -join ';')
}

$savedVcpkg = $env:VCPKG_ROOT
if (-not $savedVcpkg -and (Test-Path 'C:\vcpkg\scripts\buildsystems\vcpkg.cmake')) {
    $savedVcpkg = 'C:\vcpkg'
}

$vsPath = ''
$alreadyInitialized = (
    $env:CXXGPR_MSVC_X64_READY -eq '1' -or (
        -not [string]::IsNullOrWhiteSpace($env:VSCMD_VER) -and
        ($env:VSCMD_ARG_TGT_ARCH -in @('x64', 'amd64')) -and
        ($env:VSCMD_ARG_HOST_ARCH -in @('x64', 'amd64')) -and
        -not [string]::IsNullOrWhiteSpace($env:VCINSTALLDIR) -and
        (Test-Path -LiteralPath $env:VCINSTALLDIR)
    )
)

if (-not $alreadyInitialized) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) {
        throw "vswhere.exe not found at '$vswhere'"
    }

    $vsPathRaw = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $vsPath = ("$vsPathRaw").Trim()
    if (-not $vsPath) {
        throw 'Visual Studio installation with VC x86/x64 tools not found'
    }

    $vsDevCmd = Join-Path $vsPath 'Common7\Tools\VsDevCmd.bat'
    if (-not (Test-Path -LiteralPath $vsDevCmd)) {
        throw "VsDevCmd.bat not found at '$vsDevCmd'"
    }

    $env:PATH = Compress-PathList -PathValue $env:PATH

    $envOutput = cmd.exe /d /s /c "`"$vsDevCmd`" -arch=amd64 -host_arch=amd64 >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "VsDevCmd.bat failed with exit code $LASTEXITCODE"
    }

    foreach ($line in @($envOutput)) {
        $text = "$line"
        $idx = $text.IndexOf('=')
        if ($idx -gt 0) {
            $name = $text.Substring(0, $idx)
            $value = $text.Substring($idx + 1)
            [Environment]::SetEnvironmentVariable($name, $value, 'Process')
        }
    }
    [Environment]::SetEnvironmentVariable('CXXGPR_MSVC_X64_READY', '1', 'Process')
} elseif (-not [string]::IsNullOrWhiteSpace($env:VSINSTALLDIR)) {
    $vsPath = $env:VSINSTALLDIR.TrimEnd('\', '/')
}

if ($savedVcpkg) {
    [Environment]::SetEnvironmentVariable('VCPKG_ROOT', $savedVcpkg, 'Process')
}

$extraPaths = @()
if ($vsPath) {
    $llvmBin = Join-Path $vsPath 'VC\Tools\Llvm\x64\bin'
    if (Test-Path -LiteralPath $llvmBin) {
        $extraPaths += $llvmBin
    }
} elseif (-not [string]::IsNullOrWhiteSpace($env:VCINSTALLDIR)) {
    $llvmBin = Join-Path $env:VCINSTALLDIR 'Tools\Llvm\x64\bin'
    if (Test-Path -LiteralPath $llvmBin) {
        $extraPaths += $llvmBin
    }
}
$cmakeBin = 'C:\Program Files\CMake\bin'
if (Test-Path -LiteralPath $cmakeBin) {
    $extraPaths += $cmakeBin
}
$env:PATH = Compress-PathList -PathValue $env:PATH -Prepend $extraPaths

$exe = $InvocationArgs[0]
if ($InvocationArgs.Count -gt 1) {
    $rest = $InvocationArgs[1..($InvocationArgs.Count - 1)]
    & $exe @rest
} else {
    & $exe
}
exit $LASTEXITCODE
