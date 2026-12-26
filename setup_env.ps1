<#
.SYNOPSIS
    Loads CUDA (nvcc) and MSVC x64 (cl.exe) into the current PowerShell session.
.EXAMPLE
    . .\setup_env.ps1
#>

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found."
}
$vsPath = & $vswhere -latest -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}

# Import MSVC environment variables into PowerShell
$envOutput = cmd.exe /c "`"$vcvars`" >nul && set"
foreach ($line in $envOutput) {
    if ($line -match "^([^=]+)=(.*)$") {
        Set-Item -Path "Env:$($matches[1])" -Value $matches[2]
    }
}

# Ensure CUDA bin is on PATH
$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (-not $env:CUDA_PATH -and (Test-Path $cudaRoot)) {
    $latest = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($latest) {
        $env:CUDA_PATH = $latest.FullName
    }
}
if ($env:CUDA_PATH) {
    $cudaBin = Join-Path $env:CUDA_PATH "bin"
    if (($env:PATH -split ";") -notcontains $cudaBin) {
        $env:PATH = "$cudaBin;$env:PATH"
    }
}

Write-Host "CUDA/MSVC environment loaded." -ForegroundColor Green
Write-Host "  nvcc: $(if (Get-Command nvcc -ErrorAction SilentlyContinue) { (Get-Command nvcc).Source } else { 'NOT FOUND' })"
Write-Host "  cl:   $(if (Get-Command cl -ErrorAction SilentlyContinue) { (Get-Command cl).Source } else { 'NOT FOUND' })"
