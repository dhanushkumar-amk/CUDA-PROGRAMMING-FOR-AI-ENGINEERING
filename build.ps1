<#
.SYNOPSIS
    Compiles (and optionally runs) a CUDA (.cu) file using nvcc + MSVC.

.EXAMPLE
    .\build.ps1
    .\build.ps1 -Run
    .\build.ps1 -Source src\my_kernel.cu -Arch sm_86 -Run
#>
param(
    [string]$Source = "src\hello.cu",
    [string]$Arch = "sm_86",
    [switch]$Debug,
    [switch]$Run
)

$ErrorActionPreference = "Stop"

# Resolve CUDA Toolkit bin path
$cudaBin = $null
if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
    $cudaBin = Join-Path $env:CUDA_PATH "bin"
} else {
    $cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $latest = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latest -and (Test-Path (Join-Path $latest.FullName "bin\nvcc.exe"))) {
            $cudaBin = Join-Path $latest.FullName "bin"
        }
    }
}

if (-not $cudaBin) {
    throw "nvcc.exe not found. Make sure NVIDIA CUDA Toolkit is installed and restart your terminal if it was just installed."
}

# Locate MSVC vcvars64.bat via vswhere
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found. Install Visual Studio 2022 with 'Desktop development with C++'."
}
$vsPath = & $vswhere -latest -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}

if (-not (Test-Path $Source)) {
    throw "Source file not found: $Source"
}

$buildDir = Join-Path $PSScriptRoot "build"
if (-not (Test-Path $buildDir)) {
    New-Item -ItemType Directory -Path $buildDir | Out-Null
}

$baseName = [System.IO.Path]::GetFileNameWithoutExtension($Source)
$outExe = Join-Path $buildDir "$baseName.exe"
$optFlag = if ($Debug) { "-G -O0" } else { "-O2" }
$nvcc = Join-Path $cudaBin "nvcc.exe"

Write-Host "Building $Source -> $outExe (arch=$Arch)" -ForegroundColor Cyan

$cmdLine = "`"$vcvars`" >nul && `"$nvcc`" -arch=$Arch $optFlag `"$Source`" -o `"$outExe`""
cmd.exe /c $cmdLine
if ($LASTEXITCODE -ne 0) {
    throw "nvcc compilation failed with exit code $LASTEXITCODE"
}

Write-Host "Build succeeded: $outExe" -ForegroundColor Green

if ($Run) {
    Write-Host "Running $outExe..." -ForegroundColor Cyan
    & $outExe
    if ($LASTEXITCODE -ne 0) {
        throw "Program exited with code $LASTEXITCODE"
    }
}
