# CUDA Workspace

Local CUDA C/C++ development setup for Windows (Visual Studio 2022 + MSVC + `nvcc`).

- **GPU:** NVIDIA GeForce RTX 3050 (8 GB, Ampere `sm_86`)
- **Driver:** 610.88 (CUDA 13.3)

## Quick Start

Compile and run the sample program:

```powershell
.\build.ps1 -Run
```

Compile any `.cu` file:

```powershell
.\build.ps1 -Source src\my_kernel.cu -Run
```

Options:
- `-Arch sm_86` (default; change if targeting another GPU architecture)
- `-Debug` (compiles with `-G -O0`)
- `-Run` (executes the binary after a successful build)

## Manual `nvcc` Usage

Load both MSVC (`cl.exe`) and CUDA (`nvcc`) into your current PowerShell session:

```powershell
. .\setup_env.ps1
nvcc --version
nvcc -arch=sm_86 src\hello.cu -o build\hello.exe
.\build\hello.exe
```
