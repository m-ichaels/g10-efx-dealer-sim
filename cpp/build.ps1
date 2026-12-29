# Build the C++ event loop (g10core) with MSVC in Release and Ninja, then copy the module next to g10desk/core.py.
# Usage:  powershell -ExecutionPolicy Bypass -File cpp\build.ps1 [-Config Release|Debug] [-Python C:\Python314\python.exe] [-Clean]
# Ninja runs with -j 2 on purpose: it keeps the machine responsive.
param([string]$Config = "Release", [string]$Python = "C:\Python314\python.exe", [switch]$Clean)
$ErrorActionPreference = "Stop"
$vs = Get-ChildItem "C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $vs) { throw "vcvars64.bat not found - install Visual Studio Build Tools (C++ workload)" }
if (-not (Test-Path $Python)) { $Python = (Get-Command python -ErrorAction Stop).Source }
$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) { $cmake = Join-Path (& $Python -c "import cmake,os;print(cmake.CMAKE_BIN_DIR)") "cmake.exe" }
$ninja = (Get-Command ninja -ErrorAction SilentlyContinue).Source
if (-not $ninja) { $ninja = Join-Path (& $Python -c "import ninja;print(ninja.BIN_DIR)") "ninja.exe" }
$pybind = (& $Python -m pybind11 --cmakedir).Trim()
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $root "build"
$dest = Join-Path (Split-Path -Parent $root) "g10desk"
if ($Clean -and (Test-Path $build)) { Remove-Item -Recurse -Force $build }
$conf = "`"$cmake`" -S `"$root`" -B `"$build`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$ninja`" -DCMAKE_BUILD_TYPE=$Config -DPython_EXECUTABLE=`"$Python`" -Dpybind11_DIR=`"$pybind`""
$bld = "`"$cmake`" --build `"$build`" -- -j 2"
cmd /c "`"$($vs.FullName)`" >nul 2>&1 && $conf && $bld"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$pyd = Get-ChildItem $build -Filter "g10core*.pyd" | Select-Object -First 1
$copy = Get-ChildItem $dest -Filter "g10core*.pyd" | Select-Object -First 1
if (-not $pyd -or -not $copy) { throw "g10core*.pyd missing from $build or $dest" }
Write-Host "built  $($pyd.FullName)"
Write-Host "copied $($copy.FullName)"
exit 0
