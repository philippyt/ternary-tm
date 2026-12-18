$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $root "build"
New-Item -ItemType Directory -Force -Path $build | Out-Null

$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
$srcMain = Join-Path $root "src\main.cpp"
$srcTest = Join-Path $root "tests\test_utm.cpp"
$exeMain = Join-Path $build "utm.exe"
$exeTest = Join-Path $build "test_utm.exe"
$incDir  = Join-Path $root "src"

$cmd = "`"$vcvars`" >nul && cl /nologo /O2 /Oi /Ot /arch:AVX2 /std:c++17 /EHsc /openmp /W3 /I`"$incDir`" `"$srcMain`" /Fe:`"$exeMain`" /Fo:`"$build\main.obj`" && cl /nologo /O2 /arch:AVX2 /std:c++17 /EHsc /openmp /W3 /I`"$incDir`" `"$srcTest`" /Fe:`"$exeTest`" /Fo:`"$build\test_utm.obj`""
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built $exeMain and $exeTest successfully."
