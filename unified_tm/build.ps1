param(
    [switch]$Avx512
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $root "build"
New-Item -ItemType Directory -Force -Path $build | Out-Null

$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
$srcMain = Join-Path $root "src\cli.cpp"
$srcTest = Join-Path $root "tests\test_ttm.cpp"
$exeMain = Join-Path $build "ttm.exe"
$exeTest = Join-Path $build "test_ttm.exe"
$incDir  = Join-Path $root "include"
$archFlag = if ($Avx512) { "/arch:AVX512" } else { "/arch:AVX2" }

$cmd = "`"$vcvars`" >nul && cl /nologo /O2 /Oi /Ot /GL $archFlag /std:c++17 /EHsc /openmp:llvm /W3 /I`"$incDir`" `"$srcMain`" /Fe:`"$exeMain`" /Fo:`"$build\cli.obj`" /link /LTCG && cl /nologo /O2 $archFlag /std:c++17 /EHsc /openmp:llvm /W3 /I`"$incDir`" `"$srcTest`" /Fe:`"$exeTest`" /Fo:`"$build\test_ttm.obj`""
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built $exeMain and $exeTest ($archFlag) successfully."
