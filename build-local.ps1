# Builds this fork's HIP engine for the RX 9070 XT (gfx1201) on Windows: strata.exe + strata-vision into dist\.
# Needs the ROCm-for-Windows venv at .rocm-win (terminal\tools\hip\build_windows.bat sets it up on first run).
$root = $PSScriptRoot
$env:STRATA_HIP_ARCHS = 'gfx1201'
$env:STRATA_VISION_HIP_ARCHS = 'gfx1201'
$env:STRATA_NO_SPLIT = '1'
$env:STRATA_ROCM_KEEP = '1'
$env:BUILD_DIR = "$root\build-hip-q435"
$env:STRATA_CMAKE_EXTRA = "-DSTRATA_GEOMETRY_FILE=$($root -replace '\\','/')/geo/q4_35b_geo.hpp"
cmd /c "$root\terminal\tools\hip\build_windows.bat"
exit $LASTEXITCODE
