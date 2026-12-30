@echo off
setlocal
cd /d "%~dp0"

set "DLL=%~1"
if "%DLL%"=="" (
    echo ============================================================================
    echo   Odd DLSS — Local Weight Extractor ^(Preset K + Preset M^)
    echo ============================================================================
    echo.
    echo Usage:
    echo   Drag and drop your own nvngx_dlss.dll ^(DLSS 310.5 or newer^) onto this
    echo   extract_weights.bat file, OR pass its path on the command line:
    echo.
    echo     extract_weights.bat "C:\path\to\nvngx_dlss.dll"
    echo.
    echo This creates preset_k.bpk and preset_m.bpm right next to nvngx.dll.
    echo.
    pause
    exit /b 1
)

if not exist "%DLL%" (
    echo ERROR: File not found: "%DLL%"
    pause
    exit /b 1
)

echo === [1/2] Extracting Preset K weights ^(preset_k.bpk^) ===
"%~dp0bpk_extract.exe" "%DLL%" "%~dp0preset_k.bpk"
if errorlevel 1 (
    echo ERROR: Preset K extraction failed! Make sure nvngx_dlss.dll is version 310.5 or newer.
    pause
    exit /b 1
)

echo.
echo === [2/2] Extracting Preset M weights ^(preset_m.bpm^) ===
"%~dp0bpm_extract.exe" "%DLL%" "%~dp0preset_m.bpm"
if errorlevel 1 (
    echo ERROR: Preset M extraction failed! Make sure nvngx_dlss.dll is version 310.5 or newer.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo   SUCCESS! Created preset_k.bpk and preset_m.bpm next to nvngx.dll.
echo   Copy nvngx.dll, preset_k.bpk, and preset_m.bpm to your game folder
echo   ^(or set NvngxPath in OptiScaler.ini to this folder's nvngx.dll^).
echo ============================================================================
pause
