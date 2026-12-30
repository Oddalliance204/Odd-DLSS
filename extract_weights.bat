@echo off
setlocal
cd /d "%~dp0"

set "DLL=%~1"
if "%DLL%"=="" (
    if exist "%~dp0nvngx_dlss.dll" (
        set "DLL=%~dp0nvngx_dlss.dll"
        echo Auto-detected nvngx_dlss.dll in this folder!
    )
)

if "%DLL%"=="" (
    echo ============================================================================
    echo   Odd DLSS - Local Weight Extractor ^(Preset K + Preset M^)
    echo ============================================================================
    echo.
    echo No nvngx_dlss.dll found in this folder.
    echo Either:
    echo   1. Copy nvngx_dlss.dll ^(310.5+^) into this folder and double-click again
    echo   2. Drag and drop nvngx_dlss.dll onto extract_weights.bat
    echo   3. Or drag nvngx_dlss.dll into this window now and press Enter:
    echo.
    set /p "DLL=Path to nvngx_dlss.dll: "
)

:: Strip surrounding quotes if pasted/dragged into prompt
set "DLL=%DLL:"=%"

if "%DLL%"=="" (
    echo ERROR: No file provided.
    pause
    exit /b 1
)

if not exist "%DLL%" (
    echo ERROR: File not found: "%DLL%"
    pause
    exit /b 1
)

echo.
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
echo   Make sure nvngx.dll, preset_k.bpk, and preset_m.bpm are in your game
echo   folder ^(keep stock nvngx_dlss.dll untouched^) and pick Preset A / N / O
echo   in OptiScaler.
echo ============================================================================
pause
