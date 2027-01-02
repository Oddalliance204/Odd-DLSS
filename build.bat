@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM ============================================================================
REM Odd DLSS - Full Build from Source (Ada SM 8.9 + Blackwell SM 12.0 + MSVC C++20)
REM Produces: out\nvngx.dll (single-file, weight-free drop-in NGX proxy)
REM
REM Usage:
REM   build.bat [all|sm89|sm120] [DLSS_SDK_PATH]
REM   build.bat [DLSS_SDK_PATH]
REM ============================================================================

set "TARGET_ARCH=auto"
:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="all"   ( set "TARGET_ARCH=all"   & shift & goto :parse_args )
if /i "%~1"=="sm89"  ( set "TARGET_ARCH=sm89"  & shift & goto :parse_args )
if /i "%~1"=="sm120" ( set "TARGET_ARCH=sm120" & shift & goto :parse_args )
if /i "%~1"=="--arch=all"   ( set "TARGET_ARCH=all"   & shift & goto :parse_args )
if /i "%~1"=="--arch=sm89"  ( set "TARGET_ARCH=sm89"  & shift & goto :parse_args )
if /i "%~1"=="--arch=sm120" ( set "TARGET_ARCH=sm120" & shift & goto :parse_args )
set "DLSS_SDK=%~1"
shift
goto :parse_args
:args_done

REM 1. Locate Visual Studio x64 toolchain (if not already in a VS Dev Prompt)
where cl >nul 2>&1
if not errorlevel 1 goto :have_cl
set "VSINSTALL="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VSINSTALL=%%i"
    )
)
if not defined VSINSTALL if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
if not defined VSINSTALL if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=C:\Program Files\Microsoft Visual Studio\2022\Community"
if not defined VSINSTALL if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=C:\Program Files\Microsoft Visual Studio\2022\Professional"
if not defined VSINSTALL if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=C:\Program Files\Microsoft Visual Studio\2022\Enterprise"
if defined VSINSTALL if exist "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" (
    call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
)
where cl >nul 2>&1
if errorlevel 1 (
    echo [ERROR] MSVC cl.exe not found. Install Visual Studio 2022 Build Tools with C++ workload.
    exit /b 1
)
:have_cl

REM 2. Check CUDA Toolkit (SM 8.9 requires CUDA 11.8+, SM 12.0 requires CUDA 12.8+ / 13.x)
where nvcc >nul 2>&1
if errorlevel 1 (
    echo [ERROR] nvcc not found on PATH. Install NVIDIA CUDA Toolkit ^(11.8+ for RTX 40 / sm_89, 12.8+ for universal sm_89 + sm_120^).
    exit /b 1
)

set "BUILD_SM89=0"
set "BUILD_SM120=0"
if /i "%TARGET_ARCH%"=="sm89" (
    set "BUILD_SM89=1"
) else if /i "%TARGET_ARCH%"=="sm120" (
    set "BUILD_SM120=1"
) else if /i "%TARGET_ARCH%"=="all" (
    set "BUILD_SM89=1"
    set "BUILD_SM120=1"
) else (
    REM auto: build sm_89 always, and sm_120 if nvcc supports it
    set "BUILD_SM89=1"
    nvcc --list-gpu-arch 2>nul | findstr /b /e /c:"compute_120" >nul
    if not errorlevel 1 (
        set "BUILD_SM120=1"
    ) else (
        echo [INFO] Installed CUDA Toolkit does not support sm_120; building RTX 40 ^(sm_89^) only.
    )
)

REM 3. Locate NVIDIA DLSS SDK headers (not bundled in this MIT repo)
if not defined DLSS_SDK if exist "%~dp0third_party\DLSS\include\nvsdk_ngx_defs.h" set "DLSS_SDK=%~dp0third_party\DLSS"
if not defined DLSS_SDK (
    echo [ERROR] NVIDIA DLSS SDK headers not found.
    echo         Clone them once into third_party\DLSS or pass the path:
    echo           git clone --depth 1 https://github.com/NVIDIA/DLSS third_party\DLSS
    echo           build.bat
    echo         Or set DLSS_SDK=C:\path\to\DLSS
    exit /b 1
)
if not exist "%DLSS_SDK%\include\nvsdk_ngx_defs.h" (
    echo [ERROR] "%DLSS_SDK%\include\nvsdk_ngx_defs.h" not found.
    exit /b 1
)

if not exist build mkdir build
if not exist out mkdir out

echo === Target Architectures: SM89=%BUILD_SM89% SM120=%BUILD_SM120% ===

if "%BUILD_SM120%"=="1" (
    call :build_cubins sm_120 sm120
    if errorlevel 1 exit /b 1
)

if "%BUILD_SM89%"=="1" (
    call :build_cubins sm_89 sm89
    if errorlevel 1 exit /b 1
)

echo === Assemble NGX forwarding thunks ^& embed CUBIN resources ===
ml64 /nologo /c /Fo build\nvngx_forward.obj src\nvngx_forward.asm
if errorlevel 1 exit /b 1
rc /nologo /I src /DODD_DLSS_HAS_SM120=%BUILD_SM120% /DODD_DLSS_HAS_SM89=%BUILD_SM89% /fo build\nvngx_assets.res src\nvngx_assets.rc
if errorlevel 1 exit /b 1

echo === Compile C++20 NGX proxy ^& built-in weight extractors ===
cl /nologo /O2 /EHsc /MT /std:c++20 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I src /I "%DLSS_SDK%\include" /c src\blackwell_combined_nvngx.cpp /Fo:build\blackwell_combined_nvngx.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /MT /std:c++20 /DNDEBUG /DBPK_EXTRACT_LIB /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I src /c src\bpk_extract.cpp /Fo:build\bpk_extract_lib.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /MT /std:c++20 /DNDEBUG /DBPM_EXTRACT_LIB /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I src\preset_m /c src\preset_m\bpm_extract.cpp /Fo:build\bpm_extract_lib.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /MT /std:c++20 /DNDEBUG /DBPL_EXTRACT_LIB /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I src\preset_l /c src\preset_l\bpl_extract.cpp /Fo:build\bpl_extract_lib.obj
if errorlevel 1 exit /b 1

echo === Link out\nvngx.dll ===
link /nologo /DLL /DEBUG:NONE /PDBALTPATH:none /DEF:src\nvngx.def /OUT:out\nvngx.dll /IMPLIB:build\nvngx.lib build\blackwell_combined_nvngx.obj build\bpk_extract_lib.obj build\bpm_extract_lib.obj build\bpl_extract_lib.obj build\nvngx_forward.obj build\nvngx_assets.res d3d12.lib d3d11.lib dxguid.lib advapi32.lib user32.lib
if errorlevel 1 exit /b 1

if not exist "out\OptiScaler\custom\ODD DLSS\dlss" mkdir "out\OptiScaler\custom\ODD DLSS\dlss"
copy /Y out\nvngx.dll "out\OptiScaler\custom\ODD DLSS\dlss\nvngx.dll" >nul

echo.
echo === BUILD OK: out\nvngx.dll + out\OptiScaler\custom\ODD DLSS\dlss\nvngx.dll ^(SM89=%BUILD_SM89% SM120=%BUILD_SM120%^) ===
exit /b 0

:build_cubins
set "CUDA_ARCH=%~1"
set "TAG=%~2"

echo === Compile Preset K FP8 Mode 16 %CUDA_ARCH% CUBIN ===
nvcc -ptx -O3 -std=c++20 -arch=%CUDA_ARCH% --use_fast_math -DBPK_F16_ACC=1 -DBPK_FP8=1 -DBPK_L_CATMULL8=0 -diag-suppress 68,177 -I src src\cubin_k_kernels.cu -o build\preset_k_fp8_%TAG%.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_k_fp8_%TAG%.ptx' -Raw) -replace '\.target %CUDA_ARCH%\b', '.target %CUDA_ARCH%, texmode_independent' | Set-Content 'build\preset_k_fp8_%TAG%.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=%CUDA_ARCH% build\preset_k_fp8_%TAG%.ptx -o build\preset_k_fp8_%TAG%.cubin
if errorlevel 1 exit /b 1

echo === Compile Preset M v1.6.1 Exact %CUDA_ARCH% CUBIN ===
nvcc -ptx -O3 -std=c++20 -arch=%CUDA_ARCH% --use_fast_math -DBPM_V13A_APPROX=0 -DBPM_OUT_TEX_MODE=0 -diag-suppress 68,177 -I src\preset_m src\preset_m\cubin_kernels.cu -o build\preset_m_%TAG%.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_m_%TAG%.ptx' -Raw) -replace '\.target %CUDA_ARCH%\b', '.target %CUDA_ARCH%, texmode_independent' | Set-Content 'build\preset_m_%TAG%.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=%CUDA_ARCH% build\preset_m_%TAG%.ptx -o build\preset_m_%TAG%.cubin
if errorlevel 1 exit /b 1

echo === Compile Preset M v1.6.1 Fast %CUDA_ARCH% CUBIN ===
nvcc -ptx -O3 -std=c++20 -arch=%CUDA_ARCH% --use_fast_math -DBPM_POST_CUSTOM -DBPM_POST_SPLAT=2 -DBPM_POST_1TAP=true -DBPM_POST_LOG_BLEND=false -DBPM_POST_SKIP_H2=false -DBPM_SKIP_DISP4B=1 -DBPM_OUT_TEX_MODE=1 -diag-suppress 68,177 -I src\preset_m src\preset_m\cubin_kernels.cu -o build\preset_m_%TAG%_fast.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_m_%TAG%_fast.ptx' -Raw) -replace '\.target %CUDA_ARCH%\b', '.target %CUDA_ARCH%, texmode_independent' | Set-Content 'build\preset_m_%TAG%_fast.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=%CUDA_ARCH% build\preset_m_%TAG%_fast.ptx -o build\preset_m_%TAG%_fast.cubin
if errorlevel 1 exit /b 1

echo === Compile Preset L Exact %CUDA_ARCH% CUBIN ===
nvcc -ptx -O3 -std=c++20 -arch=%CUDA_ARCH% --use_fast_math -diag-suppress 68,177 -I src\preset_l src\preset_l\cubin_kernels_l.cu -o build\preset_l_%TAG%.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_l_%TAG%.ptx' -Raw) -replace '\.target %CUDA_ARCH%\b', '.target %CUDA_ARCH%, texmode_independent' | Set-Content 'build\preset_l_%TAG%.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=%CUDA_ARCH% -v build\preset_l_%TAG%.ptx -o build\preset_l_%TAG%.cubin
if errorlevel 1 exit /b 1

echo === Compile Preset L Fast (Turbo) %CUDA_ARCH% CUBIN ===
nvcc -ptx -O3 -std=c++20 -arch=%CUDA_ARCH% --use_fast_math -DBPL_POST_SPLAT_MODE=2 -DBPL_POST_1TAP=1 -DBPL_POST_SKIP_H2=1 -DBPL_SKIP_DISP4B=0 -DBPL_OUT_TEX_MODE=0 -diag-suppress 68,177 -I src\preset_l src\preset_l\cubin_kernels_l.cu -o build\preset_l_%TAG%_fast.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_l_%TAG%_fast.ptx' -Raw) -replace '\.target %CUDA_ARCH%\b', '.target %CUDA_ARCH%, texmode_independent' | Set-Content 'build\preset_l_%TAG%_fast.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=%CUDA_ARCH% -v build\preset_l_%TAG%_fast.ptx -o build\preset_l_%TAG%_fast.cubin
if errorlevel 1 exit /b 1
exit /b 0
