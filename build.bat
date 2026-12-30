@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM ============================================================================
REM Odd DLSS - Full Dual-Arch Build from Source (SM 12.0 RTX 50 + SM 8.9 RTX 40)
REM Produces: out\nvngx.dll (single-file, weight-free drop-in NGX proxy)
REM ============================================================================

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

REM 2. Check CUDA Toolkit (SM 12.0 + SM 8.9 requires CUDA 12.8+ / 13.x)
where nvcc >nul 2>&1
if errorlevel 1 (
    echo [ERROR] nvcc not found on PATH. Install NVIDIA CUDA Toolkit 12.8+ for sm_120 and sm_89.
    exit /b 1
)

REM 3. Locate NVIDIA DLSS SDK headers (not bundled in this MIT repo)
if not "%~1"=="" set "DLSS_SDK=%~1"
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

echo === [1/9] Compile Preset K FP8 Mode 16 CUBIN (SM 12.0 - RTX 50) ===
nvcc -ptx -O3 -std=c++20 -arch=sm_120 --use_fast_math -DBPK_F16_ACC=1 -DBPK_FP8=1 -DBPK_L_CATMULL8=0 -diag-suppress 68,177 -I src src\cubin_k_kernels.cu -o build\preset_k_fp8_sm120.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_k_fp8_sm120.ptx' -Raw) -replace '\.target sm_120\b', '.target sm_120, texmode_independent' | Set-Content 'build\preset_k_fp8_sm120.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=sm_120 build\preset_k_fp8_sm120.ptx -o build\preset_k_fp8_sm120.cubin
if errorlevel 1 exit /b 1

echo === [2/9] Compile Preset M v1.6.1 Exact CUBIN (SM 12.0 - RTX 50) ===
nvcc -ptx -O3 -std=c++20 -arch=sm_120 --use_fast_math -DBPM_V13A_APPROX=0 -DBPM_OUT_TEX_MODE=0 -diag-suppress 68,177 -I src\preset_m src\preset_m\cubin_kernels.cu -o build\preset_m_sm120.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_m_sm120.ptx' -Raw) -replace '\.target sm_120\b', '.target sm_120, texmode_independent' | Set-Content 'build\preset_m_sm120.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=sm_120 build\preset_m_sm120.ptx -o build\preset_m_sm120.cubin
if errorlevel 1 exit /b 1

echo === [3/9] Compile Preset M v1.6.1 Fast CUBIN (SM 12.0 - RTX 50) ===
nvcc -ptx -O3 -std=c++20 -arch=sm_120 --use_fast_math -DBPM_POST_CUSTOM -DBPM_POST_SPLAT=2 -DBPM_POST_1TAP=true -DBPM_POST_LOG_BLEND=false -DBPM_POST_SKIP_H2=false -DBPM_SKIP_DISP4B=1 -DBPM_OUT_TEX_MODE=1 -diag-suppress 68,177 -I src\preset_m src\preset_m\cubin_kernels.cu -o build\preset_m_sm120_fast.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_m_sm120_fast.ptx' -Raw) -replace '\.target sm_120\b', '.target sm_120, texmode_independent' | Set-Content 'build\preset_m_sm120_fast.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=sm_120 build\preset_m_sm120_fast.ptx -o build\preset_m_sm120_fast.cubin
if errorlevel 1 exit /b 1

echo === [4/9] Compile Preset K FP8 Mode 16 CUBIN (SM 8.9 - RTX 40) ===
nvcc -ptx -O3 -std=c++20 -arch=sm_89 --use_fast_math -DBPK_F16_ACC=1 -DBPK_FP8=1 -DBPK_L_CATMULL8=0 -diag-suppress 68,177 -I src src\cubin_k_kernels.cu -o build\preset_k_fp8_sm89.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_k_fp8_sm89.ptx' -Raw) -replace '\.target sm_89\b', '.target sm_89, texmode_independent' | Set-Content 'build\preset_k_fp8_sm89.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=sm_89 build\preset_k_fp8_sm89.ptx -o build\preset_k_fp8_sm89.cubin
if errorlevel 1 exit /b 1

echo === [5/9] Compile Preset M v1.6.1 Exact CUBIN (SM 8.9 - RTX 40) ===
nvcc -ptx -O3 -std=c++20 -arch=sm_89 --use_fast_math -DBPM_V13A_APPROX=0 -DBPM_OUT_TEX_MODE=0 -diag-suppress 68,177 -I src\preset_m src\preset_m\cubin_kernels.cu -o build\preset_m_sm89.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_m_sm89.ptx' -Raw) -replace '\.target sm_89\b', '.target sm_89, texmode_independent' | Set-Content 'build\preset_m_sm89.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=sm_89 build\preset_m_sm89.ptx -o build\preset_m_sm89.cubin
if errorlevel 1 exit /b 1

echo === [6/9] Compile Preset M v1.6.1 Fast CUBIN (SM 8.9 - RTX 40) ===
nvcc -ptx -O3 -std=c++20 -arch=sm_89 --use_fast_math -DBPM_POST_CUSTOM -DBPM_POST_SPLAT=2 -DBPM_POST_1TAP=true -DBPM_POST_LOG_BLEND=false -DBPM_POST_SKIP_H2=false -DBPM_SKIP_DISP4B=1 -DBPM_OUT_TEX_MODE=1 -diag-suppress 68,177 -I src\preset_m src\preset_m\cubin_kernels.cu -o build\preset_m_sm89_fast.ptx
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "(Get-Content 'build\preset_m_sm89_fast.ptx' -Raw) -replace '\.target sm_89\b', '.target sm_89, texmode_independent' | Set-Content 'build\preset_m_sm89_fast.ptx' -NoNewline"
if errorlevel 1 exit /b 1
ptxas -O3 -arch=sm_89 build\preset_m_sm89_fast.ptx -o build\preset_m_sm89_fast.cubin
if errorlevel 1 exit /b 1

echo === [7/9] Assemble NGX forwarding thunks ^& embed SM 12.0 + SM 8.9 CUBINs ===
ml64 /nologo /c /Fo build\nvngx_forward.obj src\nvngx_forward.asm
if errorlevel 1 exit /b 1
rc /nologo /I src /fo build\nvngx_assets.res src\nvngx_assets.rc
if errorlevel 1 exit /b 1

echo === [8/9] Compile C++20 NGX proxy ^& built-in weight extractors ===
cl /nologo /O2 /EHsc /MT /std:c++20 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I src /I "%DLSS_SDK%\include" /c src\blackwell_combined_nvngx.cpp /Fo:build\blackwell_combined_nvngx.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /MT /std:c++20 /DNDEBUG /DBPK_EXTRACT_LIB /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I src /c src\bpk_extract.cpp /Fo:build\bpk_extract_lib.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /MT /std:c++20 /DNDEBUG /DBPM_EXTRACT_LIB /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I src\preset_m /c src\preset_m\bpm_extract.cpp /Fo:build\bpm_extract_lib.obj
if errorlevel 1 exit /b 1

echo === [9/9] Link out\nvngx.dll ===
link /nologo /DLL /DEBUG:NONE /PDBALTPATH:none /DEF:src\nvngx.def /OUT:out\nvngx.dll /IMPLIB:build\nvngx.lib build\blackwell_combined_nvngx.obj build\bpk_extract_lib.obj build\bpm_extract_lib.obj build\nvngx_forward.obj build\nvngx_assets.res d3d12.lib d3d11.lib dxgi.lib dxguid.lib advapi32.lib user32.lib
if errorlevel 1 exit /b 1

echo.
echo === BUILD OK: out\nvngx.dll ===
