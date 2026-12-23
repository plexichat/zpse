@echo off
setlocal enabledelayedexpansion
rem Run every normal test suite plus test_parity under MSVC with Win32 threads.
rem Loads the latest x64 C toolchain with vswhere when cl.exe is not already on PATH.
set "REPO=%~dp0..\.."
for %%I in ("%REPO%") do set "REPO=%%~fI"
if defined VSCMD_VER goto have_vc
where cl >nul 2>nul
if not errorlevel 1 goto have_vc
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vswhere
set "VS="
for /f "usebackq tokens=*" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%I"
if not defined VS goto no_vs
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
if errorlevel 1 goto vc_failed
where cl >nul 2>nul
if errorlevel 1 goto vc_failed
:have_vc
if not exist "%TEMP%\zpse-tests-msvc" mkdir "%TEMP%\zpse-tests-msvc"
pushd "%TEMP%\zpse-tests-msvc"
set "FAIL=0"
for /f "usebackq tokens=1" %%T in (`findstr /b /v "^#" "%REPO%\tests\runners\suites.txt"`) do call :run_suite %%T
call :run_parity
if "%FAIL%"=="0" (
    echo ALL MSVC SUITES PASS
) else (
    echo MSVC FAILURES PRESENT
)
popd
if not "%FAIL%"=="0" exit /b 1
exit /b 0

:no_vswhere
echo MSVC UNAVAILABLE: vswhere.exe not found.
exit /b 1

:no_vs
echo MSVC UNAVAILABLE: no Visual Studio C toolchain found.
exit /b 1

:vc_failed
echo MSVC UNAVAILABLE: vcvars64.bat failed.
exit /b 1

:run_suite
set "NAME=%~1"
if "%NAME%"=="" exit /b
echo === build %NAME% ^(MSVC^) ===
cl /nologo /std:c11 /O2 /W4 /DZPSE_MT /D_CRT_SECURE_NO_WARNINGS /I"%REPO%\include" /I"%REPO%\tests\corpus" "%REPO%\tests\suites\%NAME%.c" "%REPO%\src\zpse_unity.c" /Fe:%NAME%.exe
if errorlevel 1 (
    echo BUILD FAILED: %NAME%
    set "FAIL=1"
    exit /b
)
echo === run %NAME% ===
.\%NAME%.exe
if errorlevel 1 (
    echo SUITE FAILED: %NAME%
    set "FAIL=1"
)
exit /b

:run_parity
echo === build test_parity ^(MSVC^) ===
cl /nologo /std:c11 /O2 /W4 /DZPSE_MT /D_CRT_SECURE_NO_WARNINGS /I"%REPO%\include" /I"%REPO%\tests\corpus" "%REPO%\tests\suites\test_parity.c" "%REPO%\src\zpse_unity.c" /Fe:test_parity.exe
if errorlevel 1 (
    echo BUILD FAILED: test_parity
    set "FAIL=1"
    exit /b
)
echo === run test_parity ===
.\test_parity.exe
if errorlevel 1 (
    echo SUITE FAILED: test_parity
    set "FAIL=1"
)
exit /b
