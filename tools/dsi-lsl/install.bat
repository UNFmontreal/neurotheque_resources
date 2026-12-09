@echo off
REM ============================================================
REM  dsi-lsl one-click installer (Windows)
REM
REM  Double-click this file. It will:
REM    1. check Python 3.10+ is installed
REM    2. create a local virtualenv in .\.venv
REM    3. install the dsi-lsl Python package + dependencies
REM    4. set up the dsi2lsl bridge under .\vendor\dsi2lsl
REM       (auto-detects existing copies, otherwise prompts to point at one)
REM    5. verify the install
REM
REM  After this, double-click run.bat to launch the EEG plot.
REM ============================================================
setlocal ENABLEDELAYEDEXPANSION
cd /d "%~dp0"

set "REPO=%CD%"
set "VENV=%REPO%\.venv"
set "VENDOR=%REPO%\vendor\dsi2lsl"
set "PYEXE="

echo.
echo === dsi-lsl installer =======================================
echo Repo:      %REPO%
echo Virtualenv: %VENV%
echo Bridge dir: %VENDOR%
echo.

REM ---- 1. Python check --------------------------------------------------
echo [1/5] Checking Python...
where py >nul 2>&1
if not errorlevel 1 (
    py -3 --version >nul 2>&1
    if not errorlevel 1 set "PYEXE=py -3"
)
if not defined PYEXE (
    where python >nul 2>&1
    if not errorlevel 1 set "PYEXE=python"
)
if not defined PYEXE (
    echo.
    echo Python 3.10 or newer is required and was not found on PATH.
    echo Install from:  https://www.python.org/downloads/windows/
    echo During install, tick "Add python.exe to PATH".
    echo.
    pause
    exit /b 1
)
%PYEXE% -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 (
    echo.
    echo Found Python but it is older than 3.10. Upgrade from
    echo     https://www.python.org/downloads/windows/
    pause
    exit /b 1
)
%PYEXE% --version
echo.

REM ---- 2. Virtualenv ----------------------------------------------------
echo [2/5] Creating virtualenv...
if not exist "%VENV%\Scripts\python.exe" (
    %PYEXE% -m venv "%VENV%"
    if errorlevel 1 (
        echo Failed to create virtualenv at %VENV%.
        pause
        exit /b 1
    )
) else (
    echo ^(already exists, reusing^)
)
set "VPY=%VENV%\Scripts\python.exe"
set "VPIP=%VENV%\Scripts\pip.exe"
echo.

REM ---- 3. Install package ----------------------------------------------
echo [3/5] Installing dsi-lsl and dependencies...
"%VPY%" -m pip install --upgrade pip wheel >nul
"%VPY%" -m pip install -e "%REPO%"
if errorlevel 1 (
    echo.
    echo pip install failed. See errors above.
    pause
    exit /b 1
)
echo.

REM ---- 4. dsi2lsl bridge -----------------------------------------------
echo [4/5] Setting up dsi2lsl bridge...
if exist "%VENDOR%\dsi2lsl.exe" (
    echo ^(already present in %VENDOR%^)
    goto :bridge_done
)
if not exist "%VENDOR%" mkdir "%VENDOR%"

REM Probe places where users commonly already have the bridge extracted.
REM 1) the DSI2LSL_DIR env var, 2) typical Downloads layouts, 3) Program Files.
REM Drive-letter / username independent — works on any Windows machine.
set "BRIDGE_SRC="
if defined DSI2LSL_DIR (
    if exist "%DSI2LSL_DIR%\dsi2lsl.exe" set "BRIDGE_SRC=%DSI2LSL_DIR%"
)
if not defined BRIDGE_SRC (
    for %%P in (
        "%USERPROFILE%\Downloads\Release\Release"
        "%USERPROFILE%\Downloads\Release"
        "%USERPROFILE%\Downloads\dsi2lsl\Release\Release"
        "%USERPROFILE%\Downloads\dsi2lsl\Release"
        "%USERPROFILE%\Downloads\dsi2lsl"
        "%USERPROFILE%\Downloads\LSL\Release"
        "%USERPROFILE%\Downloads\LSL"
        "%USERPROFILE%\Downloads\WearableSensing\LSL"
        "%USERPROFILE%\Downloads\WearableSensing"
        "%ProgramFiles%\WearableSensing\LSL"
        "%ProgramFiles(x86)%\WearableSensing\LSL"
    ) do (
        if not defined BRIDGE_SRC if exist "%%~P\dsi2lsl.exe" set "BRIDGE_SRC=%%~P"
    )
)

REM Last resort: ask the user to drop the path in interactively.
if not defined BRIDGE_SRC (
    echo.
    echo dsi2lsl.exe was not found in any standard location.
    echo.
    echo If you have already extracted the Wearable Sensing bridge, paste the
    echo full path to the folder that contains dsi2lsl.exe ^(no quotes^).
    echo Otherwise press Enter to abort, then download from
    echo     https://github.com/WearableSensing/LSL/releases
    echo and re-run install.bat.
    echo.
    set /p "BRIDGE_SRC=Path: "
    if "!BRIDGE_SRC!"=="" (
        echo Aborted.
        pause
        exit /b 1
    )
    if not exist "!BRIDGE_SRC!\dsi2lsl.exe" (
        echo dsi2lsl.exe not found in "!BRIDGE_SRC!".
        pause
        exit /b 1
    )
)

echo Found bridge at  !BRIDGE_SRC!
echo Copying into     %VENDOR%
xcopy /E /I /Y /Q "!BRIDGE_SRC!\*" "%VENDOR%\" >nul
if errorlevel 1 (
    echo Copy failed.
    pause
    exit /b 1
)
:bridge_done
echo.

REM ---- 5. Verify --------------------------------------------------------
echo [5/5] Verifying install...
"%VPY%" -m dsi_lsl --version
if errorlevel 1 (
    echo dsi_lsl import failed.
    pause
    exit /b 1
)
"%VENDOR%\dsi2lsl.exe" --help >nul 2>&1
if errorlevel 1 (
    echo Note: dsi2lsl.exe did not respond to --help cleanly.
    echo If it complains about missing DLLs, install the
    echo "Microsoft Visual C++ Redistributable" from microsoft.com.
)

echo.
echo === Install complete ========================================
echo.
echo Next steps:
echo   1. Make sure DSI Streamer is CLOSED (it locks the COM port).
echo   2. Plug in the DSI Bluetooth dongle and turn the headset on.
echo   3. Double-click  run.bat
echo.
pause
endlocal
