@echo off
REM ============================================================
REM  dsi-lsl one-click launcher (Windows)
REM
REM  Double-click this file (or run from a cmd prompt). It will:
REM    1. activate the local virtualenv (run install.bat first if missing)
REM    2. start the dsi2lsl bridge in a separate window on COM3
REM    3. wait for the LSL stream to come up
REM    4. open the real-time EEG plot
REM
REM  Optional argument: COM port (defaults to COM3)
REM      run.bat            -> COM3
REM      run.bat COM5       -> COM5
REM ============================================================
setlocal ENABLEDELAYEDEXPANSION
cd /d "%~dp0"

set "REPO=%CD%"
set "VENV=%REPO%\.venv"
set "VENDOR=%REPO%\vendor\dsi2lsl"
set "PORT=%~1"

REM ---- 0. Make sure install has run -------------------------------------
if not exist "%VENV%\Scripts\python.exe" (
    echo Virtualenv not found at %VENV%.
    echo Run install.bat first ^(double-click it^), then try again.
    pause
    exit /b 1
)
if not exist "%VENDOR%\dsi2lsl.exe" (
    echo dsi2lsl.exe not found at %VENDOR%.
    echo Run install.bat first to set up the bridge.
    pause
    exit /b 1
)
set "VPY=%VENV%\Scripts\python.exe"

REM ---- 0b. Auto-detect the COM port if the user did not pass one --------
if "%PORT%"=="" (
    echo Auto-detecting DSI Bluetooth COM port...
    for /f "usebackq delims=" %%P in (`"%VPY%" -m dsi_lsl find-port 2^>nul`) do set "PORT=%%P"
    if "!PORT!"=="" (
        echo.
        echo Could not auto-detect a DSI dongle. Available ports:
        "%VPY%" -m dsi_lsl find-port --all
        echo.
        set /p "PORT=Enter COM port ^(e.g. COM3^): "
        if "!PORT!"=="" (
            echo Aborted.
            pause
            exit /b 1
        )
    ) else (
        echo Detected !PORT!.
    )
)

REM ---- 1. warn if DSI Streamer is holding the COM port ------------------
tasklist /FI "IMAGENAME eq DSI-Streamer*" 2>nul | find /I "DSI-Streamer" >nul
if not errorlevel 1 (
    echo.
    echo *** DSI Streamer appears to be running. ***
    echo It holds %PORT% exclusively, so dsi2lsl will fail to open it.
    echo Close DSI Streamer, then press any key to continue...
    pause >nul
)

REM ---- 2. start dsi2lsl in its own window -------------------------------
echo.
echo Starting dsi2lsl bridge on %PORT% in a new window...
start "dsi2lsl bridge (%PORT%)" cmd /k "scripts\start_dsi2lsl.bat %PORT%"

REM ---- 3. wait for the LSL stream to come up ----------------------------
echo Waiting for the LSL stream to come up...
set /a TRIES=0
:wait_loop
set /a TRIES+=1
"%VPY%" -m dsi_lsl list --timeout 1 >nul 2>&1
if not errorlevel 1 goto :stream_up
if !TRIES! geq 12 (
    echo.
    echo Timed out waiting for an LSL stream. Check the dsi2lsl window for errors.
    echo Common causes:
    echo   - DSI Streamer still running ^(release the COM port^)
    echo   - Wrong COM port ^(try: run.bat COM4^)
    echo   - Headset off, dongle not plugged in
    pause
    exit /b 1
)
timeout /t 1 /nobreak >nul
goto :wait_loop

:stream_up
echo.
echo === Visible LSL streams ===
"%VPY%" -m dsi_lsl list --timeout 2

echo.
echo Opening real-time EEG plot. Close the plot window to stop.
"%VPY%" -m dsi_lsl plot --name WS-default

echo.
echo Plot window closed. The dsi2lsl bridge is still running in the
echo other window — close it when you're done.
pause
endlocal
