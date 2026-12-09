@echo off
REM ============================================================
REM  dsi-lsl doctor launcher (Windows)
REM
REM  Runs every diagnostic check against your install:
REM    - Python version
REM    - dsi-lsl Python package + dependencies
REM    - dsi2lsl bridge binary present and runnable
REM    - DSI Bluetooth dongle visible as a serial port
REM    - The COM port can actually be opened (catches "headset off"
REM      and "DSI Streamer is locking the port" cases)
REM    - liblsl loads and finds a network interface
REM
REM  Run this any time something is not working as expected.
REM ============================================================
setlocal
cd /d "%~dp0"

set "VENV=%CD%\.venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo Virtualenv not found at %VENV%.
    echo Run install.bat first ^(double-click it^), then try again.
    pause
    exit /b 1
)

"%VENV%\Scripts\python.exe" -m dsi_lsl doctor
echo.
pause
endlocal
