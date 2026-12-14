@echo off
REM ============================================================
REM  dsi-lsl GUI launcher (Windows)
REM
REM  Opens the unified Qt control panel — one window with tabs for
REM  Connect / Streams / Plot / Record / Markers / Impedance.
REM
REM  Run install.bat first.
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

"%VENV%\Scripts\python.exe" -m dsi_lsl gui
endlocal
