@echo off
REM Convenience launcher for the Wearable Sensing dsi2lsl bridge.
REM
REM Usage:
REM     scripts\start_dsi2lsl.bat                 -> COM3, name WS-default
REM     scripts\start_dsi2lsl.bat COM5            -> COM5, name WS-default
REM     scripts\start_dsi2lsl.bat COM5 lab-eeg    -> COM5, name lab-eeg
REM
REM IMPORTANT: DSI Streamer must NOT be running while this script is active —
REM it holds the COM port exclusively and dsi2lsl will fail to open it.
REM
REM dsi2lsl.exe is looked for in (in order):
REM   1. <repo>\vendor\dsi2lsl\dsi2lsl.exe              (recommended; set up by install.bat)
REM   2. %DSI2LSL_DIR%\dsi2lsl.exe                      (env var override)

setlocal
set "PORT=%~1"
set "STREAM=%~2"
if "%PORT%"=="" set "PORT=COM3"
if "%STREAM%"=="" set "STREAM=WS-default"

set "REPO_ROOT=%~dp0.."

set "DSI2LSL_EXE="
if exist "%REPO_ROOT%\vendor\dsi2lsl\dsi2lsl.exe" (
    set "DSI2LSL_EXE=%REPO_ROOT%\vendor\dsi2lsl\dsi2lsl.exe"
) else if defined DSI2LSL_DIR (
    if exist "%DSI2LSL_DIR%\dsi2lsl.exe" set "DSI2LSL_EXE=%DSI2LSL_DIR%\dsi2lsl.exe"
)

if not defined DSI2LSL_EXE (
    echo dsi2lsl.exe not found.
    echo.
    echo Expected at:
    echo     %REPO_ROOT%\vendor\dsi2lsl\dsi2lsl.exe
    echo or set the DSI2LSL_DIR environment variable to a folder that
    echo contains dsi2lsl.exe.
    echo.
    echo Run install.bat first ^(it will download/copy the bridge for you^),
    echo or get the release ZIP from
    echo     https://github.com/WearableSensing/LSL/releases
    echo and extract it to vendor\dsi2lsl\ inside this repo.
    exit /b 1
)

echo Starting dsi2lsl on %PORT%  (LSL stream name: %STREAM%)
echo Using:  %DSI2LSL_EXE%
echo (Close DSI Streamer if it's holding the COM port.)
echo.
"%DSI2LSL_EXE%" --port=%PORT% --lsl-stream-name=%STREAM%
endlocal
