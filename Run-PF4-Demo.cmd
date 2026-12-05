@echo off
setlocal
title ECE 492 - Satellite Region Classifier Demo
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo The PF4 Python environment is missing. Open the PF4 project folder and check the README.
    set "PF4_EXIT_CODE=1"
    goto finish
)

echo Loading the saved PF4 models and three demo images...
".venv\Scripts\python.exe" -u "demo_predict.py" --examples
set "PF4_EXIT_CODE=%ERRORLEVEL%"
if not "%PF4_EXIT_CODE%"=="0" echo Demo failed. See the error above.

:finish
popd
if /I not "%~1"=="--no-pause" (
    echo.
    pause
)
exit /b %PF4_EXIT_CODE%
