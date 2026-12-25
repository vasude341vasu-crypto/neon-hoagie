@echo off
cd /d "%~dp0"
python to_onnx.py
if %ERRORLEVEL% NEQ 0 (
    echo ONNX export failed!
    pause
    exit /b %ERRORLEVEL%
)
python compare_parity.py
pause
