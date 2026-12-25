@echo off
cd /d "%~dp0"
echo === Neon Hoagie Regression ML: Download & Train (Live + Strict 2026 OOS) ===
python train.py --refresh
if %ERRORLEVEL% NEQ 0 (
    echo Training failed!
    pause
    exit /b %ERRORLEVEL%
)
echo.
echo === Exporting Fused ONNX Bundles (Zero-Recompile Hot-Reload) ===
python to_onnx.py
if %ERRORLEVEL% NEQ 0 (
    echo ONNX export failed!
    pause
    exit /b %ERRORLEVEL%
)
python compare_parity.py
pause
