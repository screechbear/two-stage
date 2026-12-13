@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未在 PATH 中找到 python, 请先安装 Python 3.10/3.11 并勾选 Add to PATH
    pause
    exit /b 1
)

python run_demo.py %*
if errorlevel 1 (
    echo.
    echo [失败] 请查看上方报错; 若提示缺少依赖, 请先双击运行 install_deps.bat
    pause
    exit /b 1
)

echo.
pause
