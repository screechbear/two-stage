@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在安装依赖(约 1-2 GB, 首次较慢)...
python -m pip install --upgrade pip
echo.
echo [1/2] torch 2.1.0 + CUDA 12.1
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
echo.
echo [2/2] 其它依赖
python -m pip install torch-geometric==2.4.0 numpy==1.26.4 scipy==1.11.4 matplotlib==3.8.2 tqdm sympy
echo.
echo 安装结束。若不是 NVIDIA 显卡, 请改用 CPU 版 torch:
echo   pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
pause
