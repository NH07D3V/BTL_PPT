@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Toan cho May hoc - Thu vien bai toan mlmath

cd /d "%~dp0"

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8765"
set "URL=http://127.0.0.1:%PORT%"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "OPENBLAS_NUM_THREADS=1"
set "PYTHONPATH=%~dp0src;%~dp0"

echo ================================================================
echo   TOAN CHO MAY HOC - THU VIEN BAI TOAN, MO PHONG ^& KHO TANG
echo   Thu muc: %~dp0
echo ================================================================
echo.

if not exist "%VENV_PY%" (
    echo [1/3] Chua thay moi truong ao .venv - dang khoi tao tu dong...
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3 -m venv "%~dp0.venv"
    ) else (
        where python >nul 2>&1
        if errorlevel 1 (
            echo [LOI] Khong tim thay Python 3.10+ tren may.
            echo Hay cai Python tai https://www.python.org/downloads/
            echo va tich chon "Add python.exe to PATH", sau do chay lai file nay.
            echo.
            pause
            exit /b 1
        )
        python -m venv "%~dp0.venv"
    )
    if errorlevel 1 (
        echo [LOI] Khong tao duoc moi truong ao .venv.
        pause
        exit /b 1
    )
)

echo [2/3] Kiem tra thu vien Python (numpy, scipy, cvxopt, mlmath)...
"%VENV_PY%" -c "import numpy, scipy, sympy, cvxopt, mlmath" >nul 2>&1
if errorlevel 1 (
    echo       Dang cai dat cac goi can thiet tu requirements.txt...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo [LOI] Cai dat requirements.txt that bai. Xem chi tiet trong SETUP.md.
        pause
        exit /b 1
    )
    "%VENV_PY%" -m pip install -e "%~dp0." --no-build-isolation
    if errorlevel 1 (
        echo [LOI] Khong cai duoc package mlmath (-e .). Xem chi tiet trong SETUP.md.
        pause
        exit /b 1
    )
)

"%VENV_PY%" -c "import socket, sys; s = socket.socket(); res = s.connect_ex(('127.0.0.1', %PORT%)); s.close(); sys.exit(0 if res == 0 else 1)" >nul 2>&1
if not errorlevel 1 (
    echo [OK] May chu da chay san tai %URL%
    echo      Dang mo trinh duyet...
    start "" "%URL%"
    exit /b 0
)

echo [3/3] Dang khoi dong may chu web tai %URL% ...
echo       Trinh duyet se tu dong mo khi may chu san sang.
echo       Nhan Ctrl + C trong cua so nay de dung may chu.
echo.

"%VENV_PY%" -m app.server --port %PORT% --open

if errorlevel 1 (
    echo.
    echo [LOI] May chu dung dot ngot. Kiem tra thong bao o tren hoac xem SETUP.md.
    pause
)
endlocal
