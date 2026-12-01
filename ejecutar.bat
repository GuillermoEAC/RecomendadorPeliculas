@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" (
    "%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" main.py
    goto :end
)

where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    py main.py
    goto :end
)

python main.py

:end
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Hubo un error al iniciar la aplicacion. Presiona una tecla para salir...
    pause >nul
)
