@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No se encontro el entorno .venv. Ejecuta primero la instalacion.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m app.main %*
