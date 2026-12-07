@echo off
setlocal
title ThermoSonar-RC Auto-Installer (Windows)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_env.ps1" %*
set EXITCODE=%ERRORLEVEL%
echo.
if %EXITCODE% EQU 0 (
    echo [OK] Instalasi ThermoSonar-RC selesai. Klik ganda ThermoSonar-RC.bat untuk membuka aplikasi!
) else (
    echo [ERROR] Instalasi berhenti dengan kode %EXITCODE%. Periksa pesan di atas.
)
pause
exit /b %EXITCODE%
