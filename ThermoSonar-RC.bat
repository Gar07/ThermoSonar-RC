@echo off
setlocal
cd /d "%~dp0"
if exist "dist\ThermoSonar-RC\ThermoSonar-RC.exe" (
    start "" "dist\ThermoSonar-RC\ThermoSonar-RC.exe"
) else (
    python thermosonar_app.py %*
)
