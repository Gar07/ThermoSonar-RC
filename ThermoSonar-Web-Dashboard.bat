@echo off
cd /d "%~dp0"
echo Menjalankan ThermoSonar-RC Web Dashboard (Streamlit)...
python -m streamlit run app.py
pause
