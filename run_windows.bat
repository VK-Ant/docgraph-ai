@echo off
setlocal
if not exist ".venv\Scripts\python.exe" python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo Starting DocGraph AI...
.venv\Scripts\python.exe -m streamlit run app.py
pause
