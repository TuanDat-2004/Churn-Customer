@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong Website Du bao Churn H&M (http://127.0.0.1:8000)...
echo Nhan Ctrl + C hoac dong cua so nay de tat server.
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
".\venv\Scripts\python.exe" -m uvicorn backend.main:app --reload
pause
