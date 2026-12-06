@echo off
REM nose3d chatbot - Windows baslatici. Bu dosyanin bulundugu klasorde calisir.
cd /d "%~dp0"
if not exist .venv (
  echo Sanal ortam kuruluyor...
  python -m venv .venv || goto :err
  .venv\Scripts\pip install -r requirements.txt || goto :err
)
if not exist .env (
  copy .env.example .env >nul
  echo .env olusturuldu. Anahtar yoksa demo modunda calisir. Anahtar icin .env dosyasini duzenleyin.
)
echo Test sayfasi: http://localhost:8001
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
goto :eof
:err
echo Kurulum hatasi. Python 3.10+ kurulu mu?
pause
