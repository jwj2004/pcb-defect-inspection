@echo off
chcp 65001 >nul
cd /d %~dp0
set PYTHONPATH=%cd%
set PCB_DB_DIALECT=sqlite

REM 优先用本机 python；否则回退到 face_recognition 虚拟环境
set PY=
where python >nul 2>&1 && set PY=python
if "%PY%"=="" if exist "%~dp0..\face_recognition\face\Scripts\python.exe" (
  set "PY=%~dp0..\face_recognition\face\Scripts\python.exe"
)
if "%PY%"=="" (
  echo 未找到可用 Python。请先安装或指定虚拟环境。
  pause
  exit /b 1
)

echo 使用: %PY%
echo 打开页面: http://127.0.0.1:8000
"%PY%" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
pause
