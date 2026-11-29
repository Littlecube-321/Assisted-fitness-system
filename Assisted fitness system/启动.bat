@echo off
chcp 65001 >nul
title 辅助健身动作评估系统
cd /d "%~dp0"

rem 找一个能用的 python（只要 numpy，不需要 torch）
set PY=
if exist "C:\Users\Lenovo\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" set PY=C:\Users\Lenovo\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe
if not defined PY if exist "D:\sapiens2\python312\python.exe" set PY=D:\sapiens2\python312\python.exe
if not defined PY (
  where python >nul 2>nul && set PY=python
)
if not defined PY (
  echo 没有找到 python，请先把 python 装好，或改这个 bat 里的路径。
  pause
  exit /b 1
)

echo 正在启动本地服务，两秒后自动打开浏览器...
echo 用完之后，直接关掉这个窗口就等于退出。
start "" cmd /c "timeout /t 2 >nul & start http://127.0.0.1:8765/"
"%PY%" -m afs.web.server 8765
echo.
echo 服务已停止。
pause
