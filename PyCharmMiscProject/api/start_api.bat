@echo off
chcp 65001 >nul
echo ========================================
echo 数据库课程AI助教系统 - API服务启动
echo ========================================
echo.
echo 正在启动API服务...
echo 服务地址: http://localhost:8000
echo.
echo 按 Ctrl+C 停止服务
echo ========================================
echo.

cd /d "%~dp0"
..\venv313\Scripts\python.exe app.py

pause