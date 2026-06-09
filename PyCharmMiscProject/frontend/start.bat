@echo off
echo ========================================
echo 数据库课程AI助教系统 - 前端启动
echo ========================================
echo.
echo 正在启动本地服务器...
echo 服务地址: http://localhost:8080
echo.
echo 按 Ctrl+C 停止服务
echo ========================================
echo.

:: 切换到脚本所在目录
cd /d "%~dp0"

C:\Users\churi\AppData\Local\Programs\Python\Python313\python.exe -m http.server 8080

pause
