@echo off
cd /d "C:\Users\churi\OneDrive\Desktop\北京交通大学\大创\PyCharmMiscProject"
echo 正在启动 API 服务器...
echo 使用 Python 环境: learning_app_env
echo.
.\learning_app_env\Scripts\python.exe -m uvicorn api.app:app --host 0.0.0.0 --port 8000
