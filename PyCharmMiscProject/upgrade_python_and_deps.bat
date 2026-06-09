@echo off
REM Python版本升级和依赖安装脚本
REM 此脚本将帮助您使用Python 3.14创建虚拟环境并安装所有依赖

echo ========================================
echo Python虚拟环境创建脚本
echo ========================================
echo.

echo 检查Python 3.14是否已安装...
py -3.14 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python 3.14未安装，请先从以下地址下载安装:
    echo https://www.python.org/downloads/
    echo.
    echo 安装时请勾选 "Add Python to PATH"
    pause
    exit /b 1
)

echo Python 3.14已安装
echo.

echo 创建虚拟环境...
if exist venv (
    echo 虚拟环境已存在，删除旧环境...
    rmdir /s /q venv
)

py -3.14 -m venv venv
if %errorlevel% neq 0 (
    echo 虚拟环境创建失败
    pause
    exit /b 1
)

echo 虚拟环境创建成功
echo.

echo 激活虚拟环境...
call venv\Scripts\activate.bat

echo.
echo 升级pip...
python -m pip install --upgrade pip

echo.
echo 安装项目依赖...
pip install -r api\requirements.txt

echo.
echo 安装spaCy...
pip install spacy
python -m spacy download zh_core_web_sm

echo.
echo 安装pysqlite3-binary (解决sqlite3版本问题)...
pip install pysqlite3-binary

echo.
echo ========================================
echo 安装完成！
echo ========================================
echo.
echo 使用新环境的方法:
echo 1. 运行: venv\Scripts\activate.bat
echo 2. 然后可以正常运行项目
echo.

pause
