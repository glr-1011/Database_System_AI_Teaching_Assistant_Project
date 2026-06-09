@echo off
REM 统计功能快速测试脚本
REM 用于快速测试统计API端点

echo ========================================
echo 统计功能快速测试
echo ========================================
echo.

set API_URL=http://localhost:8000

echo [1/4] 测试健康检查...
curl -s %API_URL%/api/health
echo.
echo.

echo [2/4] 测试API信息...
curl -s %API_URL%/api/info
echo.
echo.

echo [3/4] 测试基本统计信息...
curl -s %API_URL%/api/stats
echo.
echo.

echo [4/4] 测试统计详情...
curl -s %API_URL%/api/stats/details
echo.
echo.

echo ========================================
echo 测试完成
echo ========================================
echo.
echo 如需查看可视化测试页面，请访问:
echo http://localhost:8000/static/test_statistics.html
echo.
pause
