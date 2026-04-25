@echo off
chcp 65001
echo ==============================================
echo          🌳 小塘榕树 API 服务启动
echo ==============================================
cd /d "%~dp0"
cd 03_API服务
python api_server.py
pause