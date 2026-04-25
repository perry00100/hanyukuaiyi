@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ========================================
echo 汉语快译 GitHub 上传脚本
echo ========================================
echo.

set /p GH_TOKEN="请输入GitHub Personal Access Token (需要repo权限): "

if "%GH_TOKEN%"=="" (
    echo 错误: Token不能为空
    pause
    exit /b 1
)

cd /d "%~dp0"

echo.
echo [1/5] 初始化Git仓库...
if not exist ".git" (
    git init
    git config user.name "perry00100"
    git config user.email "qclaw2026@qq.com"
)

echo.
echo [2/5] 配置.gitignore...
echo # Python > .gitignore
echo __pycache__/ >> .gitignore
echo *.py[cod] >> .gitignore
echo *.safetensors >> .gitignore
echo *.bin >> .gitignore
echo *.pth >> .gitignore
echo *.pt >> .gitignore
echo .DS_Store >> .gitignore
echo 00_模型核心/ >> .gitignore
echo 01_语料数据/train_小塘榕树.jsonl >> .gitignore
echo CCTC.zip >> .gitignore

echo.
echo [3/5] 添加文件...
git add .
git status

echo.
echo [4/5] 提交代码...
git commit -m "汉语快译 VER:0.0.01 初始版本

- 文本压缩模型
- 基于Qwen1.5-0.5B-Chat + LoRA
- 版本: 0.0.01"

echo.
echo [5/5] 创建GitHub仓库并推送...
curl -s -X POST https://api.github.com/user/repos ^
    -H "Authorization: token %GH_TOKEN%" ^
    -H "Accept: application/vnd.github.v3+json" ^
    -d "{\"name\":\"hanyukuaiyi\",\"private\":false,\"description\":\"汉语快译 - 文本压缩编译模型 VER:0.0.01\"}"

git remote add origin https://perry00100:%GH_TOKEN%@github.com/perry00100/hanyukuaiyi.git
git branch -M main
git push -u origin main --force

echo.
echo ========================================
echo 上传完成!
echo 仓库地址: https://github.com/perry00100/hanyukuaiyi
echo ========================================
pause