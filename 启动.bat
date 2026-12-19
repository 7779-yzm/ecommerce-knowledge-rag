@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d %~dp0
echo ============================================
echo   E-CommRAG 电商企业知识库问答系统
echo ============================================
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 首次运行，创建虚拟环境...
  python -m venv .venv
  if errorlevel 1 goto :error
) else (
  echo [1/3] 虚拟环境已存在
)

echo [2/3] 检查依赖...
.venv\Scripts\python.exe -c "import fastapi, uvicorn, numpy, pymysql, openai" >nul 2>nul
if errorlevel 1 (
  echo       安装依赖中，请稍候...
  .venv\Scripts\python.exe -m pip install -q --disable-pip-version-check -r requirements.txt
  if errorlevel 1 goto :error
)

echo [3/3] 启动服务 http://127.0.0.1:8010
echo       关闭此窗口即可停止服务
.venv\Scripts\python.exe -m app.main --port 8010
goto :eof

:error
echo.
echo 启动失败：请确认已安装 Python 3.9+ 并加入 PATH，或手动执行：
echo   python -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
pause
