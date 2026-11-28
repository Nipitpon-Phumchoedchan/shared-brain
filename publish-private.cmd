@echo off
setlocal
if exist "%~dp0venv\Scripts\python.exe" (
  "%~dp0venv\Scripts\python.exe" "%~dp0publish_private.py" %*
) else (
  python "%~dp0publish_private.py" %*
)
exit /b %ERRORLEVEL%
