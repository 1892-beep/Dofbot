@echo off
setlocal
set "PYTHONIOENCODING=utf-8"
if defined DOFBOT_PYTHON goto run
set "DOFBOT_PYTHON=%LOCALAPPDATA%\Arduino15\packages\rp2040\tools\pqt-python3\1.0.1-base-3a57aed\python.exe"
if exist "%DOFBOT_PYTHON%" goto run
set "DOFBOT_PYTHON=python"
:run
"%DOFBOT_PYTHON%" -B "%~dp0windows_entry.py" %*
exit /b %ERRORLEVEL%
