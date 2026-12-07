@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "result=%ERRORLEVEL%"
echo.
if not "%result%"=="0" echo Installation failed. Check the output and data\install-logs.
pause
exit /b %result%
