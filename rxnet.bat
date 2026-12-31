@echo off
rem rxnet: double-click for the interactive menu, or run e.g.  rxnet network styrene --depth 3
cd /d "%~dp0"
call :findpy
if not defined RXNET_PY goto :notinstalled
"%RXNET_PY%" -m rxnet %*
if "%~1"=="" pause
exit /b %errorlevel%

:findpy
set "RXNET_PY="
if defined RXNET_HOME if exist "%RXNET_HOME%\.venv\Scripts\python.exe" set "RXNET_PY=%RXNET_HOME%\.venv\Scripts\python.exe"
if not defined RXNET_PY if exist "%LOCALAPPDATA%\rxnet\.venv\Scripts\python.exe" set "RXNET_PY=%LOCALAPPDATA%\rxnet\.venv\Scripts\python.exe"
if not defined RXNET_PY if exist "%~dp0.venv\Scripts\python.exe" set "RXNET_PY=%~dp0.venv\Scripts\python.exe"
exit /b 0

:notinstalled
echo rxnet is not installed on this computer yet.
echo Double-click install.bat once (needs internet, about 10 GB on C:, 30-90 min), then start rxnet.bat again.
pause
exit /b 1
