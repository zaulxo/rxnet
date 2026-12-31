@echo off
rem rxnet installer: double-click once on every computer that will run rxnet.
rem Installs the Python environments and models into %LOCALAPPDATA%\rxnet (about 10 GB, 30-90 min).
rem Options are passed on, e.g.  install.bat --check   or   install.bat --core --aizynth
cd /d "%~dp0"

py -3.11 -c "pass" >nul 2>nul
if not errorlevel 1 (
  py -3.11 setup_dependencies.py %*
  goto :end
)
python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,11) else 1)" >nul 2>nul
if not errorlevel 1 (
  python setup_dependencies.py %*
  goto :end
)
echo Python 3.11 was not found on this computer.
echo Install it from https://www.python.org/downloads/release/python-3119/
echo (tick "Add python.exe to PATH" and keep the "py launcher" option), then double-click install.bat again.
echo Git is also needed: https://git-scm.com/download/win

:end
pause
