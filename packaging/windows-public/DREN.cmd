@echo off
setlocal DisableDelayedExpansion
set "PYTHONHOME="
set "PYTHONPATH="
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
if not exist "%~dp0app\app.py" goto incomplete
if not exist "%~dp0bootstrap.py" goto incomplete
if not exist "%~dp0launch.pyw" goto incomplete
if exist "%~dp0.venv\Scripts\python.exe" goto installed
set "probe=import sys,sysconfig;sys.exit(not (sys.implementation.name=='cpython' and (3,11)<=sys.version_info[:2]<(3,15) and sysconfig.get_platform()=='win-amd64' and not sysconfig.get_config_var('Py_GIL_DISABLED')))"
for %%V in (3.14 3.13 3.12 3.11) do (
    py -%%V -I -B -c "%probe%" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -I -B "%~dp0bootstrap.py" %*
        goto finish
    )
)
python -I -B -c "%probe%" >nul 2>&1
if errorlevel 1 goto missing
python -I -B "%~dp0bootstrap.py" %*
goto finish
:installed
"%~dp0.venv\Scripts\python.exe" -I -B "%~dp0bootstrap.py" %*
:finish
if errorlevel 1 goto failed
exit /b 0
:incomplete
echo Extract the entire DREN ZIP before launching it.
goto failed
:missing
echo Install standard 64-bit CPython 3.11 to 3.14 with pip and the Python launcher.
echo https://www.python.org/downloads/windows/
echo After installing Python, open DREN.cmd again.
:failed
echo For help, see README-WINDOWS.txt in this folder.
pause
exit /b 1
