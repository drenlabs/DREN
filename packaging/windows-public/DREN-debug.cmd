@echo off
setlocal DisableDelayedExpansion
call "%~dp0DREN.cmd" --debug %*
exit /b %errorlevel%
