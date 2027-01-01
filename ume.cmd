@echo off
rem Ume v1 launcher for cmd.exe
setlocal
set "UME_ROOT=%~dp0"
python -m ume %*
