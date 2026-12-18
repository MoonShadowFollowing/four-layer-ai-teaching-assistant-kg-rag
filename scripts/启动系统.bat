@echo off
setlocal
pushd "%~dp0.."
where python >nul 2>nul
if errorlevel 1 (
 echo Please install Python 3.10+ and enable PATH.
 pause
 exit /b 1
)
python app.py
if errorlevel 1 pause
popd
