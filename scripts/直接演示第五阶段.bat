@echo off
cd /d "%~dp0.."
if not exist app.py (echo Extract ALL files before starting. & pause & exit /b 1)
python demo5.py
if errorlevel 1 pause
