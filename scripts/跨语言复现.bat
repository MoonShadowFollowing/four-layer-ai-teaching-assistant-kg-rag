@echo off
cd /d "%~dp0..\crossrag"
python train.py
if errorlevel 1 goto end
python evaluate.py
if errorlevel 1 goto end
python test_crossrag.py
:end
pause
