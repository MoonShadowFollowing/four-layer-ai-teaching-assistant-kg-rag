@echo off
setlocal
pushd "%~dp0.."
python integration.py
if errorlevel 1 goto failed
python test_integration.py
if errorlevel 1 goto failed
echo Experiments and tests completed.
pause
popd
exit /b 0
:failed
echo Failed. See the error above.
pause
popd
exit /b 1
