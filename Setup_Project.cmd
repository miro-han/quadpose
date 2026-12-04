@echo off
setlocal
cd /d "%~dp0"
if not "%~1"=="" if /i not "%~1"=="--sam" (
    echo Usage: Setup_Project.cmd [--sam]
    exit /b 2
)
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>nul
if errorlevel 1 goto python
py -3 -m venv .venv
goto created
:python
python -m venv .venv
:created
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info >= (3,10), 'Python 3.10 or newer required'"
if errorlevel 1 goto failed
rem Remove metadata from earlier editable or wheel installations in this venv.
".venv\Scripts\python.exe" -m pip uninstall -y team7-plate-tracking
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -e ".[capture,replay]"
if errorlevel 1 goto failed
if /i not "%~1"=="--sam" goto ready
".venv\Scripts\python.exe" -m pip install -r perception\segmentation\requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m perception.segmentation.setup_sam2
if errorlevel 1 goto failed
:ready
if not exist "studio\frontend\dist\index.html" (
    echo Studio frontend is missing. See the frontend build steps in README.md.
    goto failed
)
echo QuadPose Studio setup complete. Open QuadPose_Studio.cmd.
if "%~1"=="" echo For optional SAM video segmentation, run Setup_Project.cmd --sam.
pause
exit /b 0
:failed
echo QuadPose Studio setup failed. Check the error above. Python 3.10 or newer and internet are required for setup.
pause
exit /b 1
