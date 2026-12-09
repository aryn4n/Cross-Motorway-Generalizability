@echo off
cd /d "%~dp0"
set "JUPYTER_PATH=%~dp0.jupyter\share\jupyter"
set "JUPYTER_RUNTIME_DIR=%~dp0.jupyter\runtime"
set "IPYTHONDIR=%~dp0.jupyter\ipython"
set "MPLCONFIGDIR=%~dp0.jupyter\matplotlib"
"%~dp0.venv\Scripts\python.exe" -m jupyterlab "%~dp0Motorway_Severity_Study.ipynb"
