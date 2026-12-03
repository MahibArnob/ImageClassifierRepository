@echo off
setlocal
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
    echo ERROR: Docker was not found. Install and start Docker Desktop first.
    exit /b 1
)

docker info >nul 2>nul
if errorlevel 1 (
    echo ERROR: Docker Desktop is not running.
    exit /b 1
)

if not defined WORKERS set "WORKERS=2"
if not exist ".cache\torch" mkdir ".cache\torch"

set "IMAGE=compression-robustness:gpu"
echo Building the GPU-enabled project image...
docker build -t "%IMAGE%" .
if errorlevel 1 (
    echo ERROR: Docker image build failed.
    exit /b 1
)

echo Running tests, downloading Imagenette if needed, and starting the full experiment...
docker run --gpus all --rm --shm-size=2g ^
    -e WORKERS=%WORKERS% ^
    -v "%CD%:/workspace" ^
    -v "%CD%\.cache\torch:/root/.cache/torch" ^
    -w /workspace ^
    "%IMAGE%" bash scripts/docker_run.sh
if errorlevel 1 (
    echo ERROR: The container run failed. Completed checkpoints and results remain in this folder.
    exit /b 1
)

echo.
echo Project complete. Check the ckpt and results folders.
endlocal
