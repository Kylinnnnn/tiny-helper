@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
set "DATASET_PATH=%CD%\dataset"
set "CONTAINER_NAME=tiny-helper"
set "IMAGE_NAME=tiny-helper"

:MENU
echo 1. Build Docker image
set /p build_choice="Build image? (y/n): "
if /i "%build_choice%"=="y" (
    docker build -t %IMAGE_NAME% .
)
echo 2. Run and enter container
set /p run_choice="Run and enter container? (y/n): "
if /i "%run_choice%"=="y" (
    docker inspect -f "exists" %CONTAINER_NAME% 2>nul | findstr /i "exists" >nul
    if not errorlevel 1 (
        echo Container %CONTAINER_NAME% already exists.
        set /p recreate_choice="Remove old container and recreate? (y/n): "
        if /i "!recreate_choice!"=="y" (
            docker rm -f %CONTAINER_NAME%
        ) else (
            echo Keeping existing container. Use option 3 to enter it.
            goto END
        )
    )
    docker run -it --name %CONTAINER_NAME% -v "%DATASET_PATH%:/app/dataset" %IMAGE_NAME% /bin/bash
    goto END
)
echo 3. Enter existing container
set /p exec_choice="Enter existing container? (y/n): "
if /i "%exec_choice%"=="y" (
    docker inspect -f "exists" %CONTAINER_NAME% 2>nul | findstr /i "exists" >nul
    if errorlevel 1 (
        echo Container %CONTAINER_NAME% does not exist. Please use option 2 to create it first.
        goto END
    )
    docker inspect -f "{{.State.Running}}" %CONTAINER_NAME% 2>nul | findstr /i "true" >nul
    if errorlevel 1 (
        echo Container is not running. Starting it...
        docker start %CONTAINER_NAME%
    ) else (
        echo Container is already running.
    )
    docker exec -it %CONTAINER_NAME% /bin/bash
    goto END
)
echo 4. Stop container
set /p stop_choice="Stop container? (y/n): "
if /i "%stop_choice%"=="y" (
    docker stop %CONTAINER_NAME%
)
:END
endlocal
