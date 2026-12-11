@echo off
chcp 65001 >nul
title MOHSEN AI Slideshow Studio
cd /d "%~dp0"
echo.
echo  MOHSEN AI Slideshow Studio - Local Launcher
echo  -------------------------------------------
where node >nul 2>nul
if errorlevel 1 (
  echo Node.js is not installed.
  echo Run INSTALL-WINDOWS.bat first, or install Node.js 20+.
  pause
  exit /b 1
)
where npm >nul 2>nul
if errorlevel 1 (
  echo npm was not found. Reinstall Node.js and enable PATH.
  pause
  exit /b 1
)
if not exist node_modules (
  echo Installing project dependencies...
  call npm install
  if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
  )
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo WARNING: FFmpeg was not found. MP4 rendering will not work until FFmpeg is installed.
)
if not exist .env if exist .env.example copy .env.example .env >nul
echo.
echo Starting local app at http://localhost:8080
echo Keep this window open while using the app.
echo Press Ctrl+C to stop.
echo.
start "" http://localhost:8080
call npm start
pause
