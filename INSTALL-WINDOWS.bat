@echo off
chcp 65001 >nul
title Install MOHSEN AI Local Requirements
echo.
echo Installing requirements for MOHSEN AI Slideshow Studio
echo.
where winget >nul 2>nul
if errorlevel 1 (
  echo Windows Package Manager winget was not found.
  echo Install Node.js 20+ and FFmpeg manually, then run START-WINDOWS.bat.
  echo Node.js: https://nodejs.org/
  echo FFmpeg: https://ffmpeg.org/download.html
  pause
  exit /b 1
)
where node >nul 2>nul
if errorlevel 1 (
  echo Installing Node.js LTS...
  winget install --id OpenJS.NodeJS.LTS -e --accept-package-agreements --accept-source-agreements
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo Installing FFmpeg...
  winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
)
echo.
echo Installation command finished.
echo Close this window, open a NEW terminal, then run START-WINDOWS.bat.
pause
