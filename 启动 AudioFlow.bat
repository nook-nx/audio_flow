@echo off
setlocal
title AudioFlow
cd /d "%~dp0desktop"
if errorlevel 1 goto fail

if not exist "node_modules\electron\dist\electron.exe" (
  echo [1/2] First run, installing dependencies...
  call npm install
  if errorlevel 1 goto fail
)

if not exist "dist\index.html" (
  echo [2/2] Building frontend...
  call npm run build
  if errorlevel 1 goto fail
)

rem Clear ELECTRON_RUN_AS_NODE left behind by editor terminals
set ELECTRON_RUN_AS_NODE=

start "" "node_modules\electron\dist\electron.exe" .
exit /b 0

:fail
echo.
echo Startup failed, see errors above.
pause
exit /b 1
