@echo off
REM Restart the Ume v1 Kaggle watcher when it is not running.
setlocal
set WATCHER_PID_FILE=%TEMP%\ume_kaggle_watcher.pid
set LOG=H:\my\Minimax\Ume\.tools\kaggle_watch.log

REM Is a watcher still alive?
if exist "%WATCHER_PID_FILE%" (
  for /f "tokens=2" %%p in ('tasklist /FI "PID eq %WATCHER_PID_FILE%" 2^>nul ^| find "python"') do (
    if not "%%p"=="" (
      echo watcher already running, nothing to do
      exit /b 0
    )
  )
)

cd /d "H:\my\Minimax\Ume\Ume v1"
start "" /b cmd /c "python cloud\kaggle_push_watch.py --owner lozysikt --max-wait-minutes 4320 --poll-seconds 60 > "%LOG%" 2>&1"
echo watcher started
