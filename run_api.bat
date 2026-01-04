@echo off
echo ============================================================
echo QuestifyEdu API Server
echo ============================================================
echo.

REM Activate conda environment if exists
call conda activate QuestifyEdu 2>nul

echo Starting API server...
echo API will be available at: http://localhost:5000
echo API docs at: http://localhost:5000/docs
echo.
echo Press Ctrl+C to stop the server
echo.

python api_server.py

pause
