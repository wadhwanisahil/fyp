@echo off
REM ========================================
REM  REGFACE - Quick Start Script
REM ========================================
REM  This script starts the application
REM  Run setup.bat first if this is your first time
REM ========================================

echo.
echo ========================================
echo    Starting REGFACE Application
echo ========================================
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo ERROR: Virtual environment not found!
    echo Please run setup.bat first to set up the project.
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Check if dependencies are installed
python -c "import flask" 2>nul
if %errorlevel% neq 0 (
    echo ERROR: Dependencies not installed!
    echo Please run setup.bat first to install dependencies.
    pause
    exit /b 1
)

REM Start the application
echo.
echo Starting REGFACE...
echo.
echo Application will be available at: http://localhost:5000
echo.
echo Admin Login:
echo   URL: http://localhost:5000/admin_login
echo   Email: admin@regface.com
echo   Password: admin123
echo.
echo Press Ctrl+C to stop the server.
echo.
python app.py
