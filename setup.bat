@echo off
REM ========================================
REM  REGFACE - Automated Setup Script
REM ========================================
REM  This script will:
REM  1. Check Python installation
REM  2. Create virtual environment
REM  3. Install dependencies
REM  4. Initialize database
REM  5. Launch the application
REM ========================================

echo.
echo ========================================
echo    REGFACE - Setup and Installation
echo ========================================
echo.

REM Check if Python is installed
echo [1/5] Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH!
    echo Please install Python 3.7 or higher from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)
echo Python is installed.
python --version
echo.

REM Check if virtual environment exists
if exist "venv" (
    echo [2/5] Virtual environment already exists. Skipping creation...
) else (
    echo [2/5] Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo ERROR: Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo Virtual environment created successfully.
)
echo.

REM Activate virtual environment
echo [3/5] Activating virtual environment...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo ERROR: Failed to activate virtual environment!
    pause
    exit /b 1
)
echo Virtual environment activated.
echo.

REM Upgrade pip
echo [4/5] Upgrading pip...
python -m pip install --upgrade pip
echo.

REM Install dependencies
echo [5/5] Installing dependencies from requirements.txt...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies!
    echo Please check your internet connection and try again.
    pause
    exit /b 1
)
echo Dependencies installed successfully.
echo.

REM Check if database exists
if exist "database.db" (
    echo Database already exists. Skipping initialization...
) else (
    echo Initializing database...
    echo The database will be created when you first run the application.
)
echo.

echo ========================================
echo    Setup Complete!
echo ========================================
echo.
echo To run the application, use one of these methods:
echo   1. Run: start.bat
echo   2. Manually activate venv and run: python app.py
echo.
echo Admin Credentials:
echo   Email: admin@regface.com
echo   Password: admin123
echo.
echo Press any key to launch the application now...
pause >nul

REM Launch the application
echo.
echo Starting REGFACE application...
echo The application will be available at: http://localhost:5000
echo Press Ctrl+C to stop the server.
echo.
python app.py
