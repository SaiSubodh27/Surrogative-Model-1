@echo off
setlocal enabledelayedexpansion
title IonCast Ionic Conductivity Predictor

echo ===============================================================================
echo                IONCAST: IONIC CONDUCTIVITY SURROGATE PREDICTOR
echo                     (OBLiEx Physics-Informed ML Architecture)
echo ===============================================================================
echo.

:: 1. Dynamic Root Directory Auto-Discovery
set "PROJECT_ROOT="

if exist "%~dp0Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%~dp0"
    goto FOUND_ROOT
)
if exist "%~dp0predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%~dp0..\"
    goto FOUND_ROOT
)
if exist "%~dp0Surrogate_models\Surrogate_models\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%~dp0Surrogate_models\Surrogate_models\"
    goto FOUND_ROOT
)
if exist "%~dp0Surrogate_models\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%~dp0Surrogate_models\"
    goto FOUND_ROOT
)
if exist "%~dp0Surrogate_models_Colab_Package\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%~dp0Surrogate_models_Colab_Package\"
    goto FOUND_ROOT
)
if exist "%~dp0Ionic_Conductivity_Predictor\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%~dp0Ionic_Conductivity_Predictor\"
    goto FOUND_ROOT
)
if exist "%USERPROFILE%\Downloads\Surrogate_models\Surrogate_models\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%USERPROFILE%\Downloads\Surrogate_models\Surrogate_models\"
    goto FOUND_ROOT
)
if exist "%USERPROFILE%\Downloads\Surrogate_models\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%USERPROFILE%\Downloads\Surrogate_models\"
    goto FOUND_ROOT
)
if exist "%USERPROFILE%\OneDrive\Desktop\Surroggative modesl\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=%USERPROFILE%\OneDrive\Desktop\Surroggative modesl\"
    goto FOUND_ROOT
)
if exist "C:\Users\saisu\OneDrive\Desktop\Surroggative modesl\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
    set "PROJECT_ROOT=C:\Users\saisu\OneDrive\Desktop\Surroggative modesl\"
    goto FOUND_ROOT
)

:: Deep search fallback via powershell if moved or renamed
for /f "delims=" %%I in ('powershell -Command "(Get-ChildItem -Path '%~dp0', '%USERPROFILE%\Downloads', '%USERPROFILE%\OneDrive\Desktop' -Filter 'predict_ionic_conductivity.py' -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1).Directory.Parent.FullName"') do (
    if exist "%%I\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" (
        set "PROJECT_ROOT=%%I\"
        goto FOUND_ROOT
    )
)

echo [ERROR] Could not find 'predict_ionic_conductivity.py' in any known project location.
echo Current directory: %~dp0
echo.
echo Please extract the full 'Surrogate_models_Colab_Package' and run 'run_predictor.bat' inside it.
echo.
pause
exit /b 1

:FOUND_ROOT
echo [Project Root] %PROJECT_ROOT%

:: 2. Detect Python Environment
set "PYTHON_EXE="
if exist "%PROJECT_ROOT%.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%.venv\Scripts\python.exe"
) else if exist "%USERPROFILE%\OneDrive\Desktop\Surroggative modesl\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\OneDrive\Desktop\Surroggative modesl\.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo [Environment ] Using Python: %PYTHON_EXE%
echo.

:: 3. Check / Verify Python Packages
"%PYTHON_EXE%" -c "import pymatgen, matminer, lightgbm, joblib" 2>nul
if %errorlevel% neq 0 (
    echo [Notice] Installing/verifying required packages (pymatgen, matminer, lightgbm, etc.)...
    "%PYTHON_EXE%" -m pip install pymatgen matminer lightgbm xgboost catboost joblib scikit-learn pandas numpy matplotlib -q
    echo [Notice] Dependencies verified.
    echo.
)

:MENU
echo -------------------------------------------------------------------------------
echo Please select an option:
echo   [1] Run Demo CIFs (LLZO, LGPS, Li3PO4, Na3PS4)
echo   [2] Run Top 10 High-Conductivity OBLiEx Candidates
echo   [3] Predict a Single CIF (Type or Drag-and-Drop file)
echo   [4] Predict All CIFs in a Folder
echo   [5] Run Full OBLiEx Experimental Dataset Benchmark (321 materials)
echo   [6] Exit
echo -------------------------------------------------------------------------------
set /p "CHOICE=Enter choice (1-6): "

if "%CHOICE%"=="1" goto RUN_DEMO
if "%CHOICE%"=="2" goto RUN_TOP10
if "%CHOICE%"=="3" goto RUN_SINGLE
if "%CHOICE%"=="4" goto RUN_FOLDER
if "%CHOICE%"=="5" goto RUN_OBLIEX_ALL
if "%CHOICE%"=="6" goto EXIT_PROMPT

echo.
echo [!] Invalid option selected. Please choose between 1 and 6.
echo.
goto MENU

:RUN_DEMO
echo.
echo Running predictions on demo CIFs...
set "DEMO_DIR=%PROJECT_ROOT%Ionic_Conductivity_Predictor\demo_datasets\batch_cifs"
if not exist "%DEMO_DIR%" set "DEMO_DIR=%PROJECT_ROOT%demo_datasets\batch_cifs"
if not exist "%DEMO_DIR%" set "DEMO_DIR=%USERPROFILE%\OneDrive\Desktop\Surroggative modesl\Ionic_Conductivity_Predictor\demo_datasets\batch_cifs"

"%PYTHON_EXE%" "%PROJECT_ROOT%Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" --cif-dir "%DEMO_DIR%" --corrector --out "%PROJECT_ROOT%demo_results.csv"
echo.
echo [DONE] Results exported to: %PROJECT_ROOT%demo_results.csv
goto FINISH

:RUN_TOP10
echo.
echo Running predictions on Top 10 High-Conductivity OBLiEx Candidates...
set "TOP10_DIR=%PROJECT_ROOT%Ionic_Conductivity_Predictor\demo_datasets\top_obliex_cifs"
if not exist "%TOP10_DIR%" set "TOP10_DIR=%PROJECT_ROOT%demo_datasets\top_obliex_cifs"
if not exist "%TOP10_DIR%" set "TOP10_DIR=%USERPROFILE%\OneDrive\Desktop\Surroggative modesl\Surrogate_models_Colab_Package\Ionic_Conductivity_Predictor\demo_datasets\top_obliex_cifs"

"%PYTHON_EXE%" "%PROJECT_ROOT%Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" --cif-dir "%TOP10_DIR%" --corrector --out "%PROJECT_ROOT%top10_obliex_results.csv"
echo.
echo [DONE] Results exported to: %PROJECT_ROOT%top10_obliex_results.csv
goto FINISH

:RUN_SINGLE
echo.
echo Please drag-and-drop a .cif file here (or type full path) and press Enter:
set /p "USER_CIF="
set "USER_CIF=%USER_CIF:"=%"

if not exist "%USER_CIF%" (
    echo [ERROR] File does not exist: %USER_CIF%
    goto MENU
)

echo.
echo Predicting ionic conductivity for: %USER_CIF%
"%PYTHON_EXE%" "%PROJECT_ROOT%Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" --cif "%USER_CIF%" --corrector --out "%PROJECT_ROOT%single_prediction_results.csv"
echo.
echo [DONE] Results exported to: %PROJECT_ROOT%single_prediction_results.csv
goto FINISH

:RUN_FOLDER
echo.
echo Please drag-and-drop a folder containing .cif files here and press Enter:
set /p "USER_FOLDER="
set "USER_FOLDER=%USER_FOLDER:"=%"

if not exist "%USER_FOLDER%" (
    echo [ERROR] Folder does not exist: %USER_FOLDER%
    goto MENU
)

echo.
echo Predicting ionic conductivity for all CIFs in: %USER_FOLDER%
"%PYTHON_EXE%" "%PROJECT_ROOT%Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" --cif-dir "%USER_FOLDER%" --corrector --out "%PROJECT_ROOT%folder_prediction_results.csv"
echo.
echo [DONE] Results exported to: %PROJECT_ROOT%folder_prediction_results.csv
goto FINISH

:RUN_OBLIEX_ALL
echo.
echo Running predictions across full 321 OBLiEx dataset CIFs...
set "FULL_CIF_DIR=%PROJECT_ROOT%Ionic_Conductivity_Pipeline\data\cifs"
if not exist "%FULL_CIF_DIR%" set "FULL_CIF_DIR=%USERPROFILE%\OneDrive\Desktop\Surroggative modesl\Ionic_Conductivity_Pipeline\data\cifs"

if not exist "%FULL_CIF_DIR%" (
    echo [ERROR] Full 321 CIF dataset directory not found at: %FULL_CIF_DIR%
    goto MENU
)

"%PYTHON_EXE%" "%PROJECT_ROOT%Ionic_Conductivity_Predictor\predict_ionic_conductivity.py" --cif-dir "%FULL_CIF_DIR%" --corrector --out "%PROJECT_ROOT%obliex_full_321_predictions.csv"
echo.
echo [DONE] Full benchmark exported to: %PROJECT_ROOT%obliex_full_321_predictions.csv
goto FINISH

:FINISH
echo.
echo ===============================================================================
echo Prediction finished! You can view the summary CSV file in Excel or Notepad.
echo ===============================================================================
echo.
pause
goto MENU

:EXIT_PROMPT
echo.
echo Exiting IonCast Predictor.
exit /b 0
