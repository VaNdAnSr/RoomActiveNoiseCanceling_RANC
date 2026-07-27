@echo off
title RANC ? Active Noise Cancellation
cd /d "C:\Users\mathi\Projekte\RANC\anc_projekt"
echo Starte RANC...
C:\Python314\python.exe main.py
if errorlevel 1 (
    echo.
    echo RANC ist mit einem Fehler beendet worden.
    pause
)
