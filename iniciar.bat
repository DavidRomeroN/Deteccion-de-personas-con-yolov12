@echo off

cd /d "%~dp0"

title Residencia IA

echo.

echo  Preparando entorno...

python setup.py

echo.

echo  Iniciando aplicacion...

echo.

python app.py

pause

