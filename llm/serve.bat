@echo off
rem Lance l'interface web pour tester tes modeles.
rem Usage : llm\serve.bat   puis ouvre http://127.0.0.1:8000
set PYTHONUTF8=1
python llm\serve.py %*
