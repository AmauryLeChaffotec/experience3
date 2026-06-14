@echo off
rem Pre-entrainement avec torch.compile (necessite l'environnement MSVC).
rem Usage : llm\pretrain.bat [--resume] [autres options de train.py]
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PYTHONUTF8=1
python llm\train.py --compile %*
