@echo off
rem Fine-tuning instruct (SFT) avec torch.compile (necessite l'environnement MSVC).
rem Usage : llm\sft.bat [options de train_sft.py]
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PYTHONUTF8=1
python llm\train_sft.py --compile %*
