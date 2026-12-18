@echo off
cd /d %~dp0
set PYTHONPATH=%cd%
python train\train.py --epochs 30 --batch-size 2
pause
