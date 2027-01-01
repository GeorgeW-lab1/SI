@echo off
cd /d "%~dp0"
python synthreason.py neural-type --dataset demo_inputs.jsonl
pause
