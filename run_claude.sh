#!/usr/bin/env bash
# Full Claude Haiku 5.5 experiment queue. Re-running resumes where it stopped.
PY=".venv/Scripts/python.exe"; M="claude-haiku-5-5"; P="anthropic"
export PYTHONIOENCODING=utf-8
for s in zs fs cot; do $PY src/run_llm.py --provider $P --model $M --setting $s --workers 8; done
for e in low high; do $PY src/run_llm.py --provider $P --model $M --setting zs --effort $e --workers 8; done
$PY src/run_llm.py --provider $P --model $M --setting zs --split train_sarc --workers 8
$PY src/contamination.py --provider $P --model $M --n 200 --workers 8
echo ALL DONE
