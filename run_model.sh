#!/usr/bin/env bash
# Full experiment queue for one model. Re-running resumes where it stopped.
# Usage: ./run_model.sh <provider> <model> [workers]   e.g. ./run_model.sh groq openai/gpt-oss-120b
# Note: gpt-oss-120b cannot turn reasoning off; its "std" runs use Groq's default (medium).
PY=".venv/Scripts/python.exe"; P="$1"; M="$2"; W="${3:-8}"
export PYTHONIOENCODING=utf-8
for s in zs fs cot; do $PY src/run_llm.py --provider $P --model $M --setting $s --workers $W; done
for e in low high; do $PY src/run_llm.py --provider $P --model $M --setting zs --effort $e --workers $W; done
$PY src/run_llm.py --provider $P --model $M --setting zs --split train_sarc --workers $W
$PY src/contamination.py --provider $P --model $M --n 200 --workers $W
echo ALL DONE
