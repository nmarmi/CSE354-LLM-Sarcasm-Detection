#!/usr/bin/env bash
# Hypothesis tests (zero-shot, standard) for the three models. Resumable.
# Usage: ./run_hypotheses.sh h1_noemoji h2_rephrase h3_context
PY=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
for split in "$@"; do
  $PY src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting zs --split $split --workers 8 &
  $PY src/run_llm.py --provider gemini --model gemini-3.1-flash-lite --setting zs --split $split --workers 8 &
  $PY src/run_llm.py --provider groq --model openai/gpt-oss-120b --setting zs --split $split --workers 8 &
  wait
done
echo ALL DONE
