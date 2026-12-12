# LLM Sarcasm Detection by Sarcasm Type (CSE 354 project)

Bo Kim, Nicolo Marmi

We test whether current LLMs (including their reasoning modes) detect sarcasm
on iSarcasmEval (SemEval-2022 Task 6, English), which sarcasm types they miss,
and whether SarcasmBench's (Zhang et al., 2024) findings still hold. We compare
three LLMs with fine-tuned RoBERTa baselines, analyse errors by hand, and test
three hypotheses by modifying the inputs.

A summary of all results is in `results/SUMMARY.md`.

## Sources

- Data: iSarcasmEval, https://github.com/iabufarha/iSarcasmEval (copied unchanged into `data/iSarcasmEval/`).
- Zero-shot / few-shot instruction: SarcasmBench, https://arxiv.org/abs/2408.11319 (Section 3.3).
- Sarcasm definition and type categories used in the error analysis: iSarcasm
  (Oprea & Magdy, 2020), https://aclanthology.org/2020.acl-main.118
- Baseline models: `cardiffnlp/twitter-roberta-base` and `roberta-large` from Hugging Face.
- All code in `src/` was written for this project. Nothing was modified from an existing code base.

## Models

| Model | Access | Standard run | Reasoning runs |
|---|---|---|---|
| Claude Haiku 5.5 (`claude-haiku-5-5`) | Anthropic API | thinking off | adaptive thinking, effort low / high |
| Gemini 3.1 Flash-Lite (`gemini-3.1-flash-lite`) | Google Gemini API | thinking budget 0, temperature 0 | thinking level low / high |
| gpt-oss-120b (`openai/gpt-oss-120b`) | Groq API | **cannot turn reasoning off: Groq default (medium)**, temperature 0 | reasoning effort low / high |
| RoBERTa (`cardiffnlp/twitter-roberta-base`, `roberta-large`) | fine-tuned on Colab (T4) | 3 seeds each | – |

## Setup

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Put API keys in `.env` (it is in `.gitignore`; never commit it):

```
ANTHROPIC_API_KEY=...
GEMINI_API_KEY=...
GROQ_API_KEY=...
```

Check that they work and list the available models (key values are never printed):

```
.venv\Scripts\python src/check_keys.py
```

## Files

| File | What it does |
|---|---|
| `src/data.py` | Loads iSarcasmEval; train/dev split (85/15, stratified, seed 42); joins test labels (task A) with sarcasm types (task B); merges understatement + overstatement; loads the hypothesis splits. |
| `src/prompts.py` | Builds zero-shot (`zs`), few-shot (`fs`) and few-shot chain-of-thought (`cot`) prompts; kNN (TF-IDF) retrieval of the 2 demonstrations; parses the label from the output. |
| `prompts/` | The prompt texts and one filled-in example per setting (see `prompts/README.md`). |
| `src/llm_clients.py` | One `call()` for Anthropic, Gemini and Groq, with retries; standard vs reasoning (`--effort`) mode. |
| `src/run_llm.py` | Runs one model / setting over a split, saves `outputs/<split>/<run>.jsonl`; resumable. |
| `run_model.sh` | Full experiment queue for one model (all settings, train_sarc, contamination). |
| `run_claude.sh` | The same queue, written out for Claude. |
| `src/finetune_baseline.py` | Fine-tunes RoBERTa (GPU / Colab); best epoch and decision threshold chosen on dev; writes predictions in the same format. |
| `notebooks/baseline_colab.ipynb` | Colab notebook that runs the baseline (`src/make_colab_zip.py` packs the files it needs). |
| `src/trivial_baselines.py` | Random and always-sarcastic reference rows. |
| `src/evaluate.py` | Scores all runs: Acc, P, R, F1 (sarcastic class, the official metric), macro F1, and recall per sarcasm type. Writes `results/`. |
| `src/bootstrap.py` | 95% bootstrap confidence intervals for F1, paired differences between settings, and per-type recall. |
| `src/contamination.py` | Tweet-completion test for training-data contamination (exact match, ROUGE-L). |
| `src/error_analysis.py` | Error rates by surface feature for one run. |
| `src/shared_errors.py` | Exports 60 errors shared by the three LLMs for manual tagging (`results/shared_errors.csv`, hand-tagged). |
| `annotation/` | Blind copy of the 60 errors and tagging instructions for the second annotator. |
| `src/agreement.py` | Cohen's kappa between the two annotators. |
| `src/hypotheses.py` | Builds the modified inputs for hypotheses H1–H3 (`data/hypotheses/`). |
| `run_hypotheses.sh` | Runs the hypothesis splits for the three LLMs. |
| `src/analyze_hypotheses.py` | Before/after comparison with McNemar's exact test (`results/hypotheses.csv`). |

## Experiments and commands

All LLM commands below are shown for Claude; replace `--provider/--model` with
`gemini gemini-3.1-flash-lite` or `groq openai/gpt-oss-120b` for the other models
(or run `./run_model.sh <provider> <model>` for everything at once).

```
# 1. prompting comparison on the test set (1,400 tweets)
python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting zs
python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting fs
python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting cot

# 2. reasoning effort (zero-shot prompt), low vs high
python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting zs --effort low
python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting zs --effort high

# 3. per-type analysis on the 867 sarcastic training tweets
python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting zs --split train_sarc

# 4. contamination check
python src/contamination.py --provider anthropic --model claude-haiku-5-5 --n 200

# 5. baselines (Colab GPU): see notebooks/baseline_colab.ipynb
python src/finetune_baseline.py --model cardiffnlp/twitter-roberta-base --seeds 0 1 2
python src/finetune_baseline.py --model roberta-large --seeds 0 1 2 --lr 1e-5 --batch_size 16
python src/trivial_baselines.py

# 6. scores and confidence intervals
python src/evaluate.py
python src/evaluate.py --split train_sarc
python src/bootstrap.py

# 7. error analysis
python src/error_analysis.py anthropic__claude-haiku-5-5__zs__std
python src/shared_errors.py          # will not overwrite the hand-tagged CSV
python src/agreement.py annotation/error_tagging_nicolo.csv

# 8. hypothesis tests
python src/hypotheses.py
./run_hypotheses.sh h1_noemoji h2_rephrase h3_context
python src/analyze_hypotheses.py
```

Add `--limit 50` to any `run_llm.py` command for a cheap pilot run.

## Hypotheses (input modifications)

| | Hypothesis | Input change |
|---|---|---|
| H1 | Models treat emoji as sarcasm markers. | Remove all emoji from the 303 test tweets that have one. |
| H2 | Models detect the form of sarcasm, not just a negative topic. | Classify both sides of the 199 task-C pairs: a sarcastic tweet and its author's non-sarcastic rephrase. |
| H3 | Missed sarcasm is partly missing world knowledge. | Put a factual background note before 33 missed sarcastic tweets and 20 control tweets. |

## Notes on the setup

- Claude Haiku 5.5 does not accept a `temperature` setting, so its outputs are
  not guaranteed to be deterministic. Gemini and Groq runs use temperature 0.
- gpt-oss-120b always reasons; its "standard" runs use Groq's default (medium) effort.
- SarcasmBench does not publish its CoT template; ours is in `prompts/instruction_cot.txt`.
- Unparseable answers count as non-sarcastic. After the prompt fix (see
  `prompts/README.md`) there were 2 in about 25,900 classification calls (one
  gpt-oss answer cut off at the token limit, one empty Gemini answer).
- In the test set, hashtags, @mentions and URLs are almost entirely absent (1 hashtag
  in 1,400 tweets), while emoji are common.
- Only 91 of the 200 task-C pairs overlap with the task-A test tweets, so H2
  compares the two sides of each pair rather than reusing test predictions.

## Requirements

See `requirements.txt` (Python 3.14). The baseline ran on Google Colab with a T4 GPU.
