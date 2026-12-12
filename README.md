# LLM Sarcasm Detection by Sarcasm Type (CSE 354 project)

Bo Kim, Nicolo Marmi

We test whether current LLMs (including their reasoning modes) detect sarcasm
on iSarcasmEval (SemEval-2022 Task 6, English), which sarcasm types they miss,
and whether SarcasmBench's (Zhang et al., 2024) findings still hold. We compare
three LLMs with fine-tuned RoBERTa baselines, analyse errors by hand, and test
three hypotheses by modifying the inputs.

A summary of all results is in `results/SUMMARY.md`.

The sections below follow the six points the README has to cover:

1. [Original source of the code base](#1-original-source-of-the-code-base)
2. [Files and functions we wrote or modified](#2-files-and-functions-we-wrote-or-modified)
3. [Commands to train and test the baseline and our systems](#3-commands-to-train-and-test-the-baseline-and-our-systems)
4. [Trained models and training data](#4-trained-models-and-training-data)
5. [Prompts](#5-prompts)
6. [Software requirements](#6-software-requirements)

## 1. Original source of the code base

**We did not start from an existing code base.** All code in `src/`, the shell
scripts and the notebook were written from scratch for this project. No file
was copied from another repository and then changed.

These are the outside resources we used. We used them as data, models or
published prompt text, not as code:

| What | Source | How we used it |
|---|---|---|
| Dataset: iSarcasmEval (SemEval-2022 Task 6) | https://github.com/iabufarha/iSarcasmEval | Copied unchanged into `data/iSarcasmEval/` |
| Zero-shot / few-shot instruction | SarcasmBench (Zhang et al., 2024), https://arxiv.org/abs/2408.11319, Section 3.3 | Instruction text copied into `prompts/instruction.txt` |
| Sarcasm definition and type categories | iSarcasm (Oprea & Magdy, 2020), https://aclanthology.org/2020.acl-main.118 | Used for the error analysis categories |
| Baseline model `cardiffnlp/twitter-roberta-base` | https://huggingface.co/cardiffnlp/twitter-roberta-base | Pretrained checkpoint that we fine-tuned |
| Baseline model `roberta-large` | https://huggingface.co/FacebookAI/roberta-large | Pretrained checkpoint that we fine-tuned |

## 2. Files and functions we wrote or modified

Since there was no original code base, every file below is new, and every
function in it was written by us. The table lists each file's functions.

| File | Functions / contents | What it does |
|---|---|---|
| `src/data.py` | `_add_groups`, `_official_train`, `load_test`, `load_train_dev`, `load_official_train`, `load_split` | Loads iSarcasmEval. Makes the train/dev split (85/15, stratified, seed 42). Joins the test labels (task A) with the sarcasm types (task B). Merges understatement and overstatement. Loads the hypothesis splits. |
| `src/prompts.py` | `_instruction`, `Retriever` (`__init__`, `demos`), `build_prompt`, `parse_label` | Builds the zero-shot (`zs`), few-shot (`fs`) and few-shot chain-of-thought (`cot`) prompts. Retrieves the 2 demonstrations by kNN (TF-IDF). Parses the label from the model's output. |
| `src/llm_clients.py` | `_once`, `_anthropic`, `_gemini`, `_groq`, `_call_anthropic`, `_call_gemini`, `_call_groq`, `_retryable`, `call` | One `call()` for Anthropic, Gemini and Groq, with retries. Switches between the standard mode and the reasoning mode (`--effort`). |
| `src/run_llm.py` | `run_name`, `main` | Runs one model and setting over a split and saves `outputs/<split>/<run>.jsonl`. Can resume a stopped run. |
| `src/check_keys.py` | `check` | Checks the API keys and lists the available models. Never prints the keys. |
| `src/finetune_baseline.py` | `batches`, `predict_proba`, `best_threshold`, `run_seed`, `main` | Fine-tunes RoBERTa on a GPU (Colab). Picks the best epoch and the decision threshold on dev. Writes predictions in the same format as the LLM runs. |
| `src/make_colab_zip.py` | script, no functions | Packs `src/`, `prompts/` and `data/` into `project_colab.zip` for Colab. |
| `notebooks/baseline_colab.ipynb` | notebook cells | Runs the baseline on Colab. |
| `src/trivial_baselines.py` | script, no functions | Writes the random and always-sarcastic reference rows. |
| `src/evaluate.py` | `load_runs`, `score`, `by_type`, `main` | Scores all runs: Acc, P, R, F1 for the sarcastic class (the official metric), macro F1, and recall per sarcasm type. Writes the tables in `results/`. |
| `src/bootstrap.py` | `load`, `f1_matrix`, `ci`, `main` | Gives 95% bootstrap confidence intervals for F1, paired differences between settings, and per-type recall. |
| `src/contamination.py` | `norm`, `rouge_l`, `main` | Tweet-completion test for training-data contamination (exact match, ROUGE-L). |
| `src/error_analysis.py` | `features`, `main` | Error rates by surface feature for one run. |
| `src/shared_errors.py` | `load`, `main` | Exports 60 errors that all three LLMs make for manual tagging (`results/shared_errors.csv`, tagged by hand). |
| `src/agreement.py` | script, no functions | Computes Cohen's kappa between the two annotators. |
| `src/hypotheses.py` | `strip_emoji`, `h1`, `h2`, `h3`, `main` | Builds the modified inputs for hypotheses H1–H3 (`data/hypotheses/`). |
| `src/analyze_hypotheses.py` | `preds`, `mcnemar`, `row`, `main` | Compares results before and after each change with McNemar's exact test (`results/hypotheses.csv`). |
| `run_model.sh` | shell script | Runs the full experiment queue for one model: all settings, train_sarc and contamination. |
| `run_claude.sh` | shell script | The same queue, written out for Claude. |
| `run_hypotheses.sh` | shell script | Runs the hypothesis splits for the three LLMs. |

Other folders:

- `prompts/`: the prompt texts (see [section 5](#5-prompts)).
- `outputs/`: every model's raw output, one JSON line per tweet. `outputs_archive/v1/` holds the first run, made before we fixed the prompt.
- `results/`: score tables, confidence intervals, hand-tagged errors and the training logs of the baselines.
- `data/hypotheses/`: the modified inputs for H1–H3.
## 3. Commands to train and test the baseline and our systems

### Setup

Windows (how we ran it):

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux:

```
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The `run_*.sh` scripts call `.venv/Scripts/python.exe`, which is the Windows
path. On macOS/Linux, change `PY=` at the top of each script to `.venv/bin/python`.

Put the API keys in `.env`. The file is in `.gitignore`, so never commit it:

```
ANTHROPIC_API_KEY=...
GEMINI_API_KEY=...
GROQ_API_KEY=...
```

Check that the keys work and list the available models. The key values are never printed:

```
python src/check_keys.py
```

### Systems

| Model | Access | Standard run | Reasoning runs |
|---|---|---|---|
| Claude Haiku 5.5 (`claude-haiku-5-5`) | Anthropic API | thinking off | adaptive thinking, effort low / high |
| Gemini 3.1 Flash-Lite (`gemini-3.1-flash-lite`) | Google Gemini API | thinking budget 0, temperature 0 | thinking level low / high |
| gpt-oss-120b (`openai/gpt-oss-120b`) | Groq API | **reasoning cannot be turned off, so this uses Groq's default (medium)**, temperature 0 | reasoning effort low / high |
| RoBERTa (`cardiffnlp/twitter-roberta-base`, `roberta-large`) | fine-tuned on Colab (T4) | 3 seeds each | – |

### Baselines (training and testing)

The fine-tuned baselines need a GPU. We ran them on Google Colab:

```
python src/make_colab_zip.py          # on your PC: makes project_colab.zip
# then open notebooks/baseline_colab.ipynb in Colab (T4 GPU), upload the zip, and run all cells.
# The notebook runs:
python src/finetune_baseline.py --model cardiffnlp/twitter-roberta-base --seeds 0 1 2
python src/finetune_baseline.py --model roberta-large --seeds 0 1 2 --lr 1e-5 --batch_size 16
# Download baseline_outputs.zip and unzip it into the project folder.

python src/trivial_baselines.py       # random and always-sarcastic rows
```

`finetune_baseline.py` trains on the training split, picks the best epoch and the
threshold on the dev split, and then predicts the test set in the same run.
Its defaults are 5 epochs, learning rate 2e-5, batch size 32 and maximum length 128.

### LLM systems (testing; nothing is trained)

The commands below use Claude. For the other models, replace `--provider/--model`
with `gemini gemini-3.1-flash-lite` or `groq openai/gpt-oss-120b`. You can also run
`./run_model.sh <provider> <model>` to do everything at once.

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
```

Add `--limit 50` to any `run_llm.py` command for a cheap pilot run.

### Scoring and analysis

```
# scores and confidence intervals (baselines and LLMs together)
python src/evaluate.py
python src/evaluate.py --split train_sarc
python src/bootstrap.py

# error analysis
python src/error_analysis.py anthropic__claude-haiku-5-5__zs__std
python src/shared_errors.py          # will not overwrite the hand-tagged CSV

# hypothesis tests
python src/hypotheses.py
./run_hypotheses.sh h1_noemoji h2_rephrase h3_context
python src/analyze_hypotheses.py
```

### Hypotheses (input changes)

| | Hypothesis | Input change |
|---|---|---|
| H1 | Models treat emoji as sarcasm markers. | Remove all emoji from the 303 test tweets that have one. |
| H2 | Models detect the form of sarcasm, not just a negative topic. | Classify both sides of the 199 task-C pairs: a sarcastic tweet and its author's non-sarcastic rephrase. |
| H3 | Missed sarcasm is partly missing world knowledge. | Put a factual background note before 33 missed sarcastic tweets and 20 control tweets. |

## 4. Trained models and training data

The only models we trained are the RoBERTa baselines: 2 models × 3 seeds.
The LLMs were only prompted, not trained.

`src/finetune_baseline.py` trains each seed on Colab and predicts the test set
in the same run. The repository includes:

- each seed's test predictions: `outputs/test/baseline__<model>__seed<k>.jsonl`, plus `-tuned` files that use the threshold tuned on dev;
- each model's training log, with the hyperparameters, best epoch, dev F1 and threshold per seed: `results/baseline_cardiffnlp-twitter-roberta-base_log.json` and `results/baseline_roberta-large_log.json`.

To train the models, run the commands in [section 3](#baselines-training-and-testing).
The seeds and the train/dev split are fixed.

Training data:

- iSarcasmEval English training set: https://github.com/iabufarha/iSarcasmEval/blob/main/train/train.En.csv (copy in `data/iSarcasmEval/train/train.En.csv`). We split it 85/15 into train and dev (stratified, seed 42; see `load_train_dev` in `src/data.py`).
- Test set: https://github.com/iabufarha/iSarcasmEval/tree/main/test (`task_A_En_test.csv` for the labels and `task_B_En_test.csv` for the sarcasm types).
- Pretrained starting points: https://huggingface.co/cardiffnlp/twitter-roberta-base and https://huggingface.co/FacebookAI/roberta-large.

## 5. Prompts

All prompts are text files in `prompts/`:

| File | Used for |
|---|---|
| `prompts/instruction.txt` | Task instruction for zero-shot and few-shot prompts (copied from SarcasmBench) |
| `prompts/instruction_cot.txt` | Our chain-of-thought instruction (SarcasmBench does not publish theirs) |
| `prompts/contamination.txt` | Tweet-continuation prompt for the contamination check |
| `prompts/examples/zs.txt` | One complete zero-shot prompt, exactly as sent to the models |
| `prompts/examples/fs.txt` | One complete few-shot prompt |
| `prompts/examples/cot.txt` | One complete few-shot chain-of-thought prompt |
| `prompts/examples/h3_context.txt` | One complete H3 prompt (with a background note) |
| `data/hypotheses/h3_contexts.csv` | The H3 background notes |

`prompts/README.md` explains how `src/prompts.py` puts the parts together, and
describes the prompt fix between the first run (`outputs_archive/v1/`) and the final runs.

## 6. Software requirements

| Software | Version | Needed for |
|---|---|---|
| Python | 3.14 | everything |
| pandas | 3.1.2 | data loading, scoring |
| numpy | 2.5.5 | scoring, bootstrap |
| scikit-learn | 1.10.0 | train/dev split, TF-IDF retrieval, metrics, Cohen's kappa |
| scipy | 1.18.1 | McNemar's exact test |
| python-dotenv | 1.2.4 | reading API keys from `.env` |
| tqdm | 4.70.1 | progress bars |
| anthropic (SDK) | 2.20.0 | Claude Haiku 5.5 |
| google-genai (SDK) | 3.9.0 | Gemini 3.1 Flash-Lite |
| groq (SDK) | 1.7.0 | gpt-oss-120b |
| PyTorch | 2.15.0 (Colab's preinstalled build) | RoBERTa fine-tuning |
| transformers (Hugging Face) | 5.27.0 | RoBERTa fine-tuning |
| GPU | NVIDIA T4 on Google Colab, with Colab's default CUDA | RoBERTa fine-tuning only |

All Python packages are pinned in `requirements.txt`. The LLM experiments and
the analysis run on a CPU, and they need API keys for Anthropic, Google Gemini and Groq.

## Notes on the setup

- Claude Haiku 5.5 does not accept a `temperature` setting, so its outputs are
  not guaranteed to be the same on every run. The Gemini and Groq runs use temperature 0.
- gpt-oss-120b always reasons. Its "standard" runs use Groq's default effort (medium).
- SarcasmBench does not publish its CoT template. Ours is in `prompts/instruction_cot.txt`.
- Unparseable answers count as non-sarcastic. After the prompt fix (see
  `prompts/README.md`), there were 2 in about 25,900 classification calls: one
  gpt-oss answer cut off at the token limit, and one empty Gemini answer.
- In the test set, hashtags, @mentions and URLs are almost entirely absent (1 hashtag
  in 1,400 tweets), but emoji are common.
- Only 91 of the 200 task-C pairs overlap with the task-A test tweets, so H2
  compares the two sides of each pair rather than reusing the test predictions.
