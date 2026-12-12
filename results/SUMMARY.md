# Results summary

All numbers are on the iSarcasmEval English test set (1,400 tweets, 200 sarcastic)
unless noted. F1 = F1 of the sarcastic class (the official metric). Brackets are
95% bootstrap confidence intervals (`src/bootstrap.py`, 2,000 resamples).
Source files: `test_main.csv`, `test_ci.csv`, `test_diffs.csv`, `type_ci.csv`,
`hypotheses.csv`, `shared_errors.csv`.

## 1. Main results (F1, sarcastic class)

| Setting | Claude Haiku 5.5 | Gemini 3.1 Flash-Lite | gpt-oss-120b* |
|---|---|---|---|
| zero-shot | .466 [.422, .506] | .590 [.545, .634] | .518 [.472, .563] |
| few-shot (k=2, kNN) | .474 [.431, .515] | .594 [.550, .639] | .520 [.474, .565] |
| few-shot CoT | **.587** [.539, .634] | .582 [.534, .626] | .471 [.427, .513] |
| zero-shot, effort low | .461 [.420, .501] | .594 [.548, .638] | .509 [.463, .551] |
| zero-shot, effort high | .510 [.467, .552] | **.637** [.592, .683] | **.568** [.521, .613] |

\* gpt-oss cannot turn reasoning off; its zs/fs/CoT rows use the default (medium) effort.

| Baseline | F1 |
|---|---|
| Random | .257 [.220, .296] |
| Always sarcastic | .250 |
| twitter-roberta-base, fine-tuned (3 seeds, mean ± sd) | .372 ± .012 |
| twitter-roberta-base, dev-tuned threshold | .311 ± .012 |
| roberta-large, fine-tuned (3 seeds) | .401 ± .041 |
| roberta-large, dev-tuned threshold | .385 ± .014 |

SarcasmBench (2024) on iSarcasmEval, for reference: GPT-4 Turbo zs 39.8 / fs 52.3 /
CoT 39.3; Claude-3-haiku zs 26.5 / fs 28.0 / CoT 26.0; fine-tuned RoBERTa 63.5;
random 23.5.

Precision / recall (zero-shot, standard): Claude .314 / .900, Gemini .433 / .925,
gpt-oss .366 / .890. All LLMs over-predict sarcasm (high recall, low precision).

## 2. Paired differences (same tweets resampled)

| Comparison | Claude | Gemini | gpt-oss |
|---|---|---|---|
| few-shot − zero-shot | +.008 [−.014, .030] | +.004 [−.019, .027] | +.002 [−.019, .022] |
| CoT − zero-shot | **+.122** [.091, .153] | −.008 [−.040, .023] | **−.047** [−.075, −.020] |
| effort high − low | **+.049** [.030, .070] | **+.044** [.018, .068] | **+.059** [.035, .085] |
| zero-shot − RoBERTa-large (3-seed mean) | **+.064** [.031, .099] | **+.189** [.149, .229] | **+.117** [.083, .152] |

Bold = the interval excludes 0.

## 3. Recall by sarcasm type

Test set (zero-shot, standard). Type counts are small: sarcasm 180, irony 20,
satire 49, over/understatement 11, rhetorical question 11.

| Type | Claude | Gemini | gpt-oss |
|---|---|---|---|
| sarcasm | .894 | .928 | .889 |
| irony | .950 | .900 | .900 |
| satire | .755 | .878 | .837 |
| over/understatement | .818 | .818 | .636 |
| rhetorical question | 1.000 | 1.000 | 1.000 |

Supplementary: the 867 sarcastic training tweets (`train_sarc`, zero-shot, standard).

| Type (n) | Claude | Gemini | gpt-oss |
|---|---|---|---|
| sarcasm (713) | .777 [.748, .808] | .721 [.689, .753] | .728 [.694, .762] |
| irony (155) | .748 [.677, .813] | .703 [.626, .768] | .723 [.652, .787] |
| satire (25) | .800 [.640, .960] | .760 [.560, .920] | .720 [.520, .880] |
| **over/understatement (50)** | **.580** [.460, .720] | **.440** [.300, .580] | **.600** [.460, .740] |
| rhetorical question (101) | .713 [.624, .802] | .614 [.515, .713] | .713 [.624, .802] |
| gap: over/under − rest | −.203 [−.344, −.069] | −.294 [−.442, −.152] | −.134 [−.276, .003] |

## 4. Contamination check

Each model got the first half of 200 test tweets (sarcastic first, at least 10
words) and was asked to continue them.

| Model | Exact matches | Mean ROUGE-L | ROUGE-L ≥ 0.8 |
|---|---|---|---|
| Claude | 0 / 200 | .093 | 0 |
| Gemini | 0 / 200 | .116 | 0 |
| gpt-oss | 0 / 200 | .082 | 0 |

No sign that the models memorised the test tweets.

## 5. Error analysis (60 errors shared by the three LLMs, zero-shot)

Selection: all 18 sarcastic tweets missed by at least 2 of the 3 models, plus 42
random non-sarcastic tweets that all 3 models called sarcastic (out of 154).
Across the test set, the models rarely miss sarcasm (6 tweets missed by all 3)
but often over-call it (154 non-sarcastic tweets flagged by all 3).

Coding rule ("reads as sarcastic"): the literal and intended meaning diverge
(Oprea & Magdy, 2020). Codes were drafted, then reviewed by a human annotator
(13 of 60 changed). A second, independent annotation is pending (`annotation/`).

| Cause | Missed sarcasm (18) | Over-called (42) |
|---|---|---|
| literal: divergence visible, taken literally | 9 | – |
| context: needs outside knowledge | 7 | – |
| ambiguous | 2 | 19: reads as sarcastic, author said no |
| tone: sincere complaint/joke/compliment taken as sarcasm | – | 18 |
| cue: emoji or punctuation | – | 5 |

Surface features (non-sarcastic tweets, share called sarcastic): with "?":
Claude .387, Gemini .274, gpt-oss .415; with emoji: .393, .221, .282.

## 6. Hypothesis tests (zero-shot, standard; McNemar's exact test)

**H1: emoji removed** (303 tweets with emoji; 285 non-sarcastic, 18 sarcastic)

| Model | Non-sarcastic called sarcastic: before → after | p |
|---|---|---|
| Claude | .393 → .270 | < .001 |
| Gemini | .218 → .193 | .35 |
| gpt-oss | .281 → .221 | .02 |

Recall on the 18 sarcastic tweets barely changed (Claude .94 → .89, Gemini
1.00 → .94, gpt-oss 1.00 → .89; all p ≥ .5).

**H2: author's non-sarcastic rephrase** (199 pairs)

| Model | Sarcastic original called sarcastic | Rephrase called sarcastic | p |
|---|---|---|---|
| Claude | .935 | .281 | < .001 |
| Gemini | .905 | .095 | < .001 |
| gpt-oss | .899 | .141 | < .001 |

**H3: background note** (share called sarcastic, before → after)

| Model | Missed sarcasm + facts (18) | Missed sarcasm + date only (15) | Control non-sarcastic (20) |
|---|---|---|---|
| Claude | .389 → .889 (p = .004) | .400 → .533 (p = .63) | 0 → .15 |
| Gemini | .722 → .944 (p = .13) | .333 → .333 | 0 → .10 |
| gpt-oss | .444 → .722 (p = .06) | .200 → .333 (p = .50) | 0 → .10 |

Most control flips were tweets that also received a factual note (sports
tweets), so part of the H3 gain may be the note pushing models towards
"sarcastic" rather than better understanding.

## 7. Cost

About $3.6 in total: Claude ≈ $0.9 (both runs), Gemini ≈ $1.7, gpt-oss on Groq ≈ $1.2–1.7
(estimates from token counts; check the provider dashboards for exact amounts).
RoBERTa ran free on Colab.
