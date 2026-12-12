# Prompts

- `instruction.txt`: task instruction for zero-shot and few-shot IO prompting.
  Copied from SarcasmBench (Zhang et al., 2024, Section 3.3).
- `instruction_cot.txt`: our chain-of-thought instruction. SarcasmBench does not
  publish its CoT template, so we wrote this one; it keeps the same task wording
  and labels.
- `contamination.txt`: the tweet-continuation prompt of the contamination check.
- `examples/`: one complete, filled-in prompt per setting, exactly as sent to the models.

How a prompt is put together (see `src/prompts.py`):

- **zs** (zero-shot IO): `instruction` + `Input text: <tweet>` + `Label:`
- **fs** (few-shot IO): `instruction` + 2 demonstrations + "Now classify this input text." + `Input text: <tweet>` + `Label:`.
  As in SarcasmBench, k = 2 (one sarcastic, one non-sarcastic), retrieved
  from the iSarcasmEval training set by nearest-neighbour search (TF-IDF
  cosine similarity here). Each demonstration is `Text: ...` / `Label: ...`.
- **cot** (few-shot CoT): `instruction_cot` + the same 2 demonstrations +
  "Now classify this input text." + `Input text: <tweet>`.
- **Hypothesis tests** use the zs prompt on modified inputs (`src/hypotheses.py`):
  H1 removes the emoji from the tweet, H2 uses the author's non-sarcastic
  rephrase, and H3 adds one line `Background: <facts>` before `Input text:`.
  The H3 background notes are in `data/hypotheses/h3_contexts.csv`; each starts
  with "The tweet was posted on Twitter in December 2021." and states facts
  only (no opinions, no reactions, no mention of sarcasm).

Reasoning runs (`--effort low/high`) use the zs prompt unchanged; only the
API's reasoning setting differs.

Version note: the first run put the query as a bare `Text: <tweet>` line right
after the demonstrations. In the CoT setting Claude often read it as an
unfinished example and asked for the input (141/1,400 unparseable answers).
We added "Now classify this input text." and the `Input text:` prefix and
re-ran every setting with the fixed format. The first-run outputs are kept in
`outputs_archive/v1/`.
