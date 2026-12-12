"""Build the modified inputs for the three hypothesis tests (report section 6).

  python src/hypotheses.py

Each test is a new split that run_llm.py can run (--split h1_noemoji, etc.).
All use the zero-shot standard prompt, so they compare directly with the
original zero-shot results on the same tweets.

H1 (h1_noemoji): models treat emoji as sarcasm markers.
    Input change: every test tweet that contains an emoji, with all emoji removed.
    Prediction: fewer non-sarcastic tweets are called sarcastic.
H2 (h2_rephrase): models react to the surface form of sarcasm, not the topic.
    Input change: the 200 pairs of iSarcasmEval task C (a sarcastic tweet and
    its author's own non-sarcastic rephrase: same message, no sarcasm). Both
    sides are classified.
    Prediction: the sarcastic side is called sarcastic and the rephrase is
    not. If models also call many rephrases sarcastic, they are reacting to
    the topic or negativity rather than to sarcasm.
H3 (h3_context): missed sarcasm is partly a lack of world knowledge.
    Input change: a short factual background note is put before the tweet
    (data/hypotheses/h3_contexts.csv). Tweets: all sarcastic tweets missed by
    at least one model, plus 20 random non-sarcastic tweets all models got
    right, as a control. Tweets without a specific fact get only a date note,
    so the effect of the note itself can be separated from the facts.
    Prediction: missed tweets with real background facts are caught more
    often; control tweets do not flip to sarcastic.
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import DATA, ROOT, TYPE_GROUPS, load_test  # noqa: E402

OUT = ROOT / "data" / "hypotheses"
EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿⌀-⏿⬀-⯿"
    "️‍\U0001F3FB-\U0001F3FF\U000E0000-\U000E007F]"
)
DATE_NOTE = "The tweet was posted on Twitter in December 2021."


def strip_emoji(text):
    return re.sub(r"\s+", " ", EMOJI.sub(" ", text)).strip()


def h1(test):
    df = test[test.text.str.contains(EMOJI)].copy()
    df["original"] = df.text
    df["text"] = df.text.map(strip_emoji)
    return df[df.text.str.len() > 0]


def h2(test):
    # Task C: 200 pairs of (sarcastic tweet, author's non-sarcastic rephrase).
    # Only 91 of the sarcastic tweets are also in the task A test set, so both
    # sides of every pair are run, and the comparison is within each pair.
    c = pd.read_csv(DATA / "test" / "task_C_En_test.csv").drop_duplicates()
    rows = []
    for i, r in enumerate(c.itertuples()):
        sarc, reph = (r.text_0, r.text_1) if r.sarcastic_id == 0 else (r.text_1, r.text_0)
        rows.append({"id": f"pair{i}_sarc", "pair": i, "text": sarc, "sarcastic": 1})
        rows.append({"id": f"pair{i}_reph", "pair": i, "text": reph, "sarcastic": 0})
    df = pd.DataFrame(rows)
    dup = df[df.sarcastic == 1].duplicated("text")  # one pair appears twice in task C
    df = df[~df.pair.isin(df[df.sarcastic == 1][dup].pair)].reset_index(drop=True)
    for g in TYPE_GROUPS:  # types are only known for the pairs that are in task A
        df[g] = 0
    types = test.set_index("text")[list(TYPE_GROUPS)]
    hit = df.sarcastic.eq(1) & df.text.isin(types.index)
    df.loc[hit, list(TYPE_GROUPS)] = types.loc[df.loc[hit, "text"]].values
    return df


def h3(test):
    ctx = pd.read_csv(OUT / "h3_contexts.csv", keep_default_na=False)
    df = test.merge(ctx, on="id", how="inner", validate="one_to_one")
    df["has_fact"] = (df.context != "").astype(int)
    df["context"] = [f"{DATE_NOTE} {c}".strip() for c in df.context]
    return df


def main():
    test = load_test()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("h1_noemoji", h1), ("h2_rephrase", h2), ("h3_context", h3)]:
        df = fn(test)
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
        print(f"{name}: {len(df)} tweets, {int(df.sarcastic.sum())} gold sarcastic")


if __name__ == "__main__":
    main()
