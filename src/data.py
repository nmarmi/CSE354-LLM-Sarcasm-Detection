"""Load iSarcasmEval (English) into tidy DataFrames.

Every split has the columns: id, text, sarcastic (0/1), and one 0/1 column per
type group in TYPE_GROUPS (all 0 for non-sarcastic tweets).

Splits
  train      : official train set minus the dev part
  dev        : 15% of the official train set (stratified, seed 42); used for
               baseline model selection (early stopping / threshold)
  test       : official English test set (1,400 tweets, 200 sarcastic);
               labels from task A, sarcasm types from task B
  train_sarc : sarcastic tweets of the official train set. Only for the
               supplementary per-type analysis of the LLMs (they never train on
               it), because some types have very few test examples. Few-shot
               retrieval never returns the query tweet itself.
  h1_noemoji, h2_rephrase, h3_context : modified inputs for the hypothesis
               tests, built by src/hypotheses.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "iSarcasmEval"

RAW_TYPES = ["sarcasm", "irony", "satire", "understatement", "overstatement", "rhetorical_question"]
# understatement (1 test tweet) and overstatement (10) are merged: both are
# about saying more/less than is meant.
TYPE_GROUPS = {
    "sarcasm": ["sarcasm"],
    "irony": ["irony"],
    "satire": ["satire"],
    "over_understatement": ["understatement", "overstatement"],
    "rhetorical_question": ["rhetorical_question"],
}
SEED = 42


def _add_groups(df: pd.DataFrame) -> pd.DataFrame:
    for g, cols in TYPE_GROUPS.items():
        df[g] = (df[cols].fillna(0).sum(axis=1) > 0).astype(int)
    return df


def _official_train() -> pd.DataFrame:
    df = pd.read_csv(DATA / "train" / "train.En.csv", index_col=0)
    df = df.dropna(subset=["tweet"]).rename(columns={"tweet": "text"})
    df["id"] = [f"train_{i}" for i in df.index]
    df["sarcastic"] = df["sarcastic"].astype(int)
    df[RAW_TYPES] = df[RAW_TYPES].fillna(0).astype(int)
    return _add_groups(df).reset_index(drop=True)


def load_test() -> pd.DataFrame:
    a = pd.read_csv(DATA / "test" / "task_A_En_test.csv")
    b = pd.read_csv(DATA / "test" / "task_B_En_test.csv")
    # task B has the same tweets in a different order (and 6 duplicate texts,
    # all non-sarcastic), so join on the text.
    b = b.drop_duplicates(subset="text")
    df = a.merge(b, on="text", how="left", validate="many_to_one")
    assert len(df) == len(a)
    df["id"] = [f"test_{i}" for i in range(len(df))]
    df[RAW_TYPES] = df[RAW_TYPES].fillna(0).astype(int)
    return _add_groups(df)


def load_train_dev() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _official_train()
    tr, dev = train_test_split(df, test_size=0.15, stratify=df["sarcastic"], random_state=SEED)
    return tr.reset_index(drop=True), dev.reset_index(drop=True)


def load_official_train() -> pd.DataFrame:
    return _official_train()


HYPOTHESIS_SPLITS = ["h1_noemoji", "h2_rephrase", "h3_context"]


def load_split(name: str) -> pd.DataFrame:
    if name in HYPOTHESIS_SPLITS:  # built by src/hypotheses.py
        return pd.read_csv(ROOT / "data" / "hypotheses" / f"{name}.csv", keep_default_na=False)
    if name == "test":
        return load_test()
    tr, dev = load_train_dev()
    if name == "train":
        return tr
    if name == "dev":
        return dev
    if name == "train_sarc":
        full = _official_train()
        return full[full.sarcastic == 1].reset_index(drop=True)
    raise ValueError(f"unknown split {name}")


if __name__ == "__main__":
    for s in ["train", "dev", "test", "train_sarc"]:
        d = load_split(s)
        print(f"{s:10s} n={len(d):5d} sarcastic={d.sarcastic.sum():4d}  types:",
              {g: int(d[g].sum()) for g in TYPE_GROUPS})
