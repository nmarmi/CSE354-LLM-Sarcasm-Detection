"""Score every prediction file in outputs/<split>/ and write results tables.

  python src/evaluate.py              # test split
  python src/evaluate.py --split train_sarc

Writes results/<split>_main.csv (Acc, P, R, F1 of the sarcastic class, macro F1)
and results/<split>_by_type.csv (recall per sarcasm type), and prints both.
Unparseable answers count as "non-sarcastic" and are reported in `unparsed`;
API failures are excluded and reported in `errors`.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, TYPE_GROUPS  # noqa: E402


def load_runs(split):
    runs = {}
    for p in sorted((ROOT / "outputs" / split).glob("*.jsonl")):
        recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if recs:
            runs[p.stem] = pd.DataFrame(recs)
    return runs


def score(df):
    ok = df[df.error.isna()] if "error" in df else df
    y = ok.gold.astype(int)
    yhat = ok.pred.fillna(0).astype(int)
    row = {
        "n": len(ok),
        "errors": len(df) - len(ok),
        "unparsed": int(ok.pred.isna().sum()),
        "acc": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1_sarcastic": f1_score(y, yhat, zero_division=0),
        "f1_macro": f1_score(y, yhat, average="macro", zero_division=0),
    }
    if "output_tokens" in ok and ok.output_tokens.notna().any():
        row["avg_out_tokens"] = ok.output_tokens.mean()
    return row


def by_type(df):
    ok = df[df.error.isna()] if "error" in df else df
    ok = ok[ok.gold == 1]
    types = pd.DataFrame(list(ok.types), index=ok.index)
    yhat = ok.pred.fillna(0).astype(int)
    row = {"all_sarcastic": yhat.mean()}
    for g in TYPE_GROUPS:
        m = types[g] == 1
        row[f"{g} (n={m.sum()})"] = yhat[m].mean() if m.any() else float("nan")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    runs = load_runs(args.split)
    if not runs:
        sys.exit(f"no prediction files in outputs/{args.split}/")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 3)

    if args.split != "train_sarc":   # train_sarc has only sarcastic tweets
        main_tab = pd.DataFrame({k: score(v) for k, v in runs.items()}).T
        main_tab.to_csv(out / f"{args.split}_main.csv")
        print(f"== {args.split}: overall ==\n{main_tab}\n")
    type_tab = pd.DataFrame({k: by_type(v) for k, v in runs.items()}).T
    type_tab.to_csv(out / f"{args.split}_by_type.csv")
    print(f"== {args.split}: recall by sarcasm type ==\n{type_tab}")


if __name__ == "__main__":
    main()
