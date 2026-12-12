"""Errors shared across the three LLMs (zero-shot standard runs), for manual tagging.

  python src/shared_errors.py [--n_fp 42] [--seed 0]

Picks every sarcastic tweet that at least 2 of the 3 models missed (false
negatives) plus a random sample of non-sarcastic tweets that all 3 models
called sarcastic (false positives). For each tweet it also shows Claude's
chain-of-thought answer, which helps a human see why it was misread.

Writes results/shared_errors.csv. Fill in `cause` by hand with one of the
codes below. "Reads as sarcastic" follows the iSarcasm definition (Oprea & Magdy,
2020): the literal and intended meanings diverge (opposite, exaggerated,
understated, or a rhetorical question whose implied answer contradicts reality).
  False negatives (gold sarcastic, model said non-sarcastic):
    literal   - the divergence is visible in the text, but the model took it literally
    context   - the divergence only shows with outside context (people, news, events)
    ambiguous - even with context, the text does not read as sarcastic
  False positives (gold non-sarcastic, model said sarcastic):
    ambiguous - the text reads as sarcastic, but the author labelled it non-sarcastic
    tone      - a sincere complaint, joke, insult or compliment that the model
                mistook for sarcasm
    cue       - sincere text; the model was misled by an emoji or punctuation
  other     - none of the above
Also prints error rates by surface feature for each model.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, load_split  # noqa: E402
from error_analysis import features  # noqa: E402

RUNS = {
    "claude": "anthropic__claude-haiku-5-5__zs__std",
    "gemini": "gemini__gemini-3.1-flash-lite__zs__std",
    "gptoss": "groq__openai-gpt-oss-120b__zs__std",
}
COT = "anthropic__claude-haiku-5-5__cot__std"


def load(run):
    out = {}
    for line in open(ROOT / "outputs" / "test" / f"{run}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        out[r["id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_fp", type=int, default=42)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="overwrite the hand-tagged CSV")
    args = ap.parse_args()

    test = load_split("test").set_index("id")
    df = test[["text", "sarcastic"]].copy()
    for k, run in RUNS.items():
        recs = load(run)
        df[k] = [recs[i]["pred"] or 0 for i in df.index]  # unparsed -> non-sarcastic
    df["n_wrong"] = sum((df[k] != df.sarcastic).astype(int) for k in RUNS)
    cot = load(COT)
    df["claude_cot"] = [cot[i]["text"].strip() for i in df.index]

    # error rate by surface feature, per model
    feats = pd.DataFrame([features(t) for t in df.text], index=df.index)
    rows = []
    for f in feats.columns:
        for gold in (0, 1):
            sub = df[(df.sarcastic == gold) & feats[f]]
            row = {"feature": f, "gold": "sarcastic" if gold else "non-sarcastic", "n": len(sub)}
            for k in RUNS:
                row[f"err_{k}"] = round((sub[k] != gold).mean(), 3) if len(sub) else None
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    fn = df[(df.sarcastic == 1) & (df.n_wrong >= 2)].assign(error="false negative")
    fp_all = df[(df.sarcastic == 0) & (df.n_wrong == 3)]
    fp = fp_all.sample(min(args.n_fp, len(fp_all)), random_state=args.seed).assign(error="false positive")
    out = pd.concat([fn, fp]).reset_index()
    out = out[["id", "error", "text", "claude", "gemini", "gptoss", "claude_cot"]]
    out["cause"] = ""
    out["notes"] = ""
    path = ROOT / "results" / "shared_errors.csv"
    if path.exists() and not args.force:
        print(f"\n{path} already exists (it holds the manual tags); not overwriting. Use --force.")
        return
    out.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows emoji
    print(f"\n{len(fn)} false negatives (>=2 models), {len(fp)} of {len(fp_all)} "
          f"false positives (all 3 models) -> {path}")


if __name__ == "__main__":
    main()
