"""Error analysis helpers for one run.

  python src/error_analysis.py <run_name> [--n 60]

1. Prints error rates split by surface features (hashtag, emoji, URL,
   @mention, question mark, length) for sarcastic and non-sarcastic tweets.
2. Writes results/errors_<run_name>.csv: a random sample of misclassified
   tweets (half false negatives, half false positives) with empty columns for
   manual tagging. Fill in `cause` with one of:
     context   - needs outside context (news, prior tweets, images, events)
     ambiguous - the label itself is debatable from the text alone
     cue       - relies on hashtags / emoji / punctuation the model misread
     literal   - the model took a sarcastic statement literally
     tone      - the model mistook negativity/humour/exaggeration for sarcasm
     other
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, load_split  # noqa: E402

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def features(text):
    return {
        "hashtag": bool(re.search(r"#\w+", text)),
        "emoji": bool(EMOJI.search(text)),
        "url": "http" in text,
        "mention": bool(re.search(r"@\w+", text)),
        "question": "?" in text,
        "short (<10 words)": len(text.split()) < 10,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    path = ROOT / "outputs" / args.split / f"{args.run}.jsonl"
    recs = pd.DataFrame([json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()])
    recs = recs[recs.error.isna()].rename(columns={"text": "model_output"})
    if "model_output" not in recs:
        recs["model_output"] = ""
    df = load_split(args.split)[["id", "text"]].merge(recs, on="id")
    df["pred"] = df.pred.fillna(0).astype(int)
    df["wrong"] = df.pred != df.gold
    feats = pd.DataFrame([features(t) for t in df.text], index=df.index)

    rows = []
    for gold, name in [(1, "sarcastic (miss rate)"), (0, "non-sarcastic (false-alarm rate)")]:
        sub = df.gold == gold
        for f in feats:
            for val in (True, False):
                m = sub & (feats[f] == val)
                rows.append({"tweets": name, "feature": f, "has_feature": val, "n": int(m.sum()),
                             "error_rate": df.wrong[m].mean() if m.any() else float("nan")})
    tab = pd.DataFrame(rows).pivot_table(index=["tweets", "feature"], columns="has_feature",
                                         values=["error_rate", "n"])
    pd.set_option("display.width", 200, "display.max_columns", 10, "display.precision", 3)
    print(tab)

    fn = df[(df.gold == 1) & df.wrong]
    fp = df[(df.gold == 0) & df.wrong]
    k = args.n // 2
    sample = pd.concat([fn.sample(min(k, len(fn)), random_state=0),
                        fp.sample(min(args.n - min(k, len(fn)), len(fp)), random_state=0)])
    sample = sample.assign(error=lambda d: d.gold.map({1: "false negative", 0: "false positive"}),
                           cause="", notes="")
    out = ROOT / "results" / f"errors_{args.run}.csv"
    out.parent.mkdir(exist_ok=True)
    sample[["id", "error", "text", "model_output", "cause", "notes"]].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n{len(fn)} false negatives, {len(fp)} false positives; wrote {len(sample)} to {out}")


if __name__ == "__main__":
    main()
