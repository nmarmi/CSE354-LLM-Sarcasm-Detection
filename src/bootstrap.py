"""95% bootstrap confidence intervals for the main results.

  python src/bootstrap.py [--B 2000]

1. results/test_ci.csv: sarcastic-class F1 of every test run with a 95% CI
   (tweets resampled with replacement, B times).
2. results/test_diffs.csv: paired differences between settings of the same
   model (the same resampled tweets for both runs), with a 95% CI and the
   share of resamples where the difference is <= 0 (a one-sided bootstrap
   p-value). A CI that excludes 0 means the difference is unlikely to be chance.
3. results/type_ci.csv: per-type recall on train_sarc with a 95% CI, and the
   gap between over/understatement and all other sarcastic tweets.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, TYPE_GROUPS  # noqa: E402

MODELS = {
    "Claude": "anthropic__claude-haiku-5-5",
    "Gemini": "gemini__gemini-3.1-flash-lite",
    "gpt-oss": "groq__openai-gpt-oss-120b",
}
ROBERTA = ["baseline__roberta-large__seed0", "baseline__roberta-large__seed1",
           "baseline__roberta-large__seed2"]


def load(split, run):
    recs = {}
    for line in open(ROOT / "outputs" / split / f"{run}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        recs[r["id"]] = r
    return recs


def f1_matrix(gold, pred, idx):
    """F1 of the sarcastic class for each bootstrap resample (rows of idx)."""
    g, p = gold[idx], pred[idx]
    tp = (g & p).sum(1)
    fp = (~g & p).sum(1)
    fn = (g & ~p).sum(1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    # ---------------- test F1 with CIs
    runs = sorted(p.stem for p in (ROOT / "outputs" / "test").glob("*.jsonl"))
    first = load("test", runs[0])
    ids = sorted(first)
    gold = np.array([first[i]["gold"] for i in ids], bool)
    idx = rng.integers(0, len(ids), size=(args.B, len(ids)))
    preds = {}
    rows = []
    for run in runs:
        recs = load("test", run)
        p = np.array([bool(recs[i]["pred"]) for i in ids])
        preds[run] = p
        boot = f1_matrix(gold, p, idx)
        lo, hi = ci(boot)
        point = f1_matrix(gold, p, np.arange(len(ids))[None, :])[0]
        rows.append({"run": run, "f1_sarcastic": round(point, 3),
                     "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "test_ci.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # ---------------- paired differences
    boots = {run: f1_matrix(gold, p, idx) for run, p in preds.items()}
    roberta = np.mean([boots[r] for r in ROBERTA], axis=0)
    roberta_point = np.mean([f1_matrix(gold, preds[r], np.arange(len(ids))[None, :])[0] for r in ROBERTA])
    diffs = []

    def add(name, a_boot, b_boot, a_point, b_point):
        d = a_boot - b_boot
        lo, hi = ci(d)
        diffs.append({"comparison": name, "diff": round(a_point - b_point, 3),
                      "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                      "p_one_sided": round(float((d <= 0).mean()), 4)})

    def pt(run):
        return f1_matrix(gold, preds[run], np.arange(len(ids))[None, :])[0]

    for m, pre in MODELS.items():
        zs, fs, cot = f"{pre}__zs__std", f"{pre}__fs__std", f"{pre}__cot__std"
        low, high = f"{pre}__zs__low", f"{pre}__zs__high"
        add(f"{m}: few-shot - zero-shot", boots[fs], boots[zs], pt(fs), pt(zs))
        add(f"{m}: CoT - zero-shot", boots[cot], boots[zs], pt(cot), pt(zs))
        add(f"{m}: effort high - low", boots[high], boots[low], pt(high), pt(low))
        add(f"{m} zero-shot - RoBERTa-large (3-seed mean)", boots[zs], roberta, pt(zs), roberta_point)
    pd.DataFrame(diffs).to_csv(ROOT / "results" / "test_diffs.csv", index=False)
    print()
    print(pd.DataFrame(diffs).to_string(index=False))

    # ---------------- per-type recall on train_sarc
    trows = []
    for m, pre in MODELS.items():
        recs = load("train_sarc", f"{pre}__zs__std")
        df = pd.DataFrame([{**r["types"], "pred": bool(r["pred"])} for r in recs.values()])
        n = len(df)
        tidx = rng.integers(0, n, size=(args.B, n))
        pred = df.pred.to_numpy()
        for g in TYPE_GROUPS:
            mask = df[g].to_numpy().astype(bool)
            if not mask.any():
                continue
            # resample within the type
            sub = pred[mask]
            b = sub[rng.integers(0, len(sub), size=(args.B, len(sub)))].mean(1)
            lo, hi = ci(b)
            trows.append({"model": m, "type": g, "n": int(mask.sum()), "recall": round(sub.mean(), 3),
                          "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
        # gap: over/understatement vs every other sarcastic tweet
        ou = df["over_understatement"].to_numpy().astype(bool)
        g_boot = (np.array([pred[i][ou[i]].mean() for i in tidx])
                  - np.array([pred[i][~ou[i]].mean() for i in tidx]))
        lo, hi = ci(g_boot)
        trows.append({"model": m, "type": "GAP over_understatement - rest",
                      "n": int(ou.sum()), "recall": round(pred[ou].mean() - pred[~ou].mean(), 3),
                      "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    pd.DataFrame(trows).to_csv(ROOT / "results" / "type_ci.csv", index=False)
    print()
    print(pd.DataFrame(trows).to_string(index=False))


if __name__ == "__main__":
    main()
