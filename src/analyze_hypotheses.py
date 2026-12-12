"""Results of the three hypothesis tests (see src/hypotheses.py).

  python src/analyze_hypotheses.py

Compares each model's zero-shot standard answers on the modified inputs with
its answers on the original inputs (outputs/test/...), tweet by tweet.
McNemar's exact test (two-sided binomial test on the flipped pairs) says
whether the change in "called sarcastic" is larger than chance.
Writes results/hypotheses.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, load_split  # noqa: E402

MODELS = {
    "Claude": "anthropic__claude-haiku-5-5__zs__std",
    "Gemini": "gemini__gemini-3.1-flash-lite__zs__std",
    "gpt-oss": "groq__openai-gpt-oss-120b__zs__std",
}


def preds(split, run):
    out = {}
    for line in open(ROOT / "outputs" / split / f"{run}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        out[r["id"]] = r["pred"] or 0  # unparsed -> non-sarcastic
    return pd.Series(out)


def mcnemar(before, after):
    """p-value for a change in the share called sarcastic (paired)."""
    up = int(((before == 0) & (after == 1)).sum())
    down = int(((before == 1) & (after == 0)).sum())
    p = binomtest(up, up + down).pvalue if up + down else 1.0
    return up, down, p


def row(hyp, model, subset, n, before, after, up, down, p):
    return {"hypothesis": hyp, "model": model, "subset": subset, "n": n,
            "sarcastic_before": round(before, 3), "sarcastic_after": round(after, 3),
            "flipped_to_sarc": up, "flipped_to_non": down, "p_mcnemar": round(p, 4)}


def main():
    rows = []

    # H1: emoji removed. Share called sarcastic, before vs after, by gold label.
    h1 = load_split("h1_noemoji").set_index("id")
    for m, run in MODELS.items():
        b, a = preds("test", run).reindex(h1.index), preds("h1_noemoji", run).reindex(h1.index)
        for gold, name in [(0, "non-sarcastic (false positives)"), (1, "sarcastic (recall)")]:
            idx = h1.index[h1.sarcastic == gold]
            rows.append(row("H1 emoji removed", m, name, len(idx), b[idx].mean(), a[idx].mean(),
                            *mcnemar(b[idx], a[idx])))

    # H2: sarcastic tweet vs the author's non-sarcastic rephrase, within pairs.
    h2 = load_split("h2_rephrase")
    for m, run in MODELS.items():
        p = preds("h2_rephrase", run)
        sarc = h2[h2.sarcastic == 1].set_index("pair")
        reph = h2[h2.sarcastic == 0].set_index("pair")
        s, r = p[sarc.id].set_axis(sarc.index), p[reph.id].set_axis(reph.index)
        rows.append(row("H2 rephrase", m, "sarcastic original -> rephrase", len(s), s.mean(), r.mean(),
                        *mcnemar(s, r)))

    # H3: background note before the tweet.
    h3 = load_split("h3_context").set_index("id")
    groups = {
        "missed sarcasm, with facts": (h3.sarcastic == 1) & (h3.has_fact == 1),
        "missed sarcasm, date only": (h3.sarcastic == 1) & (h3.has_fact == 0),
        "control non-sarcastic, all": h3.sarcastic == 0,
    }
    for m, run in MODELS.items():
        b, a = preds("test", run).reindex(h3.index), preds("h3_context", run).reindex(h3.index)
        for name, mask in groups.items():
            idx = h3.index[mask]
            rows.append(row("H3 background", m, name, len(idx), b[idx].mean(), a[idx].mean(),
                            *mcnemar(b[idx], a[idx])))

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "hypotheses.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
