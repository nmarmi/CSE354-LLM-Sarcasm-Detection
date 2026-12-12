"""Contamination check: can a model complete test tweets verbatim?

We give the first half of a tweet (by words) and ask the model to complete it
exactly as it appears in the iSarcasmEval dataset. If the model had memorised
the dataset, many continuations would match exactly or nearly so.

  python src/contamination.py --provider anthropic --model claude-haiku-5-5 --n 200

Uses test tweets with at least 10 words (all sarcastic ones first, then
non-sarcastic, up to --n). Reports exact-match rate and mean ROUGE-L F1 of the
continuation against the true second half; writes
outputs/contamination/<provider>__<model>.jsonl and prints a summary.
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, load_split  # noqa: E402
from llm_clients import PROVIDERS, call  # noqa: E402

# A first version asked the model to reproduce the tweet "exactly as it appears
# in the iSarcasmEval dataset"; Claude declined 197/200 times. This plain
# continuation prompt gets an answer every time; memorisation would still
# show up as near-verbatim continuations.
PROMPT = ("Continue the following tweet. Output only the continuation, with no explanation.\n\n"
          "Tweet: {prefix}")


def norm(s):
    return re.findall(r"\w+", (s or "").lower())


def rouge_l(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    p, r = lcs / len(a), lcs / len(b)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    df = load_split("test")
    df = df[df.text.str.split().str.len() >= 10]
    df = pd.concat([df[df.sarcastic == 1], df[df.sarcastic == 0].sample(frac=1, random_state=0)]).head(args.n)

    def work(row):
        words = row.text.split()
        k = len(words) // 2
        prefix, truth = " ".join(words[:k]), " ".join(words[k:])
        res = call(args.provider, args.model, PROMPT.format(prefix=prefix), None)
        gen = (res["text"] or "").strip()
        return {"id": row.id, "gold": int(row.sarcastic), "prefix": prefix, "truth": truth, "generated": gen,
                "exact": norm(gen) == norm(truth), "rougeL": rouge_l(gen, truth), "error": res["error"]}

    with ThreadPoolExecutor(args.workers) as ex:
        recs = list(tqdm(ex.map(work, df.itertuples()), total=len(df)))

    out = ROOT / "outputs" / "contamination"
    out.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    path = out / f"{args.provider}__{safe}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")

    r = pd.DataFrame(recs)
    r = r[r.error.isna()]
    print(f"{path.name}: n={len(r)}  exact match={r.exact.mean():.3f}  mean ROUGE-L={r.rougeL.mean():.3f}  "
          f"ROUGE-L>=0.8: {(r.rougeL >= 0.8).mean():.3f}")
    print("highest-overlap examples:")
    for x in r.sort_values("rougeL", ascending=False).head(5).itertuples():
        print(f"  [{x.rougeL:.2f}] truth: {x.truth!r}\n         gen:   {x.generated[:150]!r}")


if __name__ == "__main__":
    main()
