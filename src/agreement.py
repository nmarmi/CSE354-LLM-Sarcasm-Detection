"""Inter-annotator agreement on the error tags.

  python src/agreement.py annotation/error_tagging_nicolo.csv

Compares the second annotator's `cause` codes with results/shared_errors.csv
(the first annotator's reviewed codes): Cohen's kappa, raw agreement, and the
rows where the two disagree.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent

a = pd.read_csv(ROOT / "results" / "shared_errors.csv", encoding="utf-8-sig")[["id", "error", "text", "cause"]]
b = pd.read_csv(sys.argv[1], encoding="utf-8-sig")[["id", "cause"]]
b["cause"] = b.cause.astype(str).str.strip().str.lower().str.split(":").str[0]
m = a.merge(b, on="id", suffixes=("_1", "_2"), validate="one_to_one")
print(f"n={len(m)}  raw agreement={(m.cause_1 == m.cause_2).mean():.3f}  "
      f"Cohen's kappa={cohen_kappa_score(m.cause_1, m.cause_2):.3f}")
for err, g in m.groupby("error"):
    print(f"  {err}: n={len(g)} agreement={(g.cause_1 == g.cause_2).mean():.3f} "
          f"kappa={cohen_kappa_score(g.cause_1, g.cause_2):.3f}")
print(pd.crosstab(m.cause_1, m.cause_2, rownames=["annotator 1"], colnames=["annotator 2"]))
dis = m[m.cause_1 != m.cause_2]
dis.to_csv(ROOT / "results" / "tag_disagreements.csv", index=False, encoding="utf-8-sig")
print(f"{len(dis)} disagreements -> results/tag_disagreements.csv")
