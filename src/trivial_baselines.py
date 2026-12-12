"""Reference rows for the results table: random guessing (p=0.5, seed 0)
and always answering "sarcastic"."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, TYPE_GROUPS, load_split  # noqa: E402

for split in ["test", "train_sarc"]:
    df = load_split(split)
    rng = np.random.default_rng(0)
    preds = {"baseline__random": rng.integers(0, 2, len(df)), "baseline__all-sarcastic": np.ones(len(df), int)}
    out = ROOT / "outputs" / split
    out.mkdir(parents=True, exist_ok=True)
    for name, p in preds.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row, y in zip(df.itertuples(), p):
                f.write(json.dumps({"id": row.id, "gold": int(row.sarcastic), "pred": int(y), "error": None,
                                    "types": {g: int(getattr(row, g)) for g in TYPE_GROUPS}}) + "\n")
print("wrote trivial baselines")
