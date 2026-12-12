"""Build prompts (zs / fs / cot) and parse model outputs into labels."""
import re
from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from data import ROOT, load_official_train

PROMPTS = ROOT / "prompts"
SETTINGS = ["zs", "fs", "cot"]
LABEL = {1: "sarcastic", 0: "non-sarcastic"}


@lru_cache
def _instruction(cot: bool) -> str:
    name = "instruction_cot.txt" if cot else "instruction.txt"
    return (PROMPTS / name).read_text(encoding="utf-8").strip()


class Retriever:
    """kNN demonstration retrieval: for a query, the most similar sarcastic
    and the most similar non-sarcastic tweet from the official training set
    (never the query tweet itself)."""

    def __init__(self):
        self.pool = load_official_train()[["id", "text", "sarcastic"]].reset_index(drop=True)
        self.vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.X = self.vec.fit_transform(self.pool.text)

    def demos(self, text: str, query_id: str | None = None) -> list[dict]:
        sims = linear_kernel(self.vec.transform([text]), self.X).ravel()
        order = sims.argsort()[::-1]
        out = {}
        for i in order:
            row = self.pool.iloc[i]
            if row.id == query_id or row.text == text:
                continue
            out.setdefault(int(row.sarcastic), row)
            if len(out) == 2:
                break
        # most similar first
        rows = sorted(out.values(), key=lambda r: -sims[r.name])
        return [{"id": r.id, "text": r.text, "label": LABEL[int(r.sarcastic)]} for r in rows]


def build_prompt(setting: str, text: str, demos: list[dict] | None = None,
                 context: str | None = None) -> str:
    parts = [_instruction(cot=(setting == "cot"))]
    if setting in ("fs", "cot"):
        assert demos, "few-shot settings need demonstrations"
        ex = "\n\n".join(f"Text: {d['text']}\nLabel: {d['label']}" for d in demos)
        parts.append("Examples:\n\n" + ex)
        parts.append("Now classify this input text.")
    if context:  # hypothesis H3: factual background placed before the tweet
        parts.append(f"Background: {context}")
    parts.append(f"Input text: {text}" + ("" if setting == "cot" else "\nLabel:"))
    return "\n\n".join(parts)


_LABEL_RE = re.compile(r"\b(non[\s-]?sarcastic|not\s+sarcastic|sarcastic)\b", re.I)


def parse_label(output: str | None) -> int | None:
    """1 = sarcastic, 0 = non-sarcastic, None = could not parse.
    Uses the last label mentioned (CoT answers discuss both before deciding)."""
    if not output:
        return None
    m = re.findall(r"label\s*[:：]\s*\**\s*(non[\s-]?sarcastic|not\s+sarcastic|sarcastic)", output, re.I)
    found = m[-1] if m else None
    if found is None:
        hits = _LABEL_RE.findall(output)
        if not hits:
            return None
        found = hits[-1]
    return 0 if re.match(r"(non|not)", found, re.I) else 1


if __name__ == "__main__":
    from data import load_test
    t = load_test().iloc[2]
    r = Retriever()
    d = r.demos(t.text, t.id)
    for s in SETTINGS:
        print(f"===== {s} =====")
        print(build_prompt(s, t.text, d))
    for o in ["sarcastic", "Non-sarcastic", "...so it's not sarcastic.\nLabel: sarcastic", "**Label:** non-sarcastic", "hmm"]:
        print(repr(o), "->", parse_label(o))
