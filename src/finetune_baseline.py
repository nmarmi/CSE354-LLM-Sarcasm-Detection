"""Fine-tuned baseline: RoBERTa-style encoder + classification head on the
iSarcasmEval training split. Meant to run on a GPU (Google Colab).

  python src/finetune_baseline.py --model cardiffnlp/twitter-roberta-base --seeds 0 1 2

For each seed: train for --epochs epochs with class-weighted cross-entropy,
keep the epoch with the best dev F1 (sarcastic class), pick the decision
threshold that maximises dev F1, then predict the test set.
Writes outputs/test/baseline__<model>__seed<k>.jsonl (same format as the LLM
runs, so src/evaluate.py scores it) and results/baseline_<model>_log.json.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, TYPE_GROUPS, load_split  # noqa: E402


def batches(tok, texts, labels, bs, shuffle, max_len):
    idx = list(range(len(texts)))

    def collate(ids):
        enc = tok([texts[i] for i in ids], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([labels[i] for i in ids])
        return enc
    return DataLoader(idx, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    out = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        out.append(torch.softmax(model(**b).logits, -1)[:, 1].float().cpu())
    return torch.cat(out).numpy()


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def run_seed(args, seed, train, dev, test, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

    tr = batches(tok, list(train.text), list(train.sarcastic), args.batch_size, True, args.max_len)
    dv = batches(tok, list(dev.text), list(dev.sarcastic), 64, False, args.max_len)
    te = batches(tok, list(test.text), list(test.sarcastic), 64, False, args.max_len)

    pos = train.sarcastic.mean()
    weights = torch.tensor([1.0, (1 - pos) / pos], dtype=torch.float).to(device)  # ~1 : 3
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(tr) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best = {"dev_f1": -1}
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for b in tr:
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            loss = loss_fn(model(**b).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            tot += loss.item()
        p_dev = predict_proba(model, dv, device)
        f1_05 = f1_score(dev.sarcastic, (p_dev >= 0.5).astype(int), zero_division=0)
        print(f"seed {seed} epoch {ep}: loss {tot / len(tr):.4f}  dev F1@0.5 {f1_05:.4f}  ({time.time() - t0:.0f}s)")
        if f1_05 > best["dev_f1"]:
            thr, f1_thr = best_threshold(dev.sarcastic.values, p_dev)
            best = {"epoch": ep, "dev_f1": f1_05, "threshold": thr, "dev_f1_at_threshold": f1_thr,
                    "p_test": predict_proba(model, te, device)}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cardiffnlp/twitter-roberta-base")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="tiny subset, for a quick smoke test only")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    train, dev, test = load_split("train"), load_split("dev"), load_split("test")
    if args.limit:
        train, dev, test = train.head(args.limit), dev.head(args.limit), test.head(args.limit)

    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    out_dir = ROOT / "outputs" / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "seeds": {}}
    for seed in args.seeds:
        best = run_seed(args, seed, train, dev, test, device)
        p = best.pop("p_test")
        for name, thr in [("", 0.5), ("-tuned", best["threshold"])]:
            path = out_dir / f"baseline__{safe}{name}__seed{seed}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for row, prob in zip(test.itertuples(), p):
                    f.write(json.dumps({"id": row.id, "gold": int(row.sarcastic), "pred": int(prob >= thr),
                                        "prob": float(prob), "error": None,
                                        "types": {g: int(getattr(row, g)) for g in TYPE_GROUPS}}) + "\n")
        log["seeds"][seed] = best
        print(f"seed {seed}: best epoch {best['epoch']}, dev F1 {best['dev_f1']:.4f}, "
              f"threshold {best['threshold']:.2f} (dev F1 {best['dev_f1_at_threshold']:.4f})")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"baseline_{safe}_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
