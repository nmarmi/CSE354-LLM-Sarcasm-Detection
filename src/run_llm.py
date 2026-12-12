"""Run one LLM configuration over a split and save predictions as JSONL.

Examples
  python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting zs
  python src/run_llm.py --provider anthropic --model claude-haiku-5-5 --setting zs --effort high
  python src/run_llm.py --provider groq --model <model> --setting fs --limit 100

Output: outputs/<split>/<provider>__<model>__<setting>__<effort|std>.jsonl,
one line per tweet. Re-running the same command resumes: tweets that already
have an answer are skipped, failed ones are retried.
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from data import HYPOTHESIS_SPLITS, ROOT, TYPE_GROUPS, load_split  # noqa: E402
from llm_clients import PROVIDERS, call  # noqa: E402
from prompts import SETTINGS, Retriever, build_prompt, parse_label  # noqa: E402


def run_name(provider, model, setting, effort):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    return f"{provider}__{safe}__{setting}__{effort or 'std'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--setting", required=True, choices=SETTINGS)
    ap.add_argument("--effort", choices=["low", "medium", "high"], default=None,
                    help="omit for a standard (no-reasoning) run")
    ap.add_argument("--split", default="test", choices=["test", "dev", "train_sarc"] + HYPOTHESIS_SPLITS)
    ap.add_argument("--limit", type=int, default=None,
                    help="only a fixed stratified sample of N tweets (pilot runs)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    df = load_split(args.split)
    if args.limit and args.limit < len(df):
        # fixed stratified sample, so pilot runs are reproducible
        strat = df.sarcastic if df.sarcastic.nunique() > 1 else None
        df, _ = train_test_split(df, train_size=args.limit, stratify=strat, random_state=0)

    out_dir = ROOT / "outputs" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (run_name(args.provider, args.model, args.setting, args.effort) + ".jsonl")

    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["error"] is None:
                done[rec["id"]] = rec
    todo = df[~df.id.isin(done)]
    print(f"{path.name}: {len(done)} done, {len(todo)} to run")
    if todo.empty:
        return

    retriever = Retriever() if args.setting in ("fs", "cot") else None
    lock = threading.Lock()

    def work(row):
        demos = retriever.demos(row.text, row.id) if retriever else None
        prompt = build_prompt(args.setting, row.text, demos, getattr(row, "context", None))
        res = call(args.provider, args.model, prompt, args.effort)
        rec = {
            "id": row.id, "gold": int(row.sarcastic),
            "types": {g: int(getattr(row, g)) for g in TYPE_GROUPS},
            "pred": parse_label(res["text"]),
            "demo_ids": [d["id"] for d in demos] if demos else None,
            "provider": args.provider, "model": args.model,
            "setting": args.setting, "effort": args.effort,
            **res,
        }
        return rec

    # keep only successful lines + new results (drop old failed lines)
    with lock:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()),
                        encoding="utf-8")
    n_err = 0
    with ThreadPoolExecutor(args.workers) as ex, path.open("a", encoding="utf-8") as f:
        futs = [ex.submit(work, r) for r in todo.itertuples()]
        for fut in tqdm(as_completed(futs), total=len(futs)):
            try:
                rec = fut.result()
            except Exception as e:  # a bug in our own code: stop the run instead of waiting
                ex.shutdown(cancel_futures=True)
                raise SystemExit(f"run aborted: {type(e).__name__}: {e}") from e
            n_err += rec["error"] is not None
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"finished; {n_err} errors (re-run the same command to retry them)")
    if n_err:
        errs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        print("example error:", next(r["error"] for r in errs if r["error"]))


if __name__ == "__main__":
    main()
