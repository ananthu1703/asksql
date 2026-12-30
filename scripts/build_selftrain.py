"""Self-training, step 2: turn the model's verified answers into a new training set.

Keeps every original example and adds, for each question, up to --per-question sampled queries that
returned the reference rows but are written differently from the reference and from each other.
The validation file is copied unchanged, so validation loss stays comparable with earlier runs.

  uv run python scripts/build_selftrain.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

from asksql.execution import run

ROOT = Path(__file__).resolve().parents[1]


def shape(sql: str) -> str:
    """Spelling-insensitive form, so 'F' vs "F" or a change of case doesn't count as a new query."""
    s = sql.lower().replace('"', "'")
    return re.sub(r"\s+", "", s).rstrip(";")


def informative(db_path: str, gold: str) -> bool:
    """Matching an empty result, or one that is only zeros and NULLs, proves little: many wrong
    queries return the same thing. Several Spider databases have empty tables, so this matters."""
    rows = run(str(ROOT / db_path), gold).rows
    return bool(rows) and any(v not in (None, 0, 0.0, "") for row in rows for v in row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="runs/selftrain/samples.jsonl")
    ap.add_argument("--src", default="data/processed/mlx-ex3")
    ap.add_argument("--out", default="data/processed/mlx-selftrain")
    ap.add_argument("--per-question", type=int, default=2)
    args = ap.parse_args()

    src, out = ROOT / args.src, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    original = [json.loads(line) for line in (src / "train.jsonl").open()]
    samples = {}
    for line in (ROOT / args.samples).open():
        r = json.loads(line)
        samples[r["idx"]] = r

    added, rows = 0, list(original)
    stats = {"questions": len(samples), "all_correct": 0, "some_correct": 0, "none_correct": 0,
             "with_new_variant": 0, "dropped_uninformative": 0}
    for idx, r in samples.items():
        n_ok = sum(s["correct"] for s in r["samples"])
        k = len(r["samples"])
        stats["all_correct" if n_ok == k else "none_correct" if n_ok == 0 else "some_correct"] += 1
        seen = {shape(r["gold"])}
        new = []
        for s in r["samples"]:
            if s["correct"] and shape(s["sql"]) not in seen:
                seen.add(shape(s["sql"]))
                new.append(s["sql"])
        new = new[:args.per_question]
        if new and not informative(r["db_path"], r["gold"]):
            stats["dropped_uninformative"] += len(new)
            new = []
        stats["with_new_variant"] += bool(new)
        msgs = original[idx]["messages"]
        for sql in new:
            rows.append({"messages": msgs[:2] + [{"role": "assistant", "content": sql}]})
            added += 1

    random.Random(0).shuffle(rows)
    with (out / "train.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    shutil.copy(src / "valid.jsonl", out / "valid.jsonl")
    stats.update(original=len(original), added=added, total=len(rows))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
