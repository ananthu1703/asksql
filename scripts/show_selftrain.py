"""Print a summary of the self-training run: one question with the model's 4 tries, then the totals.

  uv run python scripts/show_selftrain.py
  uv run python scripts/show_selftrain.py --find "teachers who teach grade 1"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "What is the total balance of savings accounts not belonging"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--find", default=DEFAULT, help="start of the question to show")
    args = ap.parse_args()

    for line in (ROOT / "runs/selftrain/samples.jsonl").open():
        r = json.loads(line)
        if args.find.lower() in r["question"].lower():
            break
    else:
        raise SystemExit(f"No question matching {args.find!r}")

    print(f"QUESTION   {r['question']}")
    print(f"REFERENCE  {r['gold']}   (written by a person)\n")
    print("The model's 4 tries, each run on the database:")
    for i, s in enumerate(r["samples"], 1):
        print(f"  TRY {i}  {'PASS' if s['correct'] else 'FAIL'}  {s['sql']}")

    stats = json.loads((ROOT / "data/processed/mlx-selftrain/stats.json").read_text())
    print(f"\nAll {stats['questions']:,} training questions, 4 tries each:")
    print(f"  new correct queries kept      {stats['added']:,}")
    print(f"  dropped as right by luck      {stats['dropped_uninformative']:,}")
    print(f"  training set  {stats['original']:,} -> {stats['total']:,} examples")


if __name__ == "__main__":
    main()
