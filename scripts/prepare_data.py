"""Build the training and evaluation files from the official Spider release.

  mlx/train.jsonl, mlx/valid.jsonl   chat format for mlx_lm.lora (from Spider's training split)
  dev.jsonl / test.jsonl      question, gold SQL and database path, for execution accuracy

Spider's dev and test sets use databases that never appear in training, so the scores measure
how well the model handles schemas it has never seen.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from asksql.execution import run
from asksql.prompt import messages, normalize_sql
from asksql.schema import demo_schema_text, schema_text

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/spider"
OUT = ROOT / "data/processed"
VALID_FRACTION = 0.05
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_TOKENS = 2048  # matches --max-seq-length in the training config


def load(name: str) -> list[dict]:
    return json.loads((RAW / name).read_text())


def db_path(db_id: str, test: bool = False) -> str:
    return str(RAW / ("test_database" if test else "database") / db_id / f"{db_id}.sqlite")


def write(name: str, rows: list[dict]) -> None:
    with (OUT / name).open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name:16} {len(rows):5} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=None,
                    help="use the demo schema layout with this many example values per text column")
    args = ap.parse_args()
    mlx_dir = "mlx" if args.examples is None else f"mlx-ex{args.examples}"
    (OUT / mlx_dir).mkdir(parents=True, exist_ok=True)

    def schema(path: str) -> str:
        return schema_text(path) if args.examples is None else demo_schema_text(path, args.examples)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    train, skipped, too_long = [], 0, 0
    for ex in load("train_spider.json") + load("train_others.json"):
        path = db_path(ex["db_id"])
        sql = normalize_sql(ex["query"])
        # A handful of gold queries don't run on their own database. Don't teach those.
        if run(path, sql).rows is None:
            skipped += 1
            continue
        msgs = messages(schema(path), ex["question"], sql)
        # Longer examples would be cut off during training, losing the answer at the end.
        if len(tok.encode(tok.apply_chat_template(msgs, tokenize=False))) > MAX_TOKENS:
            too_long += 1
            continue
        train.append({"messages": msgs})
    random.Random(0).shuffle(train)
    n_valid = int(len(train) * VALID_FRACTION)
    write(f"{mlx_dir}/train.jsonl", train[n_valid:])
    write(f"{mlx_dir}/valid.jsonl", train[:n_valid])
    print(f"skipped {skipped} examples whose gold SQL fails to run and {too_long} longer than {MAX_TOKENS} tokens")

    for name, file, test in (("dev.jsonl", "dev.json", False), ("test.jsonl", "test.json", True)):
        write(name, [{"db_id": ex["db_id"], "db_path": str(Path(db_path(ex["db_id"], test)).relative_to(ROOT)),
                      "question": ex["question"], "gold": normalize_sql(ex["query"])}
                     for ex in load(file)])


if __name__ == "__main__":
    main()
