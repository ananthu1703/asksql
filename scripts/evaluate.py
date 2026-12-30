"""Score a model on Spider by execution accuracy.

Examples:
  uv run python scripts/evaluate.py --name base-0shot
  uv run python scripts/evaluate.py --name base-3shot --shots 3
  uv run python scripts/evaluate.py --name lora --adapter adapters/run1
  uv run python scripts/evaluate.py --name qwen3.5-4b --backend ollama --model qwen3.5:4b

Writes runs/<split>/<name>.jsonl (every prediction) and runs/<split>/<name>.summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from asksql.execution import is_correct
from asksql.prompt import extract_sql, messages
from asksql.schema import demo_schema_text, schema_text

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Fixed few-shot examples, short so they don't crowd the prompt. pets_1 and tvshow turned out to be
# dev databases, so the 3-shot baseline saw two dev schemas and is slightly optimistic.
SHOTS = [
    ("pets_1", "How many pets are owned by students older than 20?",
     "SELECT count(*) FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid WHERE T1.age > 20"),
    ("department_management", "List the name, born state and age of the heads of departments ordered by age.",
     "SELECT name, born_state, age FROM head ORDER BY age"),
    ("tvshow", "Which countries have more than two TV channels?",
     "SELECT country FROM tv_channel GROUP BY country HAVING count(*) > 2"),
]


def features(sql: str) -> list[str]:
    """Rough query type, for the error breakdown."""
    s = sql.lower()
    tags = []
    if " join " in s:
        tags.append("join")
    if "group by" in s:
        tags.append("group by")
    if "order by" in s:
        tags.append("order by")
    if s.count("select") > 1:
        tags.append("nested / set ops")
    return tags or ["simple"]


def shot_examples(n: int) -> list[tuple[str, str, str]]:
    out = []
    for db_id, q, sql in SHOTS[:n]:
        path = ROOT / "data/raw/spider/database" / db_id / f"{db_id}.sqlite"
        out.append((schema_text(str(path)), q, sql))
    return out


def mlx_predict(model_id: str, adapter: str | None, prompts: list[list[dict]], batch_size: int) -> list[str]:
    from mlx_lm import batch_generate, load

    model, tok = load(model_id, adapter_path=adapter)
    encoded = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in prompts]
    encoded = [tok.encode(e, add_special_tokens=False) for e in encoded]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))  # similar lengths batch better
    out: list[str] = [""] * len(encoded)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        res = batch_generate(model, tok, [encoded[i] for i in idx], max_tokens=256)
        for i, text in zip(idx, res.texts):
            out[i] = text
        print(f"\r  generated {min(start + batch_size, len(order))}/{len(order)}", end="", flush=True)
    print()
    return out


def ollama_predict(model: str, prompts: list[list[dict]]) -> list[str]:
    out = []
    for n, msgs in enumerate(prompts, 1):
        body = json.dumps({"model": model, "messages": msgs, "stream": False, "think": False,
                           "options": {"temperature": 0, "num_predict": 256}}).encode()
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out.append(json.load(r)["message"]["content"])
        print(f"\r  generated {n}/{len(prompts)}", end="", flush=True)
    print()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--backend", default="mlx", choices=["mlx", "ollama"])
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--adapter")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--examples", type=int, default=None,
                    help="demo schema layout with this many example values per text column")
    args = ap.parse_args()

    rows = [json.loads(line) for line in (ROOT / f"data/processed/{args.split}.jsonl").open()]
    if args.limit:
        rows = rows[:args.limit]
    shots = shot_examples(args.shots)
    def schema(path: str) -> str:
        return schema_text(path) if args.examples is None else demo_schema_text(path, args.examples)

    prompts = [messages(schema(str(ROOT / r["db_path"])), r["question"], examples=shots) for r in rows]

    t0 = time.time()
    if args.backend == "mlx":
        replies = mlx_predict(args.model, args.adapter, prompts, args.batch_size)
    else:
        replies = ollama_predict(args.model, prompts)
    gen_s = time.time() - t0

    out_dir = ROOT / "runs" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    errors: dict[str, int] = defaultdict(int)
    correct = 0
    with (out_dir / f"{args.name}.jsonl").open("w") as f:
        for r, reply in zip(rows, replies):
            pred = extract_sql(reply)
            ok, why = is_correct(str(ROOT / r["db_path"]), r["gold"], pred)
            correct += ok
            for t in features(r["gold"]):
                by_type[t][0] += ok
                by_type[t][1] += 1
            if not ok:
                errors[re.sub(r":.*", "", why or "")] += 1
            f.write(json.dumps({**r, "pred": pred, "raw": reply, "correct": ok, "error": why}) + "\n")

    summary = {
        "name": args.name, "split": args.split, "backend": args.backend, "model": args.model,
        "adapter": args.adapter, "shots": args.shots, "examples": args.examples, "n": len(rows), "correct": correct,
        "accuracy": round(correct / len(rows), 4), "seconds": round(gen_s, 1),
        "by_type": {k: {"correct": c, "total": n, "accuracy": round(c / n, 4)} for k, (c, n) in sorted(by_type.items())},
        "errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])),
    }
    (out_dir / f"{args.name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{args.name}: {correct}/{len(rows)} = {summary['accuracy']:.1%} in {gen_s:.0f}s")
    for k, v in summary["by_type"].items():
        print(f"  {k:18} {v['accuracy']:.1%} ({v['correct']}/{v['total']})")
    print("  errors:", summary["errors"])


if __name__ == "__main__":
    main()
