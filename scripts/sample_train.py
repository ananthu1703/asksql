"""Self-training, step 1: let the fine-tuned model answer the training questions several times.

For each training question the model writes K queries with sampling turned on. Every query is run
on its database and marked correct when it returns the same rows as the reference query. Only the
training split is sampled, never the validation split or the dev set.

  uv run python scripts/sample_train.py --adapter adapters/r16-ex3 --k 4 --limit 64   # timing check
  uv run python scripts/sample_train.py --adapter adapters/r16-ex3 --k 4             # full run

Writes runs/selftrain/samples.jsonl, one line per question. Re-running skips questions already done.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from asksql.execution import is_correct
from asksql.prompt import extract_sql
from asksql.schema import demo_schema_text

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SCHEMA_PREFIX = "Database schema:\n"


def schema_to_db(examples: int) -> dict[str, str]:
    """The training file stores the schema text, not the database. Map one back to the other."""
    out = {}
    for path in sorted((ROOT / "data/raw/spider/database").glob("*/*.sqlite")):
        out[demo_schema_text(str(path), examples)] = str(path)
    return out


def load_train(data_dir: Path, examples: int) -> list[dict]:
    lookup = schema_to_db(examples)
    rows = []
    for i, line in enumerate((data_dir / "train.jsonl").open()):
        msgs = json.loads(line)["messages"]
        user = msgs[1]["content"]
        schema, question = user[len(SCHEMA_PREFIX):].rsplit("\n\nQuestion: ", 1)
        rows.append({"idx": i, "db_path": lookup[schema], "question": question,
                     "gold": msgs[2]["content"], "prompt": msgs[:2]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/processed/mlx-ex3")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=32, help="sequences generated together")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="runs/selftrain/samples.jsonl")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(0)
    # MLX keeps freed buffers for reuse. Uncapped, that pool grew to 8 GB on top of the 3 GB model
    # and pushed a 16 GB Mac into swap.
    mx.set_cache_limit(1 << 30)
    rows = load_train(ROOT / args.data, args.examples)
    if args.limit:
        rows = rows[:args.limit]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["idx"] for line in out_path.open()}
    todo = [r for r in rows if r["idx"] not in done]
    print(f"{len(rows)} questions, {len(done)} already done, {len(todo)} to go, k={args.k}")

    model, tok = load(BASE_MODEL, adapter_path=args.adapter)
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)
    for r in todo:
        text = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False)
        r["tokens"] = tok.encode(text, add_special_tokens=False)
    todo.sort(key=lambda r: len(r["tokens"]))  # similar lengths batch better

    def prefill(tokens: list[int]) -> list:
        """Read the prompt once (all but its last token). The K samples share this cache."""
        cache = make_prompt_cache(model)
        model(mx.array(tokens[:-1])[None], cache=cache)
        mx.eval([c.state for c in cache])
        return cache

    per_batch = max(1, args.batch_size // args.k)
    t0, n_done, n_correct = time.time(), 0, 0
    with out_path.open("a") as f:
        for start in range(0, len(todo), per_batch):
            chunk = todo[start:start + per_batch]
            caches = [prefill(r["tokens"]) for r in chunk]
            prompts = [[r["tokens"][-1]] for r in chunk for _ in range(args.k)]
            shared = [c for c in caches for _ in range(args.k)]
            texts = batch_generate(model, tok, prompts, prompt_caches=shared, max_tokens=256,
                                   sampler=sampler).texts
            mx.clear_cache()
            for j, r in enumerate(chunk):
                samples = []
                for text in texts[j * args.k:(j + 1) * args.k]:
                    sql = extract_sql(text)
                    ok, why = is_correct(r["db_path"], r["gold"], sql)
                    samples.append({"sql": sql, "correct": ok, "error": why})
                    n_correct += ok
                f.write(json.dumps({"idx": r["idx"], "db_path": str(Path(r["db_path"]).relative_to(ROOT)),
                                    "question": r["question"], "gold": r["gold"], "samples": samples}) + "\n")
            f.flush()
            n_done += len(chunk)
            rate = (time.time() - t0) / n_done
            print(f"\r  {n_done}/{len(todo)} questions, {n_correct / (n_done * args.k):.1%} of samples correct, "
                  f"{rate:.2f}s per question, about {rate * (len(todo) - n_done) / 3600:.1f}h left",
                  end="", flush=True)
    print()


if __name__ == "__main__":
    main()
