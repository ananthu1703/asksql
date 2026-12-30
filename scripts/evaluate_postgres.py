"""Execution accuracy on Postgres for the demo databases.

The schema in the prompt is read from Postgres, the model's SQL is translated and run there, and
the rows are compared with the gold query run on the original SQLite file.

  uv run python scripts/evaluate_postgres.py
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from asksql import pg
from asksql.execution import run as run_sqlite, same_result
from asksql.model import MODEL_PATH, generate_sql

ROOT = Path(__file__).resolve().parents[1]
DBS = ["world_1", "car_1", "concert_singer"]
EXAMPLES = int(os.environ.get("ASKSQL_EXAMPLES", "3"))  # example values shown per text column


NUMBER = re.compile(r"-?(\d+\.?\d*|\.\d+)")


def norm(rows: list[tuple]) -> list[tuple]:
    """Postgres keeps numbers as numbers where Spider's SQLite files often keep them as text ('2015').
    Compare them as numbers on both sides."""
    def v(x):
        if hasattr(x, "is_finite"):  # Decimal
            return float(x)
        if isinstance(x, str) and NUMBER.fullmatch(x.strip()):
            return float(x)
        return x
    return [tuple(v(x) for x in r) for r in rows]


def main() -> None:
    rows = [json.loads(x) for x in (ROOT / "data/processed/dev.jsonl").open()]
    out_dir = ROOT / "runs/postgres"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, errors, total, correct = {}, Counter(), 0, 0
    with (out_dir / f"{Path(MODEL_PATH).name}-ex{EXAMPLES}.jsonl").open("w") as f:
        for db in DBS:
            qs = [r for r in rows if r["db_id"] == db]
            preds = generate_sql(pg.schema_text(db, EXAMPLES), [r["question"] for r in qs])
            ok_n = 0
            for r, pred in zip(qs, preds):
                gold = run_sqlite(str(ROOT / r["db_path"]), r["gold"]).rows
                err, ok, pg_sql = None, False, None
                try:
                    pg_sql = pg.translate(pred, pg.names(db))
                    _, got = pg.run(db, pg_sql, max_rows=None)
                    ordered = bool(re.search(r"\border\s+by\b", r["gold"], re.I))
                    ok = same_result(norm(gold), norm(got), ordered)
                    err = None if ok else "wrong result"
                except Exception as exc:  # noqa: BLE001
                    err = type(exc).__name__
                ok_n += ok
                if err:
                    errors[err] += 1
                f.write(json.dumps({**r, "pred": pred, "pg_sql": pg_sql, "correct": ok, "error": err}) + "\n")
            summary[db] = {"correct": ok_n, "total": len(qs), "accuracy": round(ok_n / len(qs), 4)}
            total += len(qs)
            correct += ok_n
            print(f"  {db:16} {ok_n}/{len(qs)} = {ok_n / len(qs):.1%}")
    summary["all"] = {"correct": correct, "total": total, "accuracy": round(correct / total, 4)}
    summary["errors"] = dict(errors.most_common())
    summary["model"] = MODEL_PATH
    summary["examples"] = EXAMPLES
    (out_dir / f"{Path(MODEL_PATH).name}-ex{EXAMPLES}.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"postgres: {correct}/{total} = {correct / total:.1%}  errors: {dict(errors)}")


if __name__ == "__main__":
    main()
