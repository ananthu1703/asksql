"""Execution accuracy: a predicted query is right when it returns the same rows as the gold query.

Rows are compared as a multiset, so column-equivalent answers in a different row order still
count, unless the gold query has ORDER BY, in which case order matters too.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass

from .schema import connect_readonly

TIMEOUT_S = 10.0


@dataclass
class ExecResult:
    rows: list[tuple] | None
    error: str | None = None


def run(db_path: str, sql: str, timeout_s: float = TIMEOUT_S) -> ExecResult:
    conn = connect_readonly(db_path)
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        return ExecResult(conn.execute(sql).fetchall())
    except Exception as exc:  # noqa: BLE001 - any failure means the query is wrong
        msg = "timeout" if "interrupted" in str(exc) else f"{type(exc).__name__}: {exc}"
        return ExecResult(None, msg)
    finally:
        conn.close()


def _norm(v):
    if isinstance(v, float):
        return round(v, 6)
    return v


def same_result(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    g = [tuple(_norm(v) for v in r) for r in gold]
    p = [tuple(_norm(v) for v in r) for r in pred]
    if ordered:
        return g == p
    return Counter(g) == Counter(p)


def is_correct(db_path: str, gold_sql: str, pred_sql: str) -> tuple[bool, str | None]:
    gold = run(db_path, gold_sql)
    if gold.rows is None:
        return False, f"gold query failed: {gold.error}"
    pred = run(db_path, pred_sql)
    if pred.rows is None:
        return False, pred.error
    ordered = bool(re.search(r"\border\s+by\b", gold_sql, re.I))
    ok = same_result(gold.rows, pred.rows, ordered)
    return ok, None if ok else "wrong result"
