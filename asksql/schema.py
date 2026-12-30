"""Turn a SQLite database into the schema text the model sees in its prompt."""

from __future__ import annotations

import re
import sqlite3
from functools import lru_cache
from pathlib import Path


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def _clean(ddl: str) -> str:
    # Spider DDL is hand-written with mixed spacing and quotes. Collapse it to one line per column.
    ddl = re.sub(r"[ \t]+", " ", ddl)
    lines = [ln.strip() for ln in ddl.splitlines() if ln.strip()]
    out = [lines[0]] + ["  " + ln for ln in lines[1:-1]] + ([lines[-1]] if len(lines) > 1 else [])
    return "\n".join(out)


@lru_cache(maxsize=512)
def schema_text(db_path: str) -> str:
    """CREATE TABLE statements for every table, in the order they were created."""
    conn = connect_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    return "\n\n".join(_clean(r[0]) + ";" for r in rows)


# --- Demo layout -------------------------------------------------------------------------------
# The demo reads its schema from Postgres (asksql.pg.schema_text). Training uses this function to
# write SQLite schemas in exactly the same layout, so the model sees one format everywhere.

INT = re.compile(r"-?\d+")
NUM = re.compile(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")
SQLITE_TYPE = {"bigint": "integer", "double precision": "real", "text": "text"}


def blank(v) -> bool:
    """Spider stores missing numbers as NULL, "" or the word 'null'."""
    return v is None or str(v).strip().lower() in ("", "null")


def value_type(values: list) -> str:
    """Postgres type for a column, from the values actually stored (Spider often keeps numbers as text)."""
    vals = [str(v).strip() for v in values if not blank(v)]
    if vals and all(INT.fullmatch(v) for v in vals):
        return "bigint"
    if vals and all(NUM.fullmatch(v) for v in vals):
        return "double precision"
    return "text"


def example_line(values: list[str]) -> str:
    return " -- e.g. " + ", ".join("'" + v.replace("'", "''")[:40] + "'" for v in values) if values else ""


@lru_cache(maxsize=512)
def demo_schema_text(db_path: str, examples: int = 3) -> str:
    conn = connect_readonly(db_path)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        out = []
        for t in tables:
            info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()  # cid, name, type, notnull, default, pk
            rows = conn.execute(f'SELECT * FROM "{t}"').fetchall()
            pk = [c[1] for c in sorted(info, key=lambda c: c[5]) if c[5]]
            lines = []
            for i, c in enumerate(info):
                typ = value_type([r[i] for r in rows])
                line = f"`{c[1]}` {SQLITE_TYPE[typ]}" + (" NOT NULL" if c[1] in pk else "")
                if typ == "text" and examples:
                    counts: dict[str, int] = {}
                    for r in rows:
                        v = r[i]
                        if v is not None and str(v) != "":
                            counts[str(v)] = counts.get(str(v), 0) + 1
                    top = sorted(counts, key=lambda v: (-counts[v], v))[:examples]
                    line += example_line(top)
                lines.append(line)
            if pk:
                lines.append("PRIMARY KEY (" + ",".join(f"`{c}`" for c in pk) + ")")
            fks = conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()  # id, seq, table, from, to, ...
            for f in sorted(fks, key=lambda f: f"{t}_{f[3]}_fkey".lower()):
                if f[4]:
                    lines.append(f"FOREIGN KEY (`{f[3]}`) REFERENCES `{f[2]}` (`{f[4]}`)")
            out.append(f"CREATE TABLE `{t}` (\n  " + "\n  , ".join(lines) + "\n);")
        return "\n\n".join(out)
    finally:
        conn.close()
