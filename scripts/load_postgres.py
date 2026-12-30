"""Copy a few Spider dev databases (never seen in training) into Postgres, one schema each.

Names are lower-cased so the model's unquoted identifiers match. Column types come from the
values actually stored, because Spider's SQLite files often keep text in integer columns.
Also creates the read-only role the demo queries run as.

  docker compose up -d && uv run python scripts/load_postgres.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import psycopg
from psycopg import sql

from asksql.pg import ADMIN_DSN
from asksql.schema import blank, value_type

ROOT = Path(__file__).resolve().parents[1]
DEMO_DBS = ["world_1", "car_1", "concert_singer"]


pg_type = value_type
_blank = blank


def clean(v, typ: str):
    if isinstance(v, bytes):
        v = v.decode("utf-8", errors="replace")
    if typ != "text" and _blank(v):
        return None
    return v


def load(pg: psycopg.Connection, db_id: str) -> None:
    src = sqlite3.connect(ROOT / "data/raw/spider/database" / db_id / f"{db_id}.sqlite")
    src.text_factory = lambda b: b.decode("utf-8", errors="replace")
    schema = sql.Identifier(db_id)
    pg.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema))
    pg.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    tables = [r[0] for r in src.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    keys = []
    for t in tables:
        info = src.execute(f'PRAGMA table_info("{t}")').fetchall()  # cid, name, type, notnull, default, pk
        cols = [c[1] for c in info]
        rows = src.execute(f'SELECT * FROM "{t}"').fetchall()
        types = [pg_type([r[i] for r in rows]) for i in range(len(cols))]
        tid = sql.Identifier(db_id, t.lower())
        pg.execute(sql.SQL("CREATE TABLE {} ({})").format(tid, sql.SQL(", ").join(
            sql.SQL("{} {}").format(sql.Identifier(c.lower()), sql.SQL(ty)) for c, ty in zip(cols, types))))
        # Postgres folds unquoted names to lower case. Keep the original spelling as a comment so the
        # prompt can show the names exactly as the model saw them in training.
        pg.execute(sql.SQL("COMMENT ON TABLE {} IS {}").format(tid, sql.Literal(t)))
        for c in cols:
            pg.execute(sql.SQL("COMMENT ON COLUMN {}.{} IS {}").format(tid, sql.Identifier(c.lower()), sql.Literal(c)))
        with pg.cursor().copy(sql.SQL("COPY {} FROM STDIN").format(tid)) as cp:
            for r in rows:
                cp.write_row([clean(v, ty) for v, ty in zip(r, types)])
        pk = [c[1].lower() for c in sorted(info, key=lambda c: c[5]) if c[5]]
        fks = src.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()  # id, seq, table, from, to, ...
        keys.append((t.lower(), pk, [(f[3].lower(), f[2].lower(), (f[4] or "").lower()) for f in fks]))
        print(f"  {db_id}.{t.lower():18} {len(rows):6} rows")

    # Keys go on last. Where Spider's own data breaks a foreign key, it is added NOT VALID: the model
    # still sees the join path, and Postgres doesn't check the old rows.
    for t, pk, _ in keys:
        if pk:
            _try(pg, sql.SQL("ALTER TABLE {} ADD PRIMARY KEY ({})").format(
                sql.Identifier(db_id, t), sql.SQL(", ").join(map(sql.Identifier, pk))), f"{t} primary key")
    for t, _, fks in keys:
        for col, ref_t, ref_c in fks:
            if ref_c:
                stmt = sql.SQL("ALTER TABLE {} ADD FOREIGN KEY ({}) REFERENCES {} ({})").format(
                    sql.Identifier(db_id, t), sql.Identifier(col), sql.Identifier(db_id, ref_t), sql.Identifier(ref_c))
                if not _try(pg, stmt, None):
                    _try(pg, stmt + sql.SQL(" NOT VALID"), f"{t}.{col} -> {ref_t}.{ref_c}")


def _try(pg: psycopg.Connection, stmt, what: str | None) -> bool:
    try:
        with pg.transaction():
            pg.execute(stmt)
        return True
    except psycopg.Error as exc:
        if what:
            print(f"  skipped {what}: {str(exc).splitlines()[0]}")
        return False


def main() -> None:
    with psycopg.connect(ADMIN_DSN, autocommit=True) as pg:
        for db_id in DEMO_DBS:
            load(pg, db_id)
        pg.execute("""DO $$ BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'asksql_reader') THEN
              CREATE ROLE asksql_reader LOGIN PASSWORD 'asksql_reader';
            END IF; END $$""")
        pg.execute("ALTER ROLE asksql_reader SET default_transaction_read_only = on")
        for db_id in DEMO_DBS:
            s = sql.Identifier(db_id)
            pg.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO asksql_reader").format(s))
            pg.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO asksql_reader").format(s))
    print("done")


if __name__ == "__main__":
    main()
