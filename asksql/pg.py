"""Postgres side of the demo: schema text for the prompt, SQLite-to-Postgres translation, safe execution.

The model was trained on SQLite queries. For Postgres we translate its answer with sqlglot and run
it as a read-only role with a time limit, inside the schema of the chosen database.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import psycopg
from psycopg import sql as psql
import sqlglot
from sqlglot import exp

ADMIN_DSN = os.environ.get("ASKSQL_ADMIN_DSN", "postgresql://asksql:asksql@127.0.0.1:5544/asksql")
READER_DSN = os.environ.get("ASKSQL_READER_DSN", "postgresql://asksql_reader:asksql_reader@127.0.0.1:5544/asksql")
TIMEOUT_MS = 5000
MAX_ROWS = 200


def translate(sqlite_sql: str, names: set[str] = frozenset()) -> str:
    """SQLite query -> Postgres query.

    SQLite reads "JetBlue" as a string when no column has that name; Postgres always reads it as a
    column. So double-quoted names that aren't a known table or column become string values.
    SQLite's LIKE also ignores case, which in Postgres is ILIKE.
    """
    tree = sqlglot.parse_one(sqlite_sql, read="sqlite")
    for ident in list(tree.find_all(exp.Identifier)):
        if not ident.quoted:
            continue
        if ident.name.lower() in names:  # a real name in quotes: Postgres would match case exactly
            ident.set("this", ident.name.lower())
            ident.set("quoted", False)
        else:
            node = ident.parent if isinstance(ident.parent, exp.Column) and ident.parent.this is ident else ident
            node.replace(exp.Literal.string(ident.name))
    for like in list(tree.find_all(exp.Like)):
        like.replace(exp.ILike(this=like.this, expression=like.expression))
    return tree.sql(dialect="postgres")


@lru_cache(maxsize=32)
def names(schema: str) -> frozenset[str]:
    """Every table and column name in the schema, lower-cased."""
    with psycopg.connect(READER_DSN) as conn:
        rows = conn.execute("SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = %s",
                            (schema,)).fetchall()
    return frozenset(n.lower() for r in rows for n in r)


SQLITE_TYPES = {"bigint": "integer", "double precision": "real", "text": "text"}


@lru_cache(maxsize=32)
def schema_text(schema: str, examples: int = 0) -> str:
    """CREATE TABLE statements read from the Postgres catalog, written the way the training data
    wrote them: original name spelling in backticks, SQLite type names, tables in creation order.
    The model was trained on that layout, and a different layout cost accuracy in testing."""
    with psycopg.connect(READER_DSN) as conn:
        cols = conn.execute(
            """SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,
                      coalesce(obj_description(c.oid, 'pg_class'), c.relname), coalesce(col_description(c.oid, a.attnum), a.attname)
               FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
               JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
               WHERE n.nspname = %s AND c.relkind = 'r' ORDER BY c.oid, a.attnum""", (schema,)).fetchall()
        keys = conn.execute(
            """SELECT c.conrelid::regclass::text, c.contype,
                      ARRAY(SELECT attname FROM unnest(c.conkey) WITH ORDINALITY k(n, i)
                            JOIN pg_attribute ON attrelid = c.conrelid AND attnum = k.n ORDER BY k.i),
                      c.confrelid::regclass::text,
                      ARRAY(SELECT attname FROM unnest(c.confkey) WITH ORDINALITY k(n, i)
                            JOIN pg_attribute ON attrelid = c.confrelid AND attnum = k.n ORDER BY k.i)
               FROM pg_constraint c JOIN pg_namespace n ON n.oid = c.connamespace
               WHERE n.nspname = %s AND c.contype IN ('p', 'f') ORDER BY c.contype DESC, c.conname""",
            (schema,)).fetchall()
        samples = {}
        if examples:
            for table, col, typ, *_ in cols:
                if typ == "text":
                    vals = conn.execute(psql.SQL("SELECT {c} FROM {t} WHERE {c} <> '' GROUP BY {c} ORDER BY count(*) DESC, {c} LIMIT %s").format(
                        c=psql.Identifier(col), t=psql.Identifier(schema, table)), (examples,)).fetchall()
                    samples[(table, col)] = [v[0] for v in vals]
    orig: dict[str, str] = {}
    tables: dict[str, list[str]] = {}
    for table, col, typ, notnull, table_name, col_name in cols:
        orig[table], orig[col] = table_name, col_name
        line = f"`{col_name}` {SQLITE_TYPES.get(typ, typ)}" + (" NOT NULL" if notnull else "")
        if samples.get((table, col)):
            line += " -- e.g. " + ", ".join("'" + v.replace("'", "''")[:40] + "'" for v in samples[(table, col)])
        tables.setdefault(table, []).append(line)

    def q(names) -> str:
        return ",".join(f"`{orig.get(n, n)}`" for n in names)

    for rel, kind, cols_, ref, ref_cols in keys:
        table = rel.split(".")[-1].strip('"')
        if kind == "p":
            tables[table].append(f"PRIMARY KEY ({q(cols_)})")
        else:
            ref_t = ref.split(".")[-1].strip('"')
            tables[table].append(f"FOREIGN KEY ({q(cols_)}) REFERENCES `{orig.get(ref_t, ref_t)}` ({q(ref_cols)})")
    return "\n\n".join(f"CREATE TABLE `{orig[t]}` (\n  " + "\n  , ".join(lines) + "\n);" for t, lines in tables.items())


def run(schema: str, pg_sql: str, max_rows: int | None = MAX_ROWS) -> tuple[list[str], list[tuple]]:
    """Run as the read-only role. Raises psycopg errors for bad SQL or timeouts."""
    with psycopg.connect(READER_DSN, autocommit=False) as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute(f"SET LOCAL statement_timeout = {TIMEOUT_MS}")
        conn.execute(psql.SQL("SET LOCAL search_path = {}").format(psql.Identifier(schema)))
        cur = conn.execute(pg_sql)
        names = [d.name for d in cur.description or []]
        rows = cur.fetchmany(max_rows) if max_rows else cur.fetchall()
        conn.rollback()
    return names, rows
