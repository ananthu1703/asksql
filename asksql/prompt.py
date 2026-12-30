"""The chat messages used for training, evaluation and the demo. One format everywhere."""

from __future__ import annotations

import re

SYSTEM = "You write SQLite queries. Answer with one SQL query and nothing else."


def user_message(schema: str, question: str) -> str:
    return f"Database schema:\n{schema}\n\nQuestion: {question}"


def messages(schema: str, question: str, sql: str | None = None,
             examples: list[tuple[str, str, str]] | None = None) -> list[dict]:
    """examples are (schema, question, sql) shots shown before the real question."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex_schema, ex_q, ex_sql in examples or []:
        msgs += [{"role": "user", "content": user_message(ex_schema, ex_q)},
                 {"role": "assistant", "content": ex_sql}]
    msgs.append({"role": "user", "content": user_message(schema, question)})
    if sql is not None:
        msgs.append({"role": "assistant", "content": sql})
    return msgs


_QUOTED = re.compile(r"('(?:[^']|'')*'|\"[^\"]*\")")


def normalize_sql(sql: str) -> str:
    """Collapse runs of whitespace, but never inside a quoted string value."""
    parts = _QUOTED.split(sql)
    out = "".join(p if i % 2 else re.sub(r"\s+", " ", p) for i, p in enumerate(parts))
    return out.strip().rstrip(";").strip()


def extract_sql(text: str) -> str:
    """Pull the query out of a model reply, which may wrap it in a code fence or add words."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    fence = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1)
    m = re.search(r"\b(WITH|SELECT)\b.*", text, flags=re.S | re.I)
    if m:
        text = m.group(0)
    return normalize_sql(text.split(";")[0])
