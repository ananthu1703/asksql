"""Demo server: ask a question in English, get the SQL and the rows from Postgres.

  docker compose up -d
  uv run uvicorn asksql.app:app --port 8020
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
import time
from decimal import Decimal
from pathlib import Path

import psycopg
import psycopg.errors
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import pg
from .model import DEFAULT_VARIANT, VARIANTS, generate_sql_as

STATIC = Path(__file__).parent / "static"
EXAMPLES = 3  # example values per text column in the prompt

DATABASES = {
    "world_1": {
        "title": "World",
        "about": "Countries, cities and the languages spoken in them.",
        "questions": [
            "Which country has the highest life expectancy?",
            "How many cities are there in Japan?",
            "Which languages are official in Canada?",
            "Which cities in France have more than 500000 people?",
            "What is the average life expectancy in each continent?",
        ],
        "compare": [
            "Which language is spoken by the largest number of countries?",
        ],
    },
    "car_1": {
        "title": "Cars",
        "about": "Car makers, models and specs from the 1970s and 80s.",
        "questions": [
            "How many car makers are there in each country? Show the country name.",
            "What is the average horsepower of cars with 8 cylinders?",
            "How many cars have more than 6 cylinders?",
        ],
        "compare": [],
    },
    "concert_singer": {
        "title": "Concerts",
        "about": "Singers, stadiums and the concerts held there.",
        "questions": [
            "Which stadium has the largest capacity?",
            "How many singers are from each country?",
            "Which singers performed in more than one concert?",
            "Show the names of concerts held in 2014 and their stadiums.",
        ],
        "compare": [
            "Which stadiums had concerts in both 2014 and 2015?",
            "List all singer names in concerts in year 2014.",
        ],
    },
}

_model_lock = threading.Lock()  # MLX generation isn't safe to run from two threads at once


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the model and answer one question up front, so the first real question is fast.
    with _model_lock:
        generate_sql_as(DEFAULT_VARIANT, pg.schema_text("concert_singer", EXAMPLES), ["How many singers are there?"])
    yield


app = FastAPI(title="AskSQL", lifespan=lifespan)


class Ask(BaseModel):
    db: str
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/databases")
def databases() -> list[dict]:
    return [{"id": k, **v, "schema": pg.schema_text(k)} for k, v in DATABASES.items()]


@app.post("/api/ask")
def ask(body: Ask) -> dict:
    if body.db not in DATABASES:
        raise HTTPException(404, "Unknown database")
    return _answer(body.db, body.question.strip(), DEFAULT_VARIANT)


@app.post("/api/compare")
def compare(body: Ask) -> list[dict]:
    """The same question through each training stage: base, fine-tuned, self-trained."""
    if body.db not in DATABASES:
        raise HTTPException(404, "Unknown database")
    return [{"variant": v, "label": label, **_answer(body.db, body.question.strip(), v)}
            for v, (label, _) in VARIANTS.items()]


def _answer(db: str, question: str, variant: str) -> dict:
    t0 = time.perf_counter()
    with _model_lock:
        sqlite_sql = generate_sql_as(variant, pg.schema_text(db, EXAMPLES), [question])[0]
    gen_ms = round((time.perf_counter() - t0) * 1000)
    out = {"sql": sqlite_sql, "postgres_sql": None, "columns": [], "rows": [], "truncated": False,
           "error": None, "generate_ms": gen_ms, "query_ms": None}
    if not sqlite_sql:
        out["error"] = "The model didn't return a query."
        return out
    try:
        out["postgres_sql"] = pg.translate(sqlite_sql, pg.names(db))
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"Couldn't translate the query to Postgres: {exc}"
        return out
    t1 = time.perf_counter()
    try:
        cols, rows = pg.run(db, out["postgres_sql"], max_rows=pg.MAX_ROWS + 1)
    except psycopg.Error as exc:
        out["error"] = str(exc).strip().splitlines()[0]
        if isinstance(exc, (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn)):
            title = DATABASES[db]["title"]
            out["error"] += f". The model used a name that isn't in the {title} database. Is the right database selected?"
        return out
    out["query_ms"] = round((time.perf_counter() - t1) * 1000)
    out["columns"] = cols
    out["truncated"] = len(rows) > pg.MAX_ROWS
    out["rows"] = [[_json_value(v) for v in r] for r in rows[:pg.MAX_ROWS]]
    return out


def _json_value(v):
    if v is None or isinstance(v, (int, float, str)):
        return v
    if isinstance(v, Decimal):  # avg() and friends
        return float(v)
    return str(v)


@app.get("/api/about")
def about() -> dict:
    return {"model": VARIANTS[DEFAULT_VARIANT][0], "adapter": VARIANTS[DEFAULT_VARIANT][1],
            "base": "Qwen2.5-Coder-1.5B-Instruct"}
