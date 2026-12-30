"""Ask the running demo every example question and check the answers.

Start the demo first, then:
  uv run python scripts/check_demo.py
"""

from __future__ import annotations

import json
import sys
import urllib.request

URL = "http://127.0.0.1:8020"

# (database, question, expected answer). Each answer was checked with a hand-written query.
CHECKS = [
    ("world_1", "Which country has the highest life expectancy?", {"Andorra"}),
    ("world_1", "How many cities are there in Japan?", {248}),
    ("world_1", "Which languages are official in Canada?", {"English", "French"}),
    ("world_1", "Which cities in France have more than 500000 people?", {"Paris", "Marseille"}),
    ("world_1", "What is the average life expectancy in each continent?", 7),
    ("car_1", "How many car makers are there in each country? Show the country name.", 8),
    ("car_1", "What is the average horsepower of cars with 8 cylinders?", {158.45}),
    ("car_1", "How many cars have more than 6 cylinders?", {108}),
    ("car_1", "Which car maker has made the most car models?", {"General Motors"}),
    ("concert_singer", "Which stadium has the largest capacity?", {"Hampden Park"}),
    ("concert_singer", "How many singers are from each country?", 3),
    ("concert_singer", "Which singers performed in more than one concert?",
     {"Tribal King", "Justin Brown", "John Nizinik", "Timbaland"}),
    ("concert_singer", "Show the names of concerts held in 2014 and their stadiums.", 3),
    ("concert_singer", "Who is the oldest singer?", {"Joe Sharp"}),
]


def ask(db: str, question: str) -> dict:
    body = json.dumps({"db": db, "question": question}).encode()
    req = urllib.request.Request(f"{URL}/api/ask", body, {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def values(rows: list) -> set:
    """Answer values from the result, ignoring count columns next to names."""
    out = set()
    for row in rows:
        for v in row:
            out.add(round(v, 2) if isinstance(v, float) else v)
    return out


def main() -> int:
    try:
        with urllib.request.urlopen(f"{URL}/api/about", timeout=5) as r:
            print("Model:", json.load(r)["model"], "\n")
    except OSError:
        print("The demo isn't running. Start it first (see README).")
        return 1
    passed = 0
    for db, q, expected in CHECKS:
        r = ask(db, q)
        if r["error"]:
            ok, got = False, r["error"]
        elif isinstance(expected, int):
            ok, got = len(r["rows"]) == expected, f"{len(r['rows'])} rows"
        else:
            got = values(r["rows"])
            ok = expected <= got and len(r["rows"]) == len({next(iter(expected))} if len(expected) == 1 else expected)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  [{db}] {q}")
        if not ok:
            print(f"      expected {expected}, got {got}\n      SQL: {r['sql']}")
    print(f"\n{passed}/{len(CHECKS)} passed")
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
