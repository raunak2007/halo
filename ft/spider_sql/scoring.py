"""Execution accuracy: the query a model wrote, pulled out of its reply the same way for every model, run against the
database and compared with the gold query's result rows (as a multiset, or in order when the gold query orders them)."""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ft.spider_sql.spider import connect_read_only

QUERY_TIMEOUT_SECONDS = 30.0

_FENCED = re.compile(r"```[a-zA-Z]*\s*\n?(.*?)```", re.DOTALL)
_QUERY_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)
_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def extract_sql(reply: str) -> str:
    """The query in ``reply``: the first fenced block if there is one, else the text from the first ``SELECT`` or
    ``WITH``; cut at the first semicolon. Empty when there is no query."""
    if fenced := _FENCED.search(reply):
        reply = fenced.group(1)
    start = _QUERY_START.search(reply)
    if start is None:
        return ""
    return reply[start.start() :].split(";", 1)[0].strip()


def execute(db_file: Path, sql: str, timeout: float = QUERY_TIMEOUT_SECONDS) -> list[tuple]:
    """``sql``'s result rows on the database; raises ``sqlite3.Error`` on a failing query and on one running past
    ``timeout`` seconds (interrupted)."""
    deadline = time.monotonic() + timeout
    with connect_read_only(db_file) as connection:
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        return connection.execute(sql).fetchall()


def results_match(gold: list[tuple], predicted: list[tuple], ordered: bool) -> bool:
    return gold == predicted if ordered else Counter(gold) == Counter(predicted)


@dataclass(frozen=True)
class Score:
    correct: bool
    predicted_sql: str
    error: str = ""


def score_reply(db_file: Path, gold_sql: str, reply: str, timeout: float = QUERY_TIMEOUT_SECONDS) -> Score:
    """Whether the query in ``reply`` returns the gold query's rows, each query cut off after ``timeout`` seconds. A
    reply with no query, a failing or timed-out query, and a gold query that fails all score as wrong, with the
    reason in ``error``."""
    predicted = extract_sql(reply)
    if not predicted:
        return Score(False, "", "no query in the reply")
    try:
        gold_rows = execute(db_file, gold_sql, timeout)
    except sqlite3.Error as error:
        return Score(False, predicted, f"gold query failed: {error}")
    try:
        predicted_rows = execute(db_file, predicted, timeout)
    except sqlite3.Error as error:
        return Score(False, predicted, f"query failed: {error}")
    except (OverflowError, ValueError) as error:  # sqlite3 raises these for some malformed queries and values
        return Score(False, predicted, f"query failed: {error}")
    return Score(results_match(gold_rows, predicted_rows, bool(_ORDER_BY.search(gold_sql))), predicted)
