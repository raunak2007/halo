"""Spider 1.0 examples and the chat turns one becomes: the database's schema read from its SQLite file, then the
question. Training rows and the eval build their prompts here, so both see the same text."""

from __future__ import annotations

import functools
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

SYSTEM_PROMPT = (
    "You write one SQLite query that answers the question over the database below. Reply with the query only."
)


@dataclass(frozen=True)
class Example:
    db_id: str
    question: str
    query: str


def load_examples(path: str | Path) -> list[Example]:
    """The examples of a Spider split file (``train_spider.json``, ``dev.json``) or a BIRD one: a list of objects with
    ``db_id``, ``question`` and the gold query as ``query`` (Spider) or ``SQL`` (BIRD)."""
    rows = json.loads(Path(path).read_text())
    return [Example(row["db_id"], row["question"], row["query"] if "query" in row else row["SQL"]) for row in rows]


def database_file(db_dir: str | Path, db_id: str) -> Path:
    """Spider's layout: ``<db_dir>/<db_id>/<db_id>.sqlite``."""
    return Path(db_dir) / db_id / f"{db_id}.sqlite"


def connect_read_only(db_file: Path) -> sqlite3.Connection:
    """A read-only connection whose text columns decode with replacement: some Spider databases hold bytes that are
    not UTF-8."""
    connection = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    return connection


@functools.cache
def schema_text(db_file: Path) -> str:
    """The database's ``CREATE TABLE`` statements, in creation order, as SQLite stored them."""
    with connect_read_only(db_file) as connection:
        statements = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL AND name != 'sqlite_sequence' "
            "ORDER BY rowid"
        ).fetchall()
    return ";\n".join(statement.strip() for (statement,) in statements) + ";"


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def user_turn(example: Example, db_dir: str | Path) -> str:
    """The schema, then the question: the user turn of a training row and of an eval prompt alike."""
    return f"Database schema:\n{schema_text(database_file(db_dir, example.db_id))}\n\nQuestion: {example.question}"


def schema_fingerprint(db_file: Path) -> frozenset[tuple[str, tuple[str, ...]]]:
    """Each table's lowercased name with its sorted column names: equal for two databases holding the same tables."""
    with connect_read_only(db_file) as connection:
        tables = [
            name
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name != 'sqlite_sequence'"
            )
        ]
        return frozenset(
            (
                table.lower(),
                tuple(sorted(row[1].lower() for row in connection.execute(f'PRAGMA table_info("{table}")'))),
            )
            for table in tables
        )


def prompt_messages(example: Example, db_dir: str | Path) -> list[dict[str, str]]:
    """The system and user turns for ``example``: the fixed instruction, then the schema and the question."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_turn(example, db_dir)}]
