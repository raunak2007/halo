#!/usr/bin/env python
"""Build the Spider data (ft-mistral, ft-nemotron, ft-meta, ft-inkling): the SFT rows (Spider train with every row
overlapping Spider dev dropped) and the eval set (Spider dev), each prompt row
``{id, db_id, nl_question, question, answer}`` with ``question`` the whole user turn (schema, then question) and
``answer`` the gold SQL. The SQLite databases land under ``<out>/spider/database``.

    python -m ft.spider_sql.prep --out /ft/data/spider_sql [--spider-zip spider.zip]
"""

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from ft.dedupe import dedupe
from ft.spider_sql.spider import (
    Example,
    database_file,
    load_examples,
    normalize_whitespace,
    prompt_messages,
    schema_fingerprint,
    user_turn,
)

SPIDER_DRIVE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"  # the "Spider Dataset" link on yale-lily.github.io/spider
_DRIVE_URL = f"https://drive.usercontent.google.com/download?id={SPIDER_DRIVE_ID}&export=download&confirm=t"
DEDUPE_FIELDS = ["nl_question", "answer"]


def fetch_spider(out: Path, spider_zip: Path | None) -> Path:
    """Unpack Spider's ``train_spider.json``, ``dev.json`` and ``database/`` into ``<out>/spider`` (downloaded from the
    official Drive link unless ``spider_zip`` is given) and print the zip's sha256; returns that directory."""
    target = out / "spider"
    if (target / "dev.json").exists():
        return target
    if spider_zip is None:
        spider_zip = out / "spider.zip"
        with urllib.request.urlopen(_DRIVE_URL, timeout=600) as response, spider_zip.open("wb") as fh:
            if "html" in response.headers.get("Content-Type", ""):
                raise RuntimeError(
                    f"Drive answered {_DRIVE_URL} with a web page, not the zip: download it by hand from "
                    "yale-lily.github.io/spider and pass --spider-zip"
                )
            shutil.copyfileobj(response, fh)
    print(f"SPIDER zip {spider_zip} sha256 {hashlib.sha256(spider_zip.read_bytes()).hexdigest()}", file=sys.stderr)
    unpacked = out / "spider_unpacked"
    with zipfile.ZipFile(spider_zip) as archive:
        archive.extractall(unpacked)
    root = next(unpacked.rglob("dev.json")).parent
    target.mkdir(parents=True)
    for name in ("train_spider.json", "dev.json", "database"):
        shutil.move(str(root / name), target / name)
    shutil.rmtree(unpacked)
    return target


def prompt_rows(examples: list[Example], db_dir: Path, prefix: str) -> list[dict]:
    return [
        {
            "id": f"{prefix}-{i}",
            "db_id": example.db_id,
            "nl_question": example.question,
            "question": user_turn(example, db_dir),
            "answer": normalize_whitespace(example.query),
        }
        for i, example in enumerate(examples)
    ]


def drop_shared_databases(train: list[dict], evals: list[dict], db_dir: Path) -> tuple[list[dict], list[dict]]:
    """The train rows on no eval database and on no database with an eval database's tables and columns, and the
    dropped rows with their reason."""
    eval_dbs = {row["db_id"] for row in evals}
    eval_fingerprints = {schema_fingerprint(database_file(db_dir, db_id)): db_id for db_id in eval_dbs}
    twins = {
        db_id: twin
        for db_id in {row["db_id"] for row in train} - eval_dbs
        if (twin := eval_fingerprints.get(schema_fingerprint(database_file(db_dir, db_id)))) is not None
    }
    kept, dropped = [], []
    for row in train:
        if row["db_id"] in eval_dbs:
            dropped.append({"id": row["id"], "db_id": row["db_id"], "reason": "database is in the eval set"})
        elif row["db_id"] in twins:
            reason = f"database has the tables and columns of eval database {twins[row['db_id']]}"
            dropped.append({"id": row["id"], "db_id": row["db_id"], "reason": reason})
        else:
            kept.append(row)
    return kept, dropped


def build(spider_dir: Path) -> tuple[list[dict], list[dict], dict]:
    """The kept train prompt rows, the Spider dev rows and the dedupe report."""
    db_dir = spider_dir / "database"
    train = prompt_rows(load_examples(spider_dir / "train_spider.json"), db_dir, "spider-train")
    dev = prompt_rows(load_examples(spider_dir / "dev.json"), db_dir, "spider-dev")
    train, database_drops = drop_shared_databases(train, dev, db_dir)
    kept, report = dedupe(train, DEDUPE_FIELDS, [("spider_dev", dev, DEDUPE_FIELDS)])
    report["database_drops"] = database_drops
    report["train_in"] += len(database_drops)
    return kept, dev, report


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--spider-zip", type=Path, default=None, help="a local copy of the Spider zip")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    spider_dir = fetch_spider(args.out, args.spider_zip)
    kept, dev, report = build(spider_dir)
    db_dir = spider_dir / "database"
    sft = [
        {
            "id": row["id"],
            "messages": [
                *prompt_messages(Example(row["db_id"], row["nl_question"], row["answer"]), db_dir),
                {"role": "assistant", "content": row["answer"]},
            ],
        }
        for row in kept
    ]
    _write(args.out / "train_prompts.jsonl", kept)
    _write(args.out / "sft.jsonl", sft)
    _write(args.out / "eval" / "spider_dev.jsonl", dev)
    (args.out / "dedupe_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    counts = {k: report[k] for k in ("train_in", "train_out", "dropped", "dropped_by_eval_set")}
    print("PREP " + json.dumps({**counts, "database_drops": len(report["database_drops"])}))


if __name__ == "__main__":
    main()
