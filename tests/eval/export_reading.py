"""Read the tables of an export, as the tests of the export code do.

``read_table`` and ``merge_jsonl`` are the recipe from the "Reading exports" section of
``scripts/eval/EVALUATION.md``. They show the usual way to read an export, not the only one.
"""

import json
from pathlib import Path

import pandas as pd


JSONL_TABLES = {"trials", "evaluations", "references"}


def read_table(export, table):
    if table in JSONL_TABLES:
        lines = Path(f"{export}/{table}.jsonl").read_text().splitlines()
        return pd.DataFrame([json.loads(line) for line in lines])
    return pd.read_csv(f"{export}/{table}.csv", dtype=str, keep_default_na=False, na_values=[""])


def merge_jsonl(exports, table):
    lines = {line for e in exports for line in Path(f"{e}/{table}.jsonl").read_text().splitlines()}
    return pd.DataFrame([json.loads(line) for line in sorted(lines)])
