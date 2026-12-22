"""Helpers shared by the experiment scripts."""

import argparse
import csv
import tomllib
from pathlib import Path

from src.data.preprocess import KAGGLE_OUTPUT, REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments.toml"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "experiments"
LEVELS = ("aisle", "product")


def parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the --cache, --output and --config options every script takes."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT, help="output of src.data.preprocess")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return p


def load_config(path: Path, section: str) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))[section]


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write `rows` with the union of their keys as columns, in first-seen order."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


def label(items, names: dict[int, str]) -> str:
    """Readable form of an itemset, e.g. "fresh fruits + yogurt" (sorted by id, so stable)."""
    return " + ".join(names.get(i, str(i)) for i in sorted(items))
