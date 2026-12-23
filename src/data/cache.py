"""Cache location and loading. Kept free of polars: benchmark processes import this module."""

import pickle
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_OUTPUT = Path("/kaggle/working/cache")


def load_baskets(path: Path | str) -> list[list[int]]:
    """Load one cached basket file. Only open caches you created: pickle can run code."""
    with Path(path).open("rb") as f:
        return pickle.load(f)
