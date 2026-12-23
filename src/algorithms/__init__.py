"""Frequent itemset algorithms, all behind one interface so the experiments can swap them.

Each module src/algorithms/<name>.py defines a function of the same name:

    def <name>(baskets: list[list[int]], min_support: float, max_len: int | None = None)
            -> dict[frozenset[int], int]

It returns every itemset whose count reaches min_count(min_support, len(baskets)), mapped to
that count, including single items. Repeated ids within a basket count once. With max_len,
only itemsets of at most that size. All algorithms must return the same dict for the same
input: the benchmark checks this.
"""

import importlib
import importlib.util
import math
from typing import Callable

NAMES = ("apriori", "fpgrowth", "eclat")
Miner = Callable[..., dict[frozenset[int], int]]


def min_count(min_support: float, n: int) -> int:
    """Smallest count that reaches `min_support` among `n` baskets (at least 1)."""
    if not 0 < min_support <= 1:
        raise ValueError(f"min_support must be in (0, 1], got {min_support}")
    # The tolerance stops 0.07 * 100 = 7.000000000000001 from excluding a count of 7.
    return max(1, math.ceil(min_support * n - 1e-9))


def available() -> list[str]:
    """Names in NAMES whose module exists, in NAMES order."""
    return [name for name in NAMES if importlib.util.find_spec(f"{__name__}.{name}") is not None]


def load(name: str) -> Miner:
    """Return the miner called `name` (one of NAMES) or given as "package.module:function"."""
    if ":" in name:
        module, function = name.split(":", 1)
    elif name in NAMES:
        module, function = f"{__name__}.{name}", name
    else:
        raise ValueError(f"unknown algorithm {name!r}; expected one of {NAMES} or 'module:function'")
    return getattr(importlib.import_module(module), function)
