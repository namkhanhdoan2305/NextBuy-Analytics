"""Eclat: frequent itemset mining on the vertical layout (item -> ids of the orders holding it).

Usage (from the repository root, after src.data.preprocess):
    python -m src.algorithms.eclat --level aisle --min-support 0.01
    python -m src.algorithms.eclat --level product --split bench_100000 --min-support 0.001 --max-len 3

How it works (Zaki, 2000):
    1. Scan the baskets once and keep, for every frequent item, its TID-list: the sorted ids of the
       orders that contain it. The support of an item is the length of its TID-list.
    2. Depth-first search over equivalence classes. Every itemset P has a class of extensions
       P + {x}; the TID-list of P + {x, y} is the intersection of the TID-lists of P + {x} and
       P + {y}. No further scan of the data is needed, and an extension whose intersection is
       shorter than min_count is dropped together with all of its supersets (anti-monotonicity).
    3. Inside each class, members are visited from the least to the most frequent, which keeps
       the intersected lists short.
    4. Pairs are the costly level: with k frequent items there are k(k-1)/2 candidate pairs.
       Before intersecting, the co-occurrence counts of item x with every later item are read
       in one pass over the baskets that hold x, so only frequent pairs get a TID-list.

Two TID-list representations, same results:
    tidset  sorted int32 arrays. An intersection marks the ids of one list in a reusable boolean
            mask and keeps the ids of the other list that hit the mask: linear, no sort.
            Best for sparse data (product level, low supports).
    bitset  one Python int per list, bit t set if order t holds the itemset. An intersection is a
            single `&`, support is `int.bit_count()`. Best for dense data (aisle level), but
            each list costs N/8 bytes whatever its support.
    auto    bitset when frequent items are dense enough and all bitsets fit in BITSET_MEMORY.

Input is the cache format of src.data.preprocess: list[list[int]], one inner list per order.
An item repeated inside a basket is counted once. Output is a list of (itemset, count) with the
itemset as a sorted tuple, the same content as pyfim's `eclat(..., report="a")`.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from collections import Counter
from itertools import chain
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

Itemset = tuple[int, ...]

REPRESENTATIONS = ("auto", "tidset", "bitset")
BITSET_MEMORY = 512 * 2**20  # bytes for the bitsets of all frequent single items
BITSET_MIN_DENSITY = 0.01  # mean support of the frequent items above which bitsets pay off


# --- Thresholds and vertical layout -----------------------------------------------------------


def min_count_for(min_support: float, n_transactions: int) -> int:
    """Smallest count that reaches `min_support` (a fraction of `n_transactions`).

    The tolerance stops 0.07 * 100 = 7.000000000000001 from turning into a threshold of 8.
    """
    if not 0 < min_support <= 1:
        raise ValueError(f"min_support must be in (0, 1], got {min_support}")
    return max(1, math.ceil(min_support * n_transactions - 1e-9))


def vertical_layout(
    baskets: Sequence[Iterable[int]], min_count: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return (items, tid_lists) for the items present in at least `min_count` baskets.

    tid_lists[k] holds the sorted, distinct basket indices that contain items[k].
    """
    sizes = np.fromiter(map(len, baskets), dtype=np.int64, count=len(baskets))
    total = int(sizes.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), []
    items = np.fromiter(chain.from_iterable(baskets), dtype=np.int64, count=total)
    tids = np.repeat(np.arange(len(baskets), dtype=np.int32), sizes)

    order = np.lexsort((tids, items))  # by item, then by basket
    items, tids = items[order], tids[order]
    distinct = np.ones(total, dtype=bool)  # drop an item repeated inside one basket
    distinct[1:] = (items[1:] != items[:-1]) | (tids[1:] != tids[:-1])
    items, tids = items[distinct], tids[distinct]

    starts = np.flatnonzero(np.r_[True, items[1:] != items[:-1]])
    ends = np.r_[starts[1:], len(items)]
    keep = (ends - starts) >= min_count
    return items[starts[keep]], [tids[s:e] for s, e in zip(starts[keep], ends[keep])]


def choose_representation(tid_lists: list[np.ndarray], n_transactions: int) -> str:
    """Pick tidset or bitset from the size and density of the frequent single items."""
    if not tid_lists:
        return "tidset"
    bitset_bytes = len(tid_lists) * ((n_transactions + 7) // 8)
    density = sum(map(len, tid_lists)) / (len(tid_lists) * n_transactions)
    return "bitset" if bitset_bytes <= BITSET_MEMORY and density >= BITSET_MIN_DENSITY else "tidset"


def to_bitsets(tid_lists: list[np.ndarray], n_transactions: int) -> list[int]:
    """Turn each TID-list into a Python int with bit t set for every id t in the list."""
    mask = np.zeros(n_transactions, dtype=bool)
    bitsets = []
    for tids in tid_lists:
        mask[tids] = True
        bitsets.append(int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little"))
        mask[tids] = False
    return bitsets


# --- Depth-first search over equivalence classes ----------------------------------------------


class _PairCounter:
    """Co-occurrence counts of one frequent item with all others, from a horizontal index.

    Items are referred to by rank (position in the search order of the first level).
    """

    def __init__(self, tid_lists: list[np.ndarray], n_transactions: int):
        ranks = np.repeat(np.arange(len(tid_lists), dtype=np.int32), [len(t) for t in tid_lists])
        tids = np.concatenate(tid_lists) if tid_lists else np.empty(0, dtype=np.int32)
        order = np.argsort(tids, kind="stable")
        self.ranks = ranks[order]  # items of basket t: ranks[indptr[t]:indptr[t + 1]]
        self.indptr = np.r_[0, np.cumsum(np.bincount(tids, minlength=n_transactions))]
        self.k = len(tid_lists)

    def counts(self, tids: np.ndarray) -> np.ndarray:
        """Number of baskets in `tids` that hold each rank."""
        starts, ends = self.indptr[tids], self.indptr[tids + 1]
        lengths = ends - starts
        offsets = np.repeat(starts - np.r_[0, np.cumsum(lengths)[:-1]], lengths)
        return np.bincount(self.ranks[offsets + np.arange(int(lengths.sum()))], minlength=self.k)


class _Search:
    """Holds what the recursion shares: threshold, limits, output and counters."""

    def __init__(
        self,
        min_count: int,
        max_len: int | None,
        n_transactions: int,
        bitset: bool,
        pairs: _PairCounter | None = None,
    ):
        self.min_count = min_count
        self.max_len = max_len
        self.bitset = bitset
        self.mask = None if bitset else np.zeros(n_transactions, dtype=bool)
        self.pairs = pairs
        self.found: list[tuple[Itemset, int]] = []
        self.intersections = 0

    def extend(self, tids, others: list[tuple[int, object, int]]) -> list[tuple[int, object, int]]:
        """Intersect `tids` with each member of `others`; keep the frequent results."""
        self.intersections += len(others)
        frequent = []
        if self.bitset:
            for item, other, _ in others:
                both = tids & other
                count = both.bit_count()
                if count >= self.min_count:
                    frequent.append((item, both, count))
        else:
            mask = self.mask
            mask[tids] = True
            for item, other, _ in others:
                both = other[mask[other]]
                if len(both) >= self.min_count:
                    frequent.append((item, both, len(both)))
            mask[tids] = False
        return frequent

    def run(
        self,
        prefix: Itemset,
        members: list[tuple[int, object, int]],
        tid_lists: list[np.ndarray] | None = None,
    ) -> None:
        """Report every member of the class of `prefix`, then search its own class.

        At the first level, `tid_lists` (in the order of `members`) feeds the pair counter.
        """
        if tid_lists is None:
            members.sort(key=lambda m: (m[2], m[0]))  # least frequent first
        for i, (item, tids, count) in enumerate(members):
            itemset = prefix + (item,)
            self.found.append((tuple(sorted(itemset)), count))
            if self.max_len is not None and len(itemset) >= self.max_len:
                continue
            if tid_lists is not None and self.pairs is not None:
                later = np.flatnonzero(self.pairs.counts(tid_lists[i])[i + 1 :] >= self.min_count)
                children = self.extend(tids, [members[i + 1 + j] for j in later.tolist()])
            else:
                children = self.extend(tids, members[i + 1 :])
            if children:
                self.run(itemset, children)


def eclat(
    baskets: Sequence[Iterable[int]],
    min_support: float | None = None,
    *,
    min_count: int | None = None,
    max_len: int | None = None,
    representation: str = "auto",
    stats: dict | None = None,
) -> list[tuple[Itemset, int]]:
    """Mine every itemset contained in at least the threshold number of baskets.

    Give exactly one threshold: `min_support` as a fraction of the baskets, or `min_count` as an
    absolute number of baskets. `max_len` caps the itemset size. Pass a dict as `stats` to get
    the representation used, the counts and the runtime of each phase.

    Returns (itemset, count) pairs, itemsets as sorted tuples, ordered by count (descending),
    then size, then items.
    """
    if (min_support is None) == (min_count is None):
        raise ValueError("give exactly one of min_support and min_count")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {REPRESENTATIONS}, got {representation!r}")
    if max_len is not None and max_len < 1:
        raise ValueError(f"max_len must be at least 1, got {max_len}")
    n = len(baskets)
    if min_count is None:
        min_count = min_count_for(min_support, n) if n else 1
    elif min_count < 1:
        raise ValueError(f"min_count must be at least 1, got {min_count}")

    start = time.perf_counter()
    items, tid_lists = vertical_layout(baskets, min_count)
    order = sorted(range(len(items)), key=lambda k: (len(tid_lists[k]), int(items[k])))
    items, tid_lists = [int(items[k]) for k in order], [tid_lists[k] for k in order]
    if representation == "auto":
        representation = choose_representation(tid_lists, n)
    lists: list = to_bitsets(tid_lists, n) if representation == "bitset" else tid_lists
    pairs = _PairCounter(tid_lists, n) if max_len != 1 and len(items) > 1 else None
    built = time.perf_counter()

    search = _Search(min_count, max_len, n, representation == "bitset", pairs)
    members = [(i, t, len(tl)) for i, t, tl in zip(items, lists, tid_lists)]
    search.run((), members, tid_lists)
    found = sorted(search.found, key=lambda r: (-r[1], len(r[0]), r[0]))
    done = time.perf_counter()

    if stats is not None:
        stats.update(
            transactions=n,
            min_count=min_count,
            representation=representation,
            frequent_items=len(tid_lists),
            tid_list_entries=int(sum(map(len, tid_lists))),
            intersections=search.intersections,
            itemsets=len(found),
            itemsets_by_size=dict(sorted(Counter(len(s) for s, _ in found).items())),
            seconds_layout=built - start,
            seconds_search=done - built,
            seconds_total=done - start,
        )
    return found


# --- Command line -----------------------------------------------------------------------------


def write_csv(
    found: list[tuple[Itemset, int]], n: int, names: dict[int, str] | None, path: Path
) -> None:
    """Write one row per itemset: size, count, support, ids and names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "count", "support", "items", "names"])
        for itemset, count in found:
            labels = " | ".join(str(names.get(i, i)) for i in itemset) if names else ""
            writer.writerow([len(itemset), count, count / n, " ".join(map(str, itemset)), labels])


def main() -> None:
    from src.data.preprocess import KAGGLE_OUTPUT, REPO_ROOT, load_baskets

    parser = argparse.ArgumentParser(description="Mine frequent itemsets with Eclat.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--level", choices=("aisle", "product"), default="aisle")
    parser.add_argument("--split", default="mine", help="mine, valid, test or bench_<n>")
    threshold = parser.add_mutually_exclusive_group()
    threshold.add_argument("--min-support", type=float, help="fraction of orders (default 0.01)")
    threshold.add_argument("--min-count", type=int, help="absolute number of orders")
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="auto")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "eclat")
    parser.add_argument("--top", type=int, default=15, help="itemsets of size 2+ to print")
    args = parser.parse_args()
    if args.min_support is None and args.min_count is None:
        args.min_support = 0.01

    baskets = load_baskets(args.cache / f"{args.level}_{args.split}.pkl")
    names_file = args.cache / "names.pkl"
    names = load_baskets(names_file)[args.level] if names_file.is_file() else None

    stats: dict = {}
    found = eclat(
        baskets,
        args.min_support,
        min_count=args.min_count,
        max_len=args.max_len,
        representation=args.representation,
        stats=stats,
    )
    for key, value in stats.items():
        print(f"{key:>18}: {value:.3f}" if isinstance(value, float) else f"{key:>18}: {value}")

    label = f"s{args.min_support:g}" if args.min_support is not None else f"c{args.min_count}"
    path = args.output / f"{args.level}_{args.split}_{label}.csv"
    write_csv(found, len(baskets), names, path)
    print(f"written to {path}")

    for itemset, count in [r for r in found if len(r[0]) >= 2][: args.top]:
        labels = ", ".join(str(names.get(i, i)) for i in itemset) if names else itemset
        print(f"{count / len(baskets):8.3%}  {labels}")


if __name__ == "__main__":
    main()
