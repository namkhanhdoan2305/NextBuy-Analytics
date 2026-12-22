"""FP-Growth (Han, Pei & Yin, 2000): frequent itemsets without candidate generation.

Usage (from the repository root, after src.data.preprocess):
    python -m src.algorithms.fpgrowth --baskets <cache>/aisle_bench_20000.pkl --min-support 0.01

As a library:
    from src.algorithms.fpgrowth import fpgrowth
    itemsets = fpgrowth(baskets, min_support=0.01)   # {frozenset({24, 83}): 5321, ...}
    support = itemsets[frozenset({24, 83})] / len(baskets)

Steps:
    1. Count every item, keep those with count >= min_count, and rank them by count, highest
       first (ties broken by id, as in src.visualization.eda).
    2. Insert each basket into a prefix tree, items in rank order, so baskets that share
       frequent items share nodes. Identical baskets are merged first and inserted once with
       a weight, which matters at aisle level, where many baskets repeat.
    3. For each item, collect the paths from the root to its nodes (its conditional pattern
       base), build a tree from them, and recurse with the item added to the suffix.
       A tree that is a single path yields every subset of it directly.

The result maps each frequent itemset to its absolute count. Divide by len(baskets) for the
relative support. Every subset of a returned itemset is also returned, so rule generation can
look up the support of any antecedent.
"""

import argparse
import math
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

Itemsets = dict[frozenset[int], int]
Weighted = list[tuple[tuple[int, ...], int]]


class _Node:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item: int | None, parent: "_Node | None") -> None:
        self.item = item
        self.count = 0
        self.parent = parent
        self.children: dict[int, _Node] = {}


def min_count(min_support: float, n: int) -> int:
    """Smallest count that reaches `min_support` among `n` baskets (at least 1)."""
    if not 0 < min_support <= 1:
        raise ValueError(f"min_support must be in (0, 1], got {min_support}")
    # The tolerance stops 0.07 * 100 = 7.000000000000001 from excluding a count of 7.
    return max(1, math.ceil(min_support * n - 1e-9))


def _build_tree(weighted: Weighted, threshold: int) -> tuple[_Node, dict[int, int], dict[int, list[_Node]]]:
    """Return (root, support of each frequent item, nodes of each item).

    `support` and `nodes` list items from most to least frequent.
    """
    counts: Counter[int] = Counter()
    for items, weight in weighted:
        for item in items:
            counts[item] += weight
    ranked = sorted((i for i, c in counts.items() if c >= threshold), key=lambda i: (-counts[i], i))
    rank = {item: r for r, item in enumerate(ranked)}
    support = {item: counts[item] for item in ranked}
    nodes: dict[int, list[_Node]] = {item: [] for item in ranked}

    root = _Node(None, None)
    for items, weight in weighted:
        node = root
        for item in sorted((i for i in items if i in rank), key=rank.__getitem__):
            child = node.children.get(item)
            if child is None:
                child = node.children[item] = _Node(item, node)
                nodes[item].append(child)
            child.count += weight
            node = child
    return root, support, nodes


def _single_path(root: _Node) -> list[_Node] | None:
    """Return the tree's nodes top to bottom if it has no branches, else None."""
    path = []
    node = root
    while node.children:
        if len(node.children) > 1:
            return None
        node = next(iter(node.children.values()))
        path.append(node)
    return path


def _mine(weighted: Weighted, threshold: int, suffix: tuple[int, ...], room: int | None, out: Itemsets) -> None:
    """Add to `out` every frequent itemset made of `suffix` plus up to `room` items (None: no limit)."""
    root, support, nodes = _build_tree(weighted, threshold)

    path = _single_path(root)
    if path is not None:
        # Counts never grow down a path, so a subset's count is that of its deepest node.
        longest = len(path) if room is None else min(room, len(path))
        for size in range(1, longest + 1):
            for chosen in combinations(range(len(path)), size):
                itemset = frozenset(suffix + tuple(path[i].item for i in chosen))
                out[itemset] = path[chosen[-1]].count
        return

    for item, count in support.items():
        itemset = suffix + (item,)
        out[frozenset(itemset)] = count
        if room == 1:
            continue
        # The path above each node of `item` holds only items ranked before it, so each
        # itemset is reached from exactly one ordering and never counted twice.
        base: Weighted = []
        for node in nodes[item]:
            prefix = []
            parent = node.parent
            while parent.item is not None:
                prefix.append(parent.item)
                parent = parent.parent
            if prefix:
                base.append((tuple(prefix), node.count))
        if base:
            _mine(base, threshold, itemset, None if room is None else room - 1, out)


def fpgrowth(baskets: list[list[int]], min_support: float, max_len: int | None = None) -> Itemsets:
    """Return {itemset: count} for every itemset in at least `min_support` of `baskets`.

    baskets      one list of item ids per order; repeated ids within a basket count once
    min_support  share of baskets, in (0, 1]; the count threshold is min_count(min_support, n)
    max_len      largest itemset size to return (None: no limit)
    """
    if max_len is not None and max_len < 1:
        raise ValueError(f"max_len must be at least 1, got {max_len}")
    threshold = min_count(min_support, len(baskets))
    merged = Counter(tuple(sorted(set(basket))) for basket in baskets)
    out: Itemsets = {}
    _mine(list(merged.items()), threshold, (), max_len, out)
    return out


def main() -> None:
    from src.data.preprocess import load_baskets

    parser = argparse.ArgumentParser(description="Mine frequent itemsets with FP-Growth.")
    parser.add_argument("--baskets", type=Path, required=True, help="a cached basket .pkl file")
    parser.add_argument("--min-support", type=float, required=True, help="share of baskets, e.g. 0.01")
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--top", type=int, default=20, help="itemsets of size 2+ to print")
    args = parser.parse_args()

    baskets = load_baskets(args.baskets)
    start = time.perf_counter()
    itemsets = fpgrowth(baskets, args.min_support, args.max_len)
    elapsed = time.perf_counter() - start

    n = len(baskets)
    sizes = Counter(map(len, itemsets))
    print(f"{n:,} baskets, min_support {args.min_support} (count >= {min_count(args.min_support, n):,})")
    print(f"{len(itemsets):,} frequent itemsets in {elapsed:.2f}s, by size: {dict(sorted(sizes.items()))}")
    larger = sorted((s for s in itemsets if len(s) > 1), key=lambda s: (-itemsets[s], sorted(s)))
    for itemset in larger[: args.top]:
        print(f"  {itemsets[itemset] / n:.4f}  {sorted(itemset)}")


if __name__ == "__main__":
    main()
