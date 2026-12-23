"""Apriori (Agrawal & Srikant, 1994): level-wise frequent itemsets with candidate pruning.

Supports both repository interfaces:
    - `apriori(baskets, min_support, max_len=None)` (relative support, used by huyhung)
    - `mine(baskets, min_count, work=None)` (absolute count + work counters, used by main)

Usage (from the repository root, after src.data.preprocess):
    python -m src.algorithms.apriori --baskets <cache>/aisle_bench_20000.pkl --min-support 0.01

As a library:
    from src.algorithms.apriori import apriori, mine
    itemsets = apriori(baskets, min_support=0.01)   # {frozenset({24, 83}): 5321, ...}
    itemsets = mine(baskets, min_count=200)
    support = itemsets[frozenset({24, 83})] / len(baskets)

Steps:
    1. Count every item and keep those with count >= min_count (L1).
    2. Reduce each basket to its sorted frequent items, drop baskets shorter than 2, and
       merge identical reduced baskets with their multiplicity (weight).
    3. Level k = 2: count all 2-combinations directly from the reduced weighted baskets,
       keeping those with count >= min_count (L2).
    4. Level k >= 3: join pairs in L(k-1) that share their first k-2 items, prune any
       candidate missing a (k-1)-subset in L(k-1) (downward closure), and count the
       surviving candidates with a prefix trie over baskets of length >= k.

The result maps each frequent itemset to its absolute count. Divide by len(baskets) for the
relative support. Every subset of a returned itemset is also returned, so rule generation can
look up the support of any antecedent.
"""

import argparse
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from src.algorithms import min_count

Itemsets = dict[frozenset[int], int]
Weighted = list[tuple[tuple[int, ...], int]]


def _generate_candidates(prev: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Generate sorted k-candidates from sorted frequent (k-1)-itemsets with pruning."""
    prev_set = set(prev)
    groups: dict[tuple[int, ...], list[int]] = {}
    for itemset in prev:
        groups.setdefault(itemset[:-1], []).append(itemset[-1])

    candidates: list[tuple[int, ...]] = []
    for prefix, tails in groups.items():
        if len(tails) < 2:
            continue
        prefix_len = len(prefix)
        for i in range(len(tails)):
            tail_i = tails[i]
            for j in range(i + 1, len(tails)):
                cand = (*prefix, tail_i, tails[j])
                # Omitting either of the last two elements gives a member of `prev_set`
                # by construction; only subsets omitting an element of `prefix` need checking.
                if all((cand[:m] + cand[m + 1 :]) in prev_set for m in range(prefix_len)):
                    candidates.append(cand)
    return candidates


join_and_prune = _generate_candidates


def _build_trie(
    candidates: list[tuple[int, ...]],
) -> tuple[dict[int, Any], list[tuple[tuple[int, ...], dict[int, int], int]]]:
    """Build a nested-dict prefix trie of depth k and return (root, leaf references)."""
    root: dict[int, Any] = {}
    leaves: list[tuple[tuple[int, ...], dict[int, int], int]] = []
    for cand in candidates:
        node: dict[int, Any] = root
        for item in cand[:-1]:
            child = node.get(item)
            if child is None:
                child = {}
                node[item] = child
            node = child
        last = cand[-1]
        node[last] = 0
        leaves.append((cand, node, last))
    return root, leaves


def _count_basket(
    node: dict[int, Any], items: tuple[int, ...], start: int, remaining: int, weight: int
) -> None:
    """Increment counts for every candidate in `node` that is a subset of `items[start:]`."""
    if remaining == 1:
        for i in range(start, len(items)):
            item = items[i]
            if item in node:
                node[item] += weight
        return

    stop = len(items) - remaining + 1
    for i in range(start, stop):
        child = node.get(items[i])
        if child is not None:
            _count_basket(child, items, i + 1, remaining - 1, weight)


def _mine_counts(
    baskets: list[list[int]],
    threshold: int,
    max_len: int | None = None,
    work: Counter | None = None,
) -> Itemsets:
    """Core Apriori loop taking an absolute count threshold and optional `work` counter."""
    if not baskets:
        return {}

    # L1: count distinct items per basket.
    counts: Counter[int] = Counter()
    for basket in baskets:
        counts.update(set(basket))
    if work is not None:
        work["candidates"] += len(counts)
        work["scans"] += 1
    frequent_items = {item for item, count in counts.items() if count >= threshold}
    out: Itemsets = {frozenset((item,)): counts[item] for item in frequent_items}
    if len(frequent_items) < 2 or max_len == 1:
        return out

    # L2: every pair of frequent 1-items is a candidate (none can be pruned).
    if work is not None:
        n_freq = len(frequent_items)
        work["candidates"] += n_freq * (n_freq - 1) // 2
        work["scans"] += 1

    # Reduce baskets to sorted frequent items and merge identical reduced baskets.
    merged: Counter[tuple[int, ...]] = Counter()
    for basket in baskets:
        filtered = tuple(sorted(frequent_items.intersection(basket)))
        if len(filtered) >= 2:
            merged[filtered] += 1
    if not merged:
        return out
    weighted: Weighted = list(merged.items())

    pair_counts: Counter[tuple[int, int]] = Counter()
    for items, weight in weighted:
        if weight == 1:
            pair_counts.update(combinations(items, 2))
        else:
            for pair in combinations(items, 2):
                pair_counts[pair] += weight
    prev: list[tuple[int, ...]] = []
    for pair, count in pair_counts.items():
        if count >= threshold:
            prev.append(pair)
            out[frozenset(pair)] = count
    prev.sort()

    # Lk for k >= 3: candidate generation + downward-closure pruning + trie counting.
    k = 3
    while prev and (max_len is None or k <= max_len):
        candidates = _generate_candidates(prev)
        if not candidates:
            break
        if work is not None:
            work["candidates"] += len(candidates)
            work["scans"] += 1
        weighted = [(items, weight) for items, weight in weighted if len(items) >= k]
        if not weighted:
            break
        trie, leaves = _build_trie(candidates)
        for items, weight in weighted:
            _count_basket(trie, items, 0, k, weight)
        next_prev: list[tuple[int, ...]] = []
        for cand, leaf_dict, last in leaves:
            count = leaf_dict[last]
            if count >= threshold:
                next_prev.append(cand)
                out[frozenset(cand)] = count
        prev = next_prev
        k += 1

    return out


def apriori(baskets: list[list[int]], min_support: float, max_len: int | None = None) -> Itemsets:
    """Return {itemset: count} for every itemset in at least `min_support` of `baskets`.

    baskets      one list of item ids per order; repeated ids within a basket count once
    min_support  share of baskets, in (0, 1]; the count threshold is min_count(min_support, n)
    max_len      largest itemset size to return (None: no limit)
    """
    if max_len is not None and max_len < 1:
        raise ValueError(f"max_len must be at least 1, got {max_len}")
    threshold = min_count(min_support, len(baskets))
    return _mine_counts(baskets, threshold, max_len=max_len, work=None)


def mine(baskets: list[list[int]], min_count: int, work: Counter | None = None) -> Itemsets:
    """Return {itemset: count}. `work` receives the number of candidates and of data scans.

    Matches the `origin/main` registry interface:
        apriori.mine(baskets, min_count, work) -> dict[frozenset[int], int]
    """
    if min_count < 1:
        raise ValueError(f"min_count must be at least 1, got {min_count}")
    return _mine_counts(baskets, min_count, max_len=None, work=work)


def main() -> None:
    from src.data.preprocess import load_baskets

    parser = argparse.ArgumentParser(description="Mine frequent itemsets with Apriori.")
    parser.add_argument("--baskets", type=Path, required=True, help="a cached basket .pkl file")
    parser.add_argument("--min-support", type=float, required=True, help="share of baskets, e.g. 0.01")
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--top", type=int, default=20, help="itemsets of size 2+ to print")
    args = parser.parse_args()

    baskets = load_baskets(args.baskets)
    start = time.perf_counter()
    itemsets = apriori(baskets, args.min_support, args.max_len)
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
