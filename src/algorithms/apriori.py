"""Apriori (Agrawal & Srikant, 1994): level by level, count candidates by scanning the baskets."""

from collections import Counter
from itertools import combinations

from src.algorithms.common import frequent_items


def join_and_prune(previous: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Build the k-item candidates from the sorted frequent (k-1)-itemsets."""
    known = set(previous)
    candidates = []
    for i, left in enumerate(previous):
        for right in previous[i + 1 :]:
            if left[:-1] != right[:-1]:
                break  # sorted input: no later itemset shares this prefix either
            candidate = (*left, right[-1])
            if all(subset in known for subset in combinations(candidate, len(left))):
                candidates.append(candidate)
    return candidates


def count_candidates(baskets: list[list[int]], candidates: list[tuple[int, ...]]) -> dict:
    """Scan the baskets once and return {candidate: count}, using a trie of the candidates."""
    k = len(candidates[0])
    trie: dict = {}
    for candidate in candidates:
        node = trie
        for item in candidate[:-1]:
            node = node.setdefault(item, {})
        node[candidate[-1]] = 0

    def visit(node: dict, basket: list[int], start: int, needed: int) -> None:
        for i in range(start, len(basket) - needed + 1):
            item = basket[i]
            if item in node:
                if needed == 1:
                    node[item] += 1
                else:
                    visit(node[item], basket, i + 1, needed - 1)

    for basket in baskets:
        visit(trie, basket, 0, k)

    counts = {}
    for candidate in candidates:
        node = trie
        for item in candidate[:-1]:
            node = node[item]
        counts[candidate] = node[candidate[-1]]
    return counts


def mine(baskets: list[list[int]], min_count: int, work: Counter | None = None) -> dict:
    """Return {itemset: count}. `work` receives the number of candidates and of data scans."""
    work = Counter() if work is None else work
    if not baskets:
        return {}
    singles = frequent_items(baskets, min_count)
    work["candidates"] += len({item for basket in baskets for item in basket})
    work["scans"] += 1
    result = {frozenset({item}): count for item, count in singles.items()}
    baskets = [sorted({item for item in basket if item in singles}) for basket in baskets]
    level = sorted((item,) for item in singles)
    while candidates := join_and_prune(level):
        work["candidates"] += len(candidates)
        work["scans"] += 1
        counts = count_candidates(baskets, candidates)
        level = [c for c in candidates if counts[c] >= min_count]  # stays sorted
        result.update((frozenset(c), counts[c]) for c in level)
    return result
