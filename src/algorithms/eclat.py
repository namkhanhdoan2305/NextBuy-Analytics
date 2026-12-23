"""Eclat (Zaki et al., 1997): depth first, support is the size of a TID-list intersection."""

from collections import Counter

from src.algorithms.common import tid_lists


def mine(baskets: list[list[int]], min_count: int, work: Counter | None = None) -> dict:
    """Return {itemset: count}. `work` receives the total length of all TID-lists kept."""
    work = Counter() if work is None else work
    result = {}

    def extend(prefix: frozenset, members: list[tuple[int, set[int]]]) -> None:
        """Mine one equivalence class: every itemset made of `prefix` and some `members`."""
        for i, (item, tids) in enumerate(members):
            itemset = prefix | {item}
            result[itemset] = len(tids)
            children = []
            for other, other_tids in members[i + 1 :]:
                shared = tids & other_tids
                if len(shared) >= min_count:
                    work["list_entries"] += len(shared)
                    children.append((other, shared))
            if children:
                extend(itemset, children)

    items = tid_lists(baskets, min_count)
    work["list_entries"] += sum(len(tids) for _, tids in items)
    extend(frozenset(), items)
    return result
