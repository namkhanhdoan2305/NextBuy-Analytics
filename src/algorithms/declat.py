"""dEclat (Zaki & Gouda, 2003): Eclat that stores the ids lost at each step (diffsets).

    d(PX)      = t(P) - t(X)
    d(PXY)     = d(PY) - d(PX)
    count(PXY) = count(PX) - |d(PXY)|
"""

from collections import Counter

from src.algorithms.common import tid_lists


def mine(baskets: list[list[int]], min_count: int, work: Counter | None = None) -> dict:
    """Return {itemset: count}. `work` receives the total length of all lists kept."""
    work = Counter() if work is None else work
    result = {}

    def keep(children: list, other: int, count: int, lost: set[int]) -> None:
        if count >= min_count:
            work["list_entries"] += len(lost)
            children.append((other, count, lost))

    def extend(prefix: frozenset, members: list[tuple[int, int, set[int]]]) -> None:
        for i, (item, count, lost) in enumerate(members):
            itemset = prefix | {item}
            result[itemset] = count
            children: list = []
            for other, _, other_lost in members[i + 1 :]:
                newly_lost = other_lost - lost
                keep(children, other, count - len(newly_lost), newly_lost)
            if children:
                extend(itemset, children)

    # Single items keep TID-lists; diffsets start with the pairs.
    items = tid_lists(baskets, min_count)
    work["list_entries"] += sum(len(tids) for _, tids in items)
    for i, (item, tids) in enumerate(items):
        result[frozenset({item})] = len(tids)
        children: list = []
        for other, other_tids in items[i + 1 :]:
            lost = tids - other_tids
            keep(children, other, len(tids) - len(lost), lost)
        if children:
            extend(frozenset({item}), children)
    return result
