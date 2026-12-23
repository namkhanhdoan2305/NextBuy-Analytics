"""First scan shared by the plain Python algorithms."""

from collections import Counter


def frequent_items(baskets: list[list[int]], min_count: int) -> dict[int, int]:
    """Return {item: number of baskets containing it} for the frequent items."""
    counts: Counter = Counter()
    for basket in baskets:
        counts.update(set(basket))
    return {item: count for item, count in counts.items() if count >= min_count}


def tid_lists(baskets: list[list[int]], min_count: int) -> list[tuple[int, set[int]]]:
    """Return [(item, ids of the baskets containing it)] for frequent items, rarest first."""
    frequent = frequent_items(baskets, min_count)
    tids: dict[int, set[int]] = {item: set() for item in frequent}
    for tid, basket in enumerate(baskets):
        for item in basket:
            if item in tids:
                tids[item].add(tid)
    return sorted(tids.items(), key=lambda entry: (len(entry[1]), entry[0]))
