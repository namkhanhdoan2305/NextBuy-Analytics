"""Closed and maximal itemsets by definition, computed from all frequent itemsets.

This checks pyfim's closed and maximal output. It is not a fast miner like CHARM or MAFIA.
"""


def closed(frequent: dict[frozenset, int]) -> dict[frozenset, int]:
    """Keep the itemsets that have no superset with the same count."""
    # Checking one extra item is enough: adding more items can only lower the count.
    absorbed = {
        itemset - {item}
        for itemset, count in frequent.items()
        for item in itemset
        if frequent.get(itemset - {item}) == count
    }
    return {itemset: count for itemset, count in frequent.items() if itemset not in absorbed}


def maximal(frequent: dict[frozenset, int]) -> dict[frozenset, int]:
    """Keep the itemsets that have no frequent superset."""
    covered = {itemset - {item} for itemset in frequent for item in itemset}
    return {itemset: count for itemset, count in frequent.items() if itemset not in covered}
