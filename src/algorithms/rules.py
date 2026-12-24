"""Association rules X -> Y from frequent itemsets, with one item in Y.

    support    = count(X and Y) / N
    confidence = count(X and Y) / count(X)
    lift       = confidence / support(Y)
    zhang      = (s(XY) - s(X)s(Y)) / max(s(XY)(1 - s(X)), s(X)(s(Y) - s(XY)))
"""

from typing import NamedTuple


class Rule(NamedTuple):
    antecedent: tuple  # sorted
    consequent: int
    count: int
    support: float
    confidence: float
    lift: float
    zhang: float


def make_rules(frequent: dict[frozenset, int], n: int, max_items: int = 3) -> list[Rule]:
    """Return every rule from the itemsets of 2 to `max_items` items. `n` is the number of baskets."""
    rules = []
    for itemset, count in frequent.items():
        if not 2 <= len(itemset) <= max_items:
            continue
        for consequent in itemset:
            left = itemset - {consequent}
            # Every subset of a frequent itemset is frequent, so both counts are known.
            sx, sy, sxy = frequent[left] / n, frequent[frozenset({consequent})] / n, count / n
            scale = max(sxy * (1 - sx), sx * (sy - sxy))
            rules.append(Rule(
                tuple(sorted(left)), consequent, count, sxy, count / frequent[left],
                count / frequent[left] / sy, (sxy - sx * sy) / scale if scale else 0.0,
            ))  # fmt: skip
    return rules
