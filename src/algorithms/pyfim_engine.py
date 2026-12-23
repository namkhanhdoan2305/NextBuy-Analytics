"""Borgelt's C implementations (pyfim) with locked settings, so runs are comparable.

pyfim_basic    extra optimisations off, closest to the published algorithms:
               mode x = no perfect extension pruning, l = no 16-items machine,
               t = do not store the baskets as a prefix tree (Apriori).
               algo e = plain TID-list intersection, d = diffsets.
pyfim_default  as a user would call it. Eclat then picks its own variant from the data, so it
               is not necessarily intersecting TID-lists; dEclat stays on diffsets.
pyfim_tids     Eclat only: algo i, a better written TID-list intersection. Compared with
               pyfim_basic it shows how much of Eclat's time is due to the implementation.

Modes l and x hardly change algo e and d, so the two dEclat configurations are nearly the same.
pyfim leaves out an item that is in every single basket, and the itemsets that only differ by it.
No product or aisle is that common, but tiny test data can be.
"""

from collections import Counter

SETTINGS = {
    "pyfim_basic": {
        "apriori": {"algo": "b", "mode": "xt"},
        "fpgrowth": {"algo": "s", "mode": "lx"},
        "eclat": {"algo": "e", "mode": "lx"},
        "declat": {"algo": "d", "mode": "lx"},
    },
    "pyfim_default": {"apriori": {}, "fpgrowth": {}, "eclat": {}, "declat": {"algo": "d"}},
    "pyfim_tids": {"eclat": {"algo": "i", "mode": "lx"}},
}
TARGETS = {"all": "s", "closed": "c", "maximal": "m"}


def _call(name: str, engine: str, baskets, min_count: int, target: str, report: str):
    import fim  # here, so the plain Python algorithms work without pyfim

    function = {"apriori": fim.apriori, "fpgrowth": fim.fpgrowth}.get(name, fim.eclat)
    # A negative supp is an absolute count.
    return function(
        baskets, target=TARGETS[target], supp=-min_count, report=report, **SETTINGS[engine][name]
    )


def mine(name: str, engine: str, baskets, min_count: int, target: str = "all") -> dict:
    """Return {itemset: count}."""
    found = _call(name, engine, baskets, min_count, target, "a")
    return {frozenset(items): count for items, count in found}


def mine_spectrum(name: str, engine: str, baskets, min_count: int, target: str = "all") -> Counter:
    """Return {(itemset size, count): number of itemsets} without building the itemsets."""
    found = _call(name, engine, baskets, min_count, target, "#")
    return Counter({key: int(number) for key, number in dict(found).items()})
