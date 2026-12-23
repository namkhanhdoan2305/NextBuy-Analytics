import gc
import random
from collections import Counter
from itertools import combinations

import pytest

from src.algorithms import apriori, condensed, declat, eclat, fpgrowth, pyfim_engine
from src.algorithms.registry import ALGORITHMS, mine_spectrum, spectrum

# The worked example in docs/thuat-toan-luat-ket-hop.md, with A..E written as 1..5.
EXAMPLE = [[1, 2, 3], [1, 2], [1, 3, 4], [2, 3, 4], [1, 2, 3, 5]]
EXAMPLE_FREQUENT = {
    frozenset({1}): 4, frozenset({2}): 4, frozenset({3}): 4, frozenset({4}): 2,
    frozenset({1, 2}): 3, frozenset({1, 3}): 3, frozenset({2, 3}): 3, frozenset({3, 4}): 2,
    frozenset({1, 2, 3}): 2,
}  # fmt: skip
OWN = {"apriori": apriori, "fpgrowth": fpgrowth, "eclat": eclat, "declat": declat}


def brute_force(baskets, min_count):
    counts = Counter()
    for basket in baskets:
        items = sorted(set(basket))
        for k in range(1, len(items) + 1):
            counts.update(map(frozenset, combinations(items, k)))
    return {itemset: c for itemset, c in counts.items() if c >= min_count}


def random_baskets(seed, n=80, items=9):
    rng = random.Random(seed)
    # Skewed weights give common and rare items, and the baskets are not sorted.
    pool = [i for i in range(1, items + 1) for _ in range(items // i)]
    return [list(dict.fromkeys(rng.choices(pool, k=rng.randint(1, items)))) for _ in range(n)]


@pytest.mark.parametrize("name", OWN)
def test_own_algorithm_solves_the_worked_example(name):
    assert OWN[name].mine(EXAMPLE, 2) == EXAMPLE_FREQUENT


@pytest.mark.parametrize("name", OWN)
@pytest.mark.parametrize("min_count", [1, 3, 10, 40])
def test_own_algorithm_matches_brute_force(name, min_count):
    for seed in range(5):
        baskets = random_baskets(seed)
        assert OWN[name].mine(baskets, min_count) == brute_force(baskets, min_count)


@pytest.mark.parametrize("name", OWN)
def test_own_algorithm_counts_a_repeated_item_once(name):
    assert OWN[name].mine([[7, 7, 8], [7]], 1) == {
        frozenset({7}): 2, frozenset({8}): 1, frozenset({7, 8}): 1
    }


@pytest.mark.parametrize("name", OWN)
def test_own_algorithm_returns_nothing_when_nothing_is_frequent(name):
    assert OWN[name].mine(EXAMPLE, 5) == {}
    assert OWN[name].mine([], 1) == {}


PYFIM = [(name, engine) for engine, names in pyfim_engine.SETTINGS.items() for name in names]


@pytest.mark.parametrize(("name", "engine"), PYFIM)
def test_pyfim_finds_the_same_itemsets(name, engine):
    for seed in range(5):
        baskets = random_baskets(seed)
        assert pyfim_engine.mine(name, engine, baskets, 3) == brute_force(baskets, 3)


def test_basic_eclat_and_declat_use_different_fixed_variants():
    settings = pyfim_engine.SETTINGS["pyfim_basic"]
    assert settings["eclat"]["algo"] == "e"
    assert settings["declat"]["algo"] == "d"


def test_apriori_work_counts_candidates_after_pruning():
    work = Counter()
    apriori.mine(EXAMPLE, 2, work)
    # 5 single items, 6 pairs of the 4 frequent items, then ABC only.
    assert work == {"candidates": 12, "scans": 3}


def test_apriori_prunes_a_candidate_with_an_infrequent_subset():
    # 12, 13 and 23 are joinable into 123, but 23 is infrequent, so 123 must not be counted.
    work = Counter()
    apriori.mine([[1, 2], [1, 2], [1, 3], [1, 3], [2, 3]], 2, work)
    assert work["candidates"] == 3 + 3


def test_eclat_and_declat_work_count_stored_ids():
    eclat_work, declat_work = Counter(), Counter()
    eclat.mine(EXAMPLE, 2, eclat_work)
    declat.mine(EXAMPLE, 2, declat_work)
    # Both start from the lists of A, B, C, D: 4 + 4 + 4 + 2 ids. Items are taken rarest first.
    # Eclat keeps DC:2, then AB:3, AC:3, BC:3 and ABC:2.
    assert eclat_work == {"list_entries": 14 + 2 + 3 + 3 + 3 + 2}
    # Diffsets: DC loses none, AB, AC and BC lose one each, ABC loses one more.
    assert declat_work == {"list_entries": 14 + 0 + 1 + 1 + 1 + 1}


def test_fpgrowth_work_counts_nodes_of_every_tree():
    work = Counter()
    fpgrowth.mine(EXAMPLE, 2, work)
    # Main tree 8 nodes; conditional trees: D has {C}, C has {A-B, B}, B has {A}, CB has {A}.
    assert work == {"tree_nodes": 8 + 1 + 3 + 1 + 1, "trees": 5}


def test_fpgrowth_trees_are_freed_without_the_garbage_collector():
    # The benchmark turns the collector off while timing, so trees must not hold reference cycles.
    gc.collect()
    gc.disable()
    try:
        fpgrowth.mine(random_baskets(0), 3)
        alive = sum(isinstance(o, fpgrowth.Node) for o in gc.get_objects())
    finally:
        gc.enable()
    assert alive == 0


def test_closed_and_maximal_on_the_worked_example():
    closed = condensed.closed(EXAMPLE_FREQUENT)
    assert closed == {s: c for s, c in EXAMPLE_FREQUENT.items() if s != {4}}
    assert condensed.maximal(EXAMPLE_FREQUENT) == {frozenset({3, 4}): 2, frozenset({1, 2, 3}): 2}


@pytest.mark.parametrize("target", ["closed", "maximal"])
def test_pyfim_closed_and_maximal_match_the_definition(target):
    for seed in range(5):
        baskets = random_baskets(seed)
        expected = getattr(condensed, target)(brute_force(baskets, 3))
        assert pyfim_engine.mine("fpgrowth", "pyfim_default", baskets, 3, target) == expected
        found, _ = mine_spectrum("fpgrowth", "pyfim_default", baskets, 3, target)
        assert found == spectrum(expected)


@pytest.mark.parametrize(("name", "engine"), [*((a, "python") for a in ALGORITHMS), *PYFIM])
def test_mine_spectrum_counts_itemsets_by_size_and_support(name, engine):
    baskets = random_baskets(1)
    expected = Counter((len(s), c) for s, c in brute_force(baskets, 3).items())
    result, _ = mine_spectrum(name, engine, baskets, 3)
    assert result == expected
    assert spectrum(brute_force(baskets, 3)) == expected
    assert mine_spectrum(name, engine, baskets, len(baskets) + 1)[0] == {}


def test_mine_spectrum_rejects_unknown_names():
    with pytest.raises(ValueError, match="algorithm"):
        mine_spectrum("nope", "python", EXAMPLE, 2)
    with pytest.raises(ValueError, match="engine"):
        mine_spectrum("eclat", "nope", EXAMPLE, 2)
    with pytest.raises(ValueError, match="pyfim_tids"):
        mine_spectrum("apriori", "pyfim_tids", EXAMPLE, 2)
    with pytest.raises(ValueError, match="target"):
        mine_spectrum("eclat", "python", EXAMPLE, 2, target="closed")
