import random
from collections import Counter
from itertools import combinations

import pytest

from src.algorithms.eclat import eclat, min_count_for, vertical_layout

REPRESENTATIONS = ("tidset", "bitset", "auto")


def brute_force(baskets, min_count, max_len=None):
    """Count every subset of every basket: slow, obviously correct."""
    counts = Counter()
    for basket in baskets:
        items = sorted(set(basket))
        for size in range(1, (max_len or len(items)) + 1):
            counts.update(combinations(items, size))
    return {itemset: c for itemset, c in counts.items() if c >= min_count}


def random_baskets(seed, n=300, n_items=12, max_size=7):
    rng = random.Random(seed)
    # Skewed item popularity, like real baskets; some baskets are empty.
    weights = [1 / (k + 1) for k in range(n_items)]
    return [
        rng.choices(range(1, n_items + 1), weights, k=rng.randint(0, max_size)) for _ in range(n)
    ]


@pytest.mark.parametrize("representation", REPRESENTATIONS)
@pytest.mark.parametrize("seed", range(5))
def test_matches_brute_force(seed, representation):
    baskets = random_baskets(seed)
    for min_count in (1, 5, 30):
        found = eclat(baskets, min_count=min_count, representation=representation)
        assert dict(found) == brute_force(baskets, min_count)
        assert len(found) == len(dict(found))  # each itemset reported once


@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_max_len(representation):
    baskets = random_baskets(7)
    found = eclat(baskets, min_count=3, max_len=2, representation=representation)
    assert dict(found) == brute_force(baskets, 3, max_len=2)


def test_small_example_and_order():
    baskets = [[1, 2, 3], [1, 2], [2, 3], [2], [1, 2, 3, 3]]
    stats = {}
    found = eclat(baskets, 0.4, stats=stats)  # min_count = 2
    assert found == [
        ((2,), 5),
        ((1,), 3),
        ((3,), 3),
        ((1, 2), 3),
        ((2, 3), 3),
        ((1, 3), 2),
        ((1, 2, 3), 2),
    ]
    assert stats["min_count"] == 2
    assert stats["itemsets_by_size"] == {1: 3, 2: 3, 3: 1}


def test_thresholds():
    assert min_count_for(0.07, 100) == 7  # 0.07 * 100 is 7.000000000000001 in floating point
    assert min_count_for(0.015, 100) == 2
    assert min_count_for(1e-9, 100) == 1
    with pytest.raises(ValueError):
        min_count_for(0, 100)
    with pytest.raises(ValueError):
        eclat([[1]], 0.5, min_count=1)
    with pytest.raises(ValueError):
        eclat([[1]])
    with pytest.raises(ValueError):
        eclat([[1]], min_count=1, representation="diffset")


def test_vertical_layout_drops_duplicates_and_rare_items():
    items, tid_lists = vertical_layout([[5, 3, 5], [3], [7, 3]], min_count=2)
    assert items.tolist() == [3]  # 5 sits twice in one basket: count 1
    assert [t.tolist() for t in tid_lists] == [[0, 1, 2]]
    items, tid_lists = vertical_layout([[5, 3, 5], [3], [7, 3]], min_count=1)
    assert items.tolist() == [3, 5, 7]
    assert [t.tolist() for t in tid_lists] == [[0, 1, 2], [0], [2]]


def test_empty_input():
    assert eclat([], min_count=1) == []
    assert eclat([[], []], 0.5) == []
    assert eclat([[1, 2]], min_count=2) == []


def test_agrees_with_pyfim():
    fim = pytest.importorskip("fim")
    baskets = random_baskets(11, n=500, n_items=20)
    expected = {tuple(sorted(s)): c for s, c in fim.eclat(baskets, supp=-4, report="a")}
    assert dict(eclat(baskets, min_count=4)) == expected
