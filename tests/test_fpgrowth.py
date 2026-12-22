import random
from collections import Counter
from itertools import combinations

import pytest

from src.algorithms.fpgrowth import fpgrowth, min_count


def brute_force(baskets, threshold, max_len=None):
    """Count every subset of every basket: slow, but obviously right."""
    counts = Counter()
    for basket in baskets:
        items = sorted(set(basket))
        for size in range(1, (max_len or len(items)) + 1):
            counts.update(frozenset(c) for c in combinations(items, size))
    return {s: c for s, c in counts.items() if c >= threshold}


def random_baskets(seed, n, n_items, max_size):
    rng = random.Random(seed)
    # Skewed item popularity, like real baskets, so the trees branch and share prefixes.
    weights = [1 / (i + 1) for i in range(n_items)]
    return [rng.choices(range(n_items), weights, k=rng.randint(0, max_size)) for _ in range(n)]


# Han, Pei & Kamber, "Data Mining: Concepts and Techniques", table 6.1 (I1..I5 -> 1..5).
TEXTBOOK = [[1, 2, 5], [2, 4], [2, 3], [1, 2, 4], [1, 3], [2, 3], [1, 3], [1, 2, 3, 5], [1, 2, 3]]


def test_textbook_example():
    result = fpgrowth(TEXTBOOK, min_support=2 / 9)
    assert result == brute_force(TEXTBOOK, 2)
    assert result[frozenset({1, 2, 5})] == 2
    assert result[frozenset({1, 2, 3})] == 2
    assert frozenset({3, 4}) not in result
    assert len(result) == 13


@pytest.mark.parametrize("seed", range(20))
def test_matches_brute_force(seed):
    baskets = random_baskets(seed, n=300, n_items=15, max_size=8)
    support = random.Random(seed).choice([0.01, 0.03, 0.05, 0.1])
    assert fpgrowth(baskets, support) == brute_force(baskets, min_count(support, len(baskets)))


@pytest.mark.parametrize("max_len", [1, 2, 3])
def test_max_len(max_len):
    baskets = random_baskets(7, n=300, n_items=12, max_size=8)
    result = fpgrowth(baskets, 0.02, max_len=max_len)
    assert result == brute_force(baskets, min_count(0.02, len(baskets)), max_len)
    assert max(map(len, result)) == max_len


def test_single_path_tree():
    # Every basket is a prefix of [1, 2, 3, 4]: the whole tree is one path.
    baskets = [[1, 2, 3, 4]] * 3 + [[1, 2, 3]] * 2 + [[1, 2]] + [[1]]
    assert fpgrowth(baskets, 1 / 7) == brute_force(baskets, 1)
    assert fpgrowth(baskets, 1 / 7, max_len=2) == brute_force(baskets, 1, max_len=2)


def test_duplicates_and_empty_baskets():
    baskets = [[1, 1, 2], [2, 1], [], [3]]
    assert fpgrowth(baskets, 0.5) == {frozenset({1}): 2, frozenset({2}): 2, frozenset({1, 2}): 2}
    assert fpgrowth([], 0.5) == {}


def test_downward_closed():
    baskets = random_baskets(3, n=500, n_items=20, max_size=10)
    result = fpgrowth(baskets, 0.02)
    for itemset, count in result.items():
        for item in itemset:
            rest = itemset - {item}
            if rest:
                assert result[rest] >= count


def test_min_count():
    assert min_count(0.07, 100) == 7  # 0.07 * 100 is 7.000000000000001 in floating point
    assert min_count(0.5, 9) == 5
    assert min_count(0.001, 10) == 1
    with pytest.raises(ValueError):
        min_count(0, 10)
    with pytest.raises(ValueError):
        fpgrowth(TEXTBOOK, 0.5, max_len=0)


def test_matches_pyfim():
    fim = pytest.importorskip("fim")
    baskets = [sorted(set(b)) for b in random_baskets(11, n=1000, n_items=30, max_size=10)]
    threshold = min_count(0.01, len(baskets))
    # Negative supp is an absolute count in pyfim; target "s" lists all frequent itemsets.
    expected = {frozenset(s): c for s, c in fim.fpgrowth(baskets, target="s", supp=-threshold, zmin=1)}
    assert fpgrowth(baskets, 0.01) == expected
