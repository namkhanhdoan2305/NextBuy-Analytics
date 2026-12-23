"""One entry point for every algorithm and engine."""

from collections import Counter

from src.algorithms import apriori, declat, eclat, fpgrowth, pyfim_engine

PYTHON = {"apriori": apriori, "fpgrowth": fpgrowth, "eclat": eclat, "declat": declat}
ALGORITHMS = tuple(PYTHON)
ENGINES = ("python", *pyfim_engine.SETTINGS)


def spectrum(itemsets: dict[frozenset, int]) -> Counter:
    """Return {(itemset size, count): number of itemsets}."""
    return Counter((len(itemset), count) for itemset, count in itemsets.items())


def mine_spectrum(
    algorithm: str, engine: str, baskets: list[list[int]], min_count: int, target: str = "all"
) -> tuple[Counter, dict]:
    """Run one algorithm; return (spectrum, work counters). Only `python` reports work."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}, expected one of {ALGORITHMS}")
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}, expected one of {ENGINES}")
    if engine != "python" and algorithm not in pyfim_engine.SETTINGS[engine]:
        raise ValueError(f"engine {engine!r} has no settings for {algorithm!r}")
    if target not in pyfim_engine.TARGETS or (engine == "python" and target != "all"):
        raise ValueError(f"engine {engine!r} does not support target {target!r}")
    if engine == "python":
        work: Counter = Counter()
        return spectrum(PYTHON[algorithm].mine(baskets, min_count, work)), dict(work)
    return pyfim_engine.mine_spectrum(algorithm, engine, baskets, min_count, target), {}
