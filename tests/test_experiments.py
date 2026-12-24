import csv
import pickle
import random
import time

import pytest

from src.algorithms import available, load
from src.algorithms.fpgrowth import fpgrowth
from src.experiments import benchmark, combos, evaluate, rules
from src.experiments.evaluate import RuleRecommender, Score, Setting, cart_orders, choose, pad, popularity, split
from src.experiments.rules import Rule, generate_rules

TEXTBOOK = [[1, 2, 5], [2, 4], [2, 3], [1, 2, 4], [1, 3], [2, 3], [1, 3], [1, 2, 3, 5], [1, 2, 3]]


def sleepy(baskets, min_support, max_len=None):
    """A miner that never finishes in time, for the timeout test."""
    time.sleep(60)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def cache(tmp_path):
    """A small cache laid out like the output of src.data.preprocess."""
    rng = random.Random(0)
    product_to_aisle = {p: p % 6 + 1 for p in range(1, 31)}  # aisle 7 plays the excluded one
    weights = [1 / p for p in range(1, 31)]

    def baskets(n):
        products = [list(dict.fromkeys(rng.choices(range(1, 31), weights, k=rng.randint(2, 8)))) for _ in range(n)]
        products = [p for p in products if len(p) >= 2]
        return products, [sorted({product_to_aisle[p] for p in b}) for b in products]

    d = tmp_path / "cache"
    d.mkdir()
    for name, n in (("mine", 400), ("valid", 120), ("test", 120), ("bench_100", 100), ("bench_200", 200)):
        products, aisles = baskets(n)
        for level, data in (("product", products), ("aisle", aisles)):
            with (d / f"{level}_{name}.pkl").open("wb") as f:
                pickle.dump(data, f)
    names = {
        "product": {p: f"product {p}" for p in product_to_aisle},
        "aisle": {a: f"aisle {a}" for a in range(1, 8)},
        "product_to_aisle": product_to_aisle,
    }
    with (d / "names.pkl").open("wb") as f:
        pickle.dump(names, f)
    return d


# --- Algorithm registry --------------------------------------------------------------------------


def test_registry():
    assert "fpgrowth" in available()
    assert load("fpgrowth") is fpgrowth
    assert load("src.algorithms.fpgrowth:fpgrowth") is fpgrowth
    with pytest.raises(ValueError):
        load("nope")


# --- RQ2: rules ----------------------------------------------------------------------------------


def test_generate_rules_textbook():
    itemsets = fpgrowth(TEXTBOOK, 2 / 9)
    found = {(r.antecedent, r.consequent): r for r in generate_rules(itemsets, 9)}
    r = found[(frozenset({5}), frozenset({1}))]  # {1, 5} in 2 baskets, {5} in 2, {1} in 6
    assert (r.count, r.confidence) == (2, 1.0)
    assert r.support == pytest.approx(2 / 9)
    assert r.lift == pytest.approx(1.5)
    r = found[(frozenset({1, 5}), frozenset({2}))]
    assert r.confidence == 1.0 and r.lift == pytest.approx(9 / 7)
    # One rule per (itemset, single item on the right): 6 pairs * 2 + 2 triples * 3.
    assert len(found) == 18


def test_generate_rules_filters_and_sorts():
    itemsets = fpgrowth(TEXTBOOK, 2 / 9)
    kept = generate_rules(itemsets, 9, min_confidence=0.6)
    assert kept and all(r.confidence >= 0.6 for r in kept)
    assert [r.lift for r in kept] == sorted((r.lift for r in kept), reverse=True)
    wide = generate_rules(itemsets, 9, max_consequent=2)
    assert any(len(r.consequent) == 2 for r in wide)
    assert all(len(r.antecedent) >= 1 for r in wide)


def test_rules_run(cache, tmp_path):
    config = {"algorithm": "fpgrowth", "min_support": {"aisle": 0.05, "product": 0.02},
              "min_confidence": 0.2, "max_len": 3, "max_consequent": 1, "top": 3}
    out = tmp_path / "out"
    summary = rules.run(cache, out, config)
    assert [row["level"] for row in summary] == ["aisle", "product"]
    listed = read_csv(out / "rules_aisle.csv")
    assert len(listed) == summary[0]["rules"] > 0
    assert listed[0]["antecedent"].startswith("aisle ")
    assert all(float(r["confidence"]) >= 0.2 for r in listed)


# --- Combos ---------------------------------------------------------------------------------------


def rule(left, right, confidence, lift):
    return Rule(frozenset(left), frozenset(right), 5, 0.1, confidence, lift)


def test_combos_cross_aisle():
    aisles = {1: 10, 2: 10, 3: 20, 4: 30, 5: 99}
    good, trio = rule({1}, {3}, 0.5, 3), rule({1, 3}, {4}, 0.5, 3)
    flavours, half, unknown = rule({1}, {2}, 0.5, 70), rule({1, 3}, {2}, 0.5, 70), rule({1}, {5}, 0.5, 3)
    assert combos.cross_aisle([flavours, good, half, trio, unknown], aisles, {99}) == [good, trio]


def test_combos_redundant_and_one_per_set():
    pair, back = rule({1}, {3}, 0.4, 3), rule({3}, {1}, 0.6, 3)
    same, better = rule({1, 2}, {3}, 0.4, 3), rule({1, 4}, {3}, 0.7, 5)
    kept = combos.drop_redundant([pair, back, same, better])
    assert kept == [pair, back, better]  # adding 2 does not raise the confidence, adding 4 does
    assert combos.one_per_set(kept) == [better, back]


def test_combos_suggest_limits_each_product():
    ordered = [rule({1}, {2}, 0.5, 9), rule({1}, {3}, 0.5, 8), rule({1}, {4}, 0.5, 7), rule({5}, {6}, 0.5, 6)]
    assert combos.suggest(ordered, 10, 2) == [ordered[0], ordered[1], ordered[3]]
    assert combos.suggest(ordered, 1, 2) == ordered[:1]


def test_combos_run(cache, tmp_path):
    out = tmp_path / "out"
    rules.run(cache, out, {"algorithm": "fpgrowth", "min_support": {"product": 0.01}, "min_confidence": 0.1,
                           "max_len": 3, "max_consequent": 1, "top": 0}, ["product"])
    rows = combos.run(cache, out, tmp_path / "combos", {"min_lift": 1.1, "top": 3, "max_per_product": 1}, ["aisle 6"])
    listed = read_csv(tmp_path / "combos" / "combos.csv")
    assert len(listed) == len(rows) > 3
    assert 1 <= sum(r["suggested"] for r in rows) <= 3
    for r in rows:
        used = r["buy_aisles"].split(" + ") + r["add_aisles"].split(" + ")
        assert len(set(used)) == len(used) == r["size"] and "aisle 6" not in used
        assert r["lift"] >= 1.1
    with pytest.raises(FileNotFoundError, match="--rules"):
        combos.run(cache, tmp_path, out, {}, [])


# --- RQ3: evaluation -----------------------------------------------------------------------------


def test_split():
    assert split([5, 6], 0.5) == ((5,), frozenset({6}))
    assert split([1, 2, 3, 4, 5], 0.5) == ((1, 2), frozenset({3, 4, 5}))
    assert split([1, 2, 3], 0.99) == ((1, 2), frozenset({3}))  # always hides one
    assert split([1, 2, 3], 0.01) == ((1,), frozenset({2, 3}))  # always shows one


def test_cart_orders():
    product_to_aisle = {10: 1, 11: 1, 20: 2, 99: 9}
    # Aisle 9 is excluded (absent from the aisle basket); aisle 1 enters with product 11.
    assert cart_orders([[99, 11, 20, 10]], [[1, 2]], product_to_aisle) == [[1, 2]]
    assert cart_orders([[20, 10]], [[1, 2]], product_to_aisle) == [[2, 1]]


def test_recommender():
    rules_ = [
        Rule(frozenset({1}), frozenset({3}), 5, 0.1, 0.5, 2.0),
        Rule(frozenset({1, 2}), frozenset({3}), 4, 0.1, 0.8, 3.0),  # better rule for 3
        Rule(frozenset({2}), frozenset({4}), 5, 0.1, 0.5, 4.0),     # same confidence, higher lift
        Rule(frozenset({2}), frozenset({1}), 5, 0.1, 0.9, 1.0),     # 1 is already known
        Rule(frozenset({7}), frozenset({5}), 5, 0.1, 0.9, 1.0),     # 7 not known
    ]
    rec = RuleRecommender(rules_)
    assert rec.ranked((1, 2)) == [(3, 0.8, 3.0), (4, 0.5, 4.0)]
    assert rec.ranked((1,)) == [(3, 0.5, 2.0)]
    assert rec.ranked(()) == []


def test_popularity_pad_and_score():
    assert popularity([[1, 2], [2, 3], [2, 2]]) == [2, 1, 3]
    assert pad([5], [2, 1, 3, 4], {1}, 3) == [5, 2, 3]
    s = Score()
    s.add([1, 2], frozenset({2, 9}), k=4)  # 1 hit out of 2 hidden, 2 shown of K=4
    s.add([], frozenset({3}), k=4)
    # Basket 1: precision 1/4, recall 1/2, f1 1/3. Basket 2: all 0.
    assert s.row() == {"baskets": 2, "hit": 0.5, "precision": 0.125, "recall": 0.25, "f1": 0.16667,
                       "coverage": 0.5, "mean_recommended": 1.0}


def test_f1_is_averaged_per_basket():
    s = Score()
    s.add([1, 2, 3, 4], frozenset({1, 2, 3, 4}), k=4)  # perfect: f1 1
    s.add([5, 6, 7, 8], frozenset({1}), k=4)           # no hit: f1 0
    row = s.row()
    assert row["f1"] == 0.5
    # The f1 of the averages (precision 0.5, recall 0.5) would also be 0.5 here, but not below.
    s.add([1, 9, 9, 9], frozenset({1, 2}), k=4)        # precision 1/4, recall 1/2, f1 1/3
    assert s.row()["f1"] == pytest.approx((1 + 0 + 1 / 3) / 3, abs=1e-5)


def test_ranker_max_alpha_0_matches_reference():
    rng = random.Random(5)
    rules_ = []
    for a in range(1, 6):
        for c in range(6, 16):
            if rng.random() < 0.6:
                rules_.append(Rule(frozenset({a}), frozenset({c}), 5, 0.1, rng.random(), rng.uniform(0.5, 3)))
        for b in range(a + 1, 6):
            for c in range(6, 16):
                if rng.random() < 0.3:
                    rules_.append(Rule(frozenset({a, b}), frozenset({c}), 5, 0.1, rng.random(), rng.uniform(0.5, 3)))
    rec = RuleRecommender(rules_)
    for known in [(1,), (1, 2), (2, 3, 5), (1, 2, 3, 4, 5), (4, 7)]:
        expected = [i for i, _, _ in rec.ranked(known)]
        ranker = rec.matches(known)
        assert ranker.top(Setting(0.0, 0.0, "max", 0.0), 100) == expected
        for c in (0.3, 0.7):
            assert ranker.top(Setting(c, 0.0, "max", 0.0), 100) == [i for i, conf, _ in rec.ranked(known) if conf >= c]
    assert rec.matches((99,)) is None


def test_ranker_sum_lift_filter_and_alpha():
    rules_ = [
        Rule(frozenset({1}), frozenset({10}), 5, 0.1, 0.30, 1.0),
        Rule(frozenset({2}), frozenset({10}), 5, 0.1, 0.30, 1.0),  # 10: two rules of 0.3
        Rule(frozenset({1}), frozenset({11}), 5, 0.1, 0.50, 1.1),  # 11: one rule of 0.5
        Rule(frozenset({2}), frozenset({12}), 5, 0.1, 0.20, 9.0),  # 12: weak but high lift
    ]
    ranker = RuleRecommender(rules_).matches((1, 2))
    assert ranker.top(Setting(0.0, 0.0, "max", 0.0), 5) == [11, 10, 12]
    assert ranker.top(Setting(0.0, 0.0, "sum", 0.0), 5) == [10, 11, 12]  # 0.6 beats 0.5
    assert ranker.top(Setting(0.0, 1.05, "sum", 0.0), 5) == [11, 12]     # lift filter drops 10
    # alpha 0.5: 12 weighs 0.2 * 3 = 0.6, 11 weighs 0.5 * 1.1 ** 0.5 = 0.52
    assert ranker.top(Setting(0.0, 0.0, "max", 0.5), 5) == [12, 11, 10]
    assert ranker.top(Setting(0.0, 0.0, "sum", 0.0), 2) == [10, 11]
    assert ranker.top(Setting(0.9, 0.0, "sum", 0.0), 5) == []


def test_choose_prefers_simpler_settings_on_ties():
    base = {"method": "rules", "k": 5, "min_lift": 0.0, "aggregate": "max", "alpha": 0.0}
    rows = [
        {**base, "min_support": 0.01, "min_confidence": 0.1, "recall": 0.3},
        {**base, "min_support": 0.02, "min_confidence": 0.1, "recall": 0.3},
        {**base, "min_support": 0.01, "min_confidence": 0.2, "recall": 0.2},
        {**base, "min_support": 0.02, "min_confidence": 0.1, "recall": 0.3, "aggregate": "sum"},
        {**base, "min_support": 0.02, "min_confidence": 0.1, "recall": 0.3, "alpha": 0.5},
        {"method": "popular", "k": 5, "min_support": None, "min_confidence": None, "min_lift": None,
         "aggregate": None, "alpha": None, "recall": 0.9},
    ]
    assert choose(rows, "recall") == {("rules", 5): (0.02, 0.1, 0.0, "max", 0.0)}
    rows.append({**base, "min_support": 0.01, "min_confidence": 0.1, "recall": 0.31, "aggregate": "sum", "alpha": 0.5})
    assert choose(rows, "recall") == {("rules", 5): (0.01, 0.1, 0.0, "sum", 0.5)}


def test_evaluate_run(cache, tmp_path):
    config = {"algorithm": "fpgrowth", "known_share": 0.5, "max_len": 3, "ks": [3, 5],
              "min_supports": {"aisle": [0.05, 0.1], "product": [0.02, 0.05]},
              "min_confidences": [0.1, 0.3], "min_lifts": [0.0, 1.2],
              "scorers": [{"aggregate": "max", "alpha": 0.0}, {"aggregate": "sum", "alpha": 0.5}],
              "select_metric": "f1"}
    out = tmp_path / "out"
    valid, test = evaluate.run(cache, out, config)
    # Per level: popular for 2 K, plus 2 rule methods x 2 supports x 8 settings x 2 K
    # (settings: 2 confidences x 2 lifts x 2 scorers).
    assert len(valid) == 2 * (2 + 2 * 2 * 8 * 2)
    # Per level and K: the baseline and one chosen setting for each rule method.
    assert len(test) == 2 * 2 * 3
    assert {r["split"] for r in test} == {"test"}
    for row in valid + test:
        assert 0 <= row["precision"] <= row["hit"] <= 1
        if row["method"] != "rules":
            assert row["coverage"] == 1
    assert len(read_csv(out / "evaluation_test.csv")) == len(test)


# --- RQ1: benchmark ------------------------------------------------------------------------------


def test_benchmark_run(cache, tmp_path):
    config = {"algorithms": ["fpgrowth", "apriori"], "levels": ["aisle"],
              "min_supports": {"aisle": [0.2, 0.1]}, "repeats": 2, "timeout_seconds": 60}
    out = tmp_path / "out"
    rows = benchmark.run(cache, out, config)
    ok = [r for r in rows if r["status"] == "ok"]
    assert len(ok) == len(rows) == 2 * 2 * 2  # 2 samples x 2 supports x 2 repeats, fpgrowth only
    expected = len(fpgrowth(pickle.loads((cache / "aisle_bench_100.pkl").read_bytes()), 0.1))
    assert {r["itemsets"] for r in ok if r["sample"] == 100 and r["min_support"] == 0.1} == {expected}
    summary = read_csv(out / "benchmark_summary.csv")
    assert len(summary) == 4 and all(r["status"] == "ok" for r in summary)


def test_benchmark_timeout_skips_harder_runs(cache, tmp_path):
    config = {"algorithms": ["tests.test_experiments:sleepy"], "levels": ["aisle"],
              "min_supports": {"aisle": [0.2, 0.1]}, "repeats": 3, "timeout_seconds": 3}
    rows = benchmark.run(cache, tmp_path / "out", config)
    # The first run times out; the lower support and the larger sample are not attempted.
    assert [r["status"] for r in rows] == ["timeout", "skipped", "skipped", "skipped"]
