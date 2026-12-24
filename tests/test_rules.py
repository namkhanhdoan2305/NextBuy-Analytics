import csv
import pickle

import pytest

from src.algorithms import eclat
from src.algorithms.rules import make_rules
from src.experiments import recommend, rules

EXAMPLE = [["A", "B", "C"], ["A", "B"], ["A", "C", "D"], ["B", "C", "D"], ["A", "B", "C", "E"]]


def example_rules(max_items=3):
    found = make_rules(eclat.mine(EXAMPLE, 2), len(EXAMPLE), max_items)
    return {("".join(r.antecedent), r.consequent): r for r in found}


def test_measures_match_the_worked_example():
    found = example_rules()
    ac, dc = found["A", "C"], found["D", "C"]
    assert (ac.count, ac.support, ac.confidence) == (3, 0.6, 0.75)
    assert ac.lift == pytest.approx(0.9375)
    assert ac.zhang == pytest.approx(-0.25)
    assert (dc.support, dc.confidence, dc.lift) == (0.4, 1, 1.25)
    assert dc.zhang == pytest.approx(1 / 3)


def test_every_frequent_itemset_gives_one_rule_per_consequent():
    found = example_rules()
    assert len(found) == 4 * 2 + 3  # AB AC BC CD both ways, and ABC with each item on the right
    assert found["AB", "C"].confidence == pytest.approx(2 / 3)
    assert all(len(x) == 1 for x, _ in example_rules(max_items=2))


def test_select_filters_and_keeps_the_most_confident_direction():
    kept = rules.select(example_rules().values(), min_support=0.3, min_confidence=0.1, min_lift=1.1,
                        min_zhang=0.2)
    assert [("".join(r.antecedent), r.consequent) for r in kept] == [("D", "C")]


def pickle_to(path, value):
    path.write_bytes(pickle.dumps(value))


@pytest.fixture
def cache(tmp_path):
    folder = tmp_path / "cache"
    folder.mkdir()
    # Chips (1) and salsa (2) go together, chips and nachos (3) share an aisle, 9 is popular.
    mine = [[1, 2, 9]] * 10 + [[1, 3]] * 10 + [[9]] * 30 + [[4, 9]] * 20 + [[5]] * 30
    pickle_to(folder / "product_mine.pkl", mine)
    pickle_to(folder / "aisle_mine.pkl", [[10, 20]] * 20 + [[10]] * 5 + [[20]] * 5 + [[30]] * 70)
    for split in ("valid", "test"):
        pickle_to(folder / f"product_{split}.pkl", [[1, 2], [2, 1], [4, 9], [5, 7]])
    pickle_to(folder / "names.pkl", {
        "product": {1: "Chips", 2: "Salsa", 3: "Nachos", 4: "Milk", 5: "Tea", 7: "Rare", 9: "Banana"},
        "aisle": {10: "snacks", 20: "dips", 30: "drinks"},
        "product_to_aisle": {1: 10, 2: 20, 3: 10, 4: 30, 5: 30, 7: 30, 9: 40},
    })  # fmt: skip
    return folder


CONFIG = {
    "aisle": {"min_support": 0.05, "min_confidence": 0.1, "min_lift": 1.1, "min_zhang": 0.1,
              "max_items": 2, "shown": 10},
    "product": {"min_support": 0.05, "min_confidence": 0.1, "min_lift": 1.1, "min_zhang": 0.1,
                "max_items": 3, "shown": 10},
    "recommend": {"min_supports": [0.05, 0.5], "scores": ["confidence", "lift", "sum"], "max_items": 3,
                  "ks": [1, 2], "tune_k": 1, "valid_orders": 100, "seed": 0},
}  # fmt: skip


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_combos_leave_out_products_of_the_same_aisle(cache, tmp_path):
    sections = rules.run(cache, tmp_path / "out", CONFIG)
    shelf, combo, same = sections
    assert "snacks" in shelf and "dips" in shelf
    assert "Salsa" in combo and "Nachos" not in combo
    assert "Nachos" in same
    saved = read(tmp_path / "out/product_rules.csv")
    assert {"Chips", "Salsa", "Nachos"} <= {name for r in saved for name in (r["X"], r["Y"])}
    assert {r["same_aisle"] for r in saved if {r["X"], r["Y"]} == {"Chips", "Nachos"}} == {"True"}


def test_split_shows_the_first_half_and_hides_the_rest():
    assert recommend.split_basket([4, 2]) == ([4], [2])
    assert recommend.split_basket([4, 2, 7]) == ([4, 2], [7])
    assert recommend.split_basket([4, 2, 7, 1]) == ([4, 2], [7, 1])


def test_recommendations_come_from_rules_first_then_popular_products():
    found = make_rules(eclat.mine([[1, 2]] * 5 + [[1, 3]] * 2 + [[9]] * 20, 2), 27, 3)
    index = recommend.build_index(found)
    popular = [9, 1, 2, 3]
    assert recommend.recommend([1], index, popular, 3, "confidence") == ([2, 3, 9], 2)
    assert recommend.recommend([9], index, popular, 2, "confidence") == ([1, 2], 0)  # nothing fired
    assert recommend.recommend([1, 2], index, popular, 2, "confidence")[0] == [3, 9]  # not in the cart


def test_two_item_antecedents_and_sum_score():
    data = [[1, 2, 3]] * 6 + [[1, 4]] * 5 + [[2]] * 2 + [[5]] * 40
    index = recommend.build_index(make_rules(eclat.mine(data, 2), len(data), 3))
    assert (1, 2) in index
    assert recommend.recommend([2, 1], index, [], 1, "sum")[0] == [3]


def test_score_counts_hits_against_the_hidden_products():
    scores = recommend.score([[7, 8, 9], [1, 2, 3]], [[9, 5], [4]], ks=[1, 3])
    assert scores["hit", 3].tolist() == [1, 0]
    assert scores["recall", 3].tolist() == [0.5, 0]
    assert scores["precision", 3].tolist() == [pytest.approx(1 / 3), 0]
    assert scores["hit", 1].tolist() == [0, 0]


def test_run_tunes_on_valid_and_reports_test_against_popular_products(cache, tmp_path):
    out = tmp_path / "out"
    sections = recommend.run(cache, out, CONFIG)
    assert len(sections) == 2
    tuned = read(out / "tuning.csv")
    assert len(tuned) == 2 * 3
    assert sum(r["chosen"] == "True" for r in tuned) == 1
    assert next(r for r in tuned if r["chosen"] == "True")["min_support"] == "0.05"
    rows = {(r["method"], r["k"]): r for r in read(out / "evaluation.csv")}
    # Orders: 1->2 and 2->1 are found by rules; 4->9 by both; 5->7 by neither.
    assert float(rows["rules", "1"]["hit"]) == 0.75
    assert float(rows["popular", "1"]["hit"]) == 0.25


def test_tuning_never_reads_the_test_orders(cache, tmp_path):
    first = recommend.run(cache, tmp_path / "a", CONFIG)[0]
    pickle_to(cache / "product_test.pkl", [[5, 4], [4, 5]])
    assert recommend.run(cache, tmp_path / "b", CONFIG)[0] == first
