import csv
import json
import pickle
import random

import numpy as np
import pytest

from src.visualization.eda import cost_drivers, flatten, fp_tree_nodes, phi_matrix, run


def random_baskets(n, items, seed=0):
    rng = random.Random(seed)
    return [rng.sample(range(1, items + 1), rng.randint(1, items)) for _ in range(n)]


def test_fp_tree_nodes_matches_a_real_tree():
    baskets = random_baskets(300, 6)
    rank = {3: 0, 1: 1, 6: 2, 2: 3}  # items 4 and 5 are not frequent
    root, nodes = {}, 0
    for basket in baskets:
        node = root
        for r in sorted(rank[i] for i in basket if i in rank):
            if r not in node:
                node[r] = {}
                nodes += 1
            node = node[r]
    assert fp_tree_nodes(baskets, rank) == nodes


def test_phi_matches_numpy():
    baskets = random_baskets(500, 6)
    chosen = np.array([5, 2, 4])
    present = np.array([[item in basket for item in chosen] for basket in baskets], dtype=float)
    result = phi_matrix(*flatten(baskets), chosen)
    assert result == pytest.approx(np.corrcoef(present.T), abs=1e-6)


def test_cost_drivers():
    low, high = cost_drivers([[1, 2], [1, 2], [1, 3], [1]], supports=(0.25, 0.5))
    assert (low["frequent_items"], low["apriori_candidate_pairs"]) == (3, 3)
    assert (low["fp_tree_nodes"], low["tid_list_entries"]) == (3, 7)
    assert (high["frequent_items"], high["fp_tree_nodes"], high["tid_list_entries"]) == (2, 2, 6)


def test_min_support_boundary_is_inclusive():
    # 0.07 * 100 is 7.000000000000001 in floating point, but a count of 7 is frequent.
    baskets = [[1]] * 7 + [[2]] * 6 + [[3]] * 87
    (row,) = cost_drivers(baskets, supports=(0.07,))
    assert row["frequent_items"] == 2


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_run_writes_correct_numbers(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "figures"
    cache.mkdir()
    # Products 1 and 2 are fruit, 3 is milk, 4 is in the excluded "missing" aisle, 5 is bread.
    files = {
        "product_mine": [[1, 2, 5], [1, 2, 3], [3, 4], [1, 5]],
        "aisle_mine": [[7, 10], [7, 8], [8], [7, 10]],
        "names": {
            "product": {1: "a", 2: "b", 3: "c", 4: "d", 5: "e"},
            "aisle": {7: "fruit", 8: "milk", 9: "missing", 10: "bread"},
            "product_to_aisle": {1: 7, 2: 7, 3: 8, 4: 9, 5: 10},
        },
    }
    for name, content in files.items():
        (cache / f"{name}.pkl").write_bytes(pickle.dumps(content))
    order_counts = {
        s: {"in_orders_csv": n + 1, "kept": n} for s, n in (("mine", 4), ("valid", 3), ("test", 2))
    }
    (cache / "stats.json").write_text(
        json.dumps({
            "config": {"sample_sizes": [100], "excluded_aisles": ["missing"]},
            "order_counts": order_counts,
        })
    )
    run(cache, out)
    assert len(list(out.glob("*.png"))) == len(list(out.glob("*.csv"))) == 6

    rows = read_csv(out / "01_order_counts.csv")
    assert [(r["split"], r["in_orders_csv"], r["kept"]) for r in rows] == [
        ("mine", "5", "4"), ("valid", "4", "3"), ("test", "3", "2")
    ]

    rows = read_csv(out / "02_basket_size.csv")
    sizes = {r["entries_per_order"]: (float(r["share_before"]), float(r["share_after"])) for r in rows}
    assert {k: v for k, v in sizes.items() if any(v)} == {"1": (0, 0.25), "2": (0.5, 0.75), "3": (0.5, 0)}

    rows = read_csv(out / "03_aisle_support.csv")
    assert {r["aisle"]: (float(r["before"]), float(r["support"])) for r in rows} == {
        "fruit": (1.25, 0.75), "milk": (0.5, 0.5), "bread": (0.5, 0.5)
    }

    phi = {r["aisle"]: r for r in read_csv(out / "04_aisle_correlation.csv")}
    assert float(phi["fruit"]["bread"]) == pytest.approx(1 / 3**0.5)
    assert float(phi["fruit"]["milk"]) == pytest.approx(-1 / 3**0.5)
    assert float(phi["milk"]["bread"]) == pytest.approx(-1)

    rows = read_csv(out / "05_long_tail.csv")
    tail = {lv: [float(r["support"]) for r in rows if r["level"] == lv] for lv in ("product", "aisle")}
    assert tail == {"product": [0.75, 0.5, 0.5, 0.5, 0.25], "aisle": [0.75, 0.5, 0.5]}

    aisle = next(r for r in read_csv(out / "06_cost_drivers.csv") if r["level"] == "aisle")
    assert (aisle["apriori_candidate_pairs"], aisle["fp_tree_nodes"], aisle["tid_list_entries"]) == ("3", "4", "7")
    assert float(aisle["fp_tree_nodes_share"]) == pytest.approx(4 / 7)
