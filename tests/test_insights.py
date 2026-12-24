import csv
from pathlib import Path

from src.experiments.benchmark import FIELDS
from src.visualization.insights import (
    build_aisle_graph,
    detect_shelf_zones,
    draw_aisle_network,
    load_rules_csv,
    run,
    segment_combos,
)


def _write_rules_csv(path: Path, rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["X", "Y", "count", "support", "confidence", "lift", "zhang", "same_aisle"])
        writer.writerows(rows)


def _write_benchmark_csv(path: Path, entries: list[tuple]) -> None:
    rows = []
    for suite, level, size, support, algo, status, secs in entries:
        row = {k: "" for k in FIELDS}
        row.update(
            {
                "suite": suite,
                "level": level,
                "dataset": f"bench_{size}",
                "size": size,
                "min_support": support,
                "min_count": int(size * support),
                "algorithm": algo,
                "engine": "pyfim_basic",
                "target": "all",
                "repeat": 0,
                "status": status,
                "seconds": secs,
                "extra_mb": 12.5 if status == "ok" else "",
                "peak_reset": "True" if status == "ok" else "",
                "itemsets": 100 if status == "ok" else "",
            }
        )
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_aisle_zone_clustering_dedup_and_guards():
    rules = [
        {"X": "dry pasta", "Y": "pasta sauce", "count": 5000, "support": 0.05, "confidence": 0.4, "lift": 4.2, "zhang": 0.7, "same_aisle": False},
        # Undirected reverse duplicate should be deduplicated
        {"X": "pasta sauce", "Y": "dry pasta", "count": 5000, "support": 0.05, "confidence": 0.35, "lift": 4.2, "zhang": 0.65, "same_aisle": False},
        # Self-loop and non-positive zhang should be ignored
        {"X": "dry pasta", "Y": "dry pasta", "count": 5000, "support": 0.05, "confidence": 1.0, "lift": 2.0, "zhang": 0.5, "same_aisle": False},
        {"X": "dry pasta", "Y": "salt", "count": 100, "support": 0.001, "confidence": 0.1, "lift": 1.1, "zhang": 0.0, "same_aisle": False},
        {"X": "pasta sauce", "Y": "packaged cheese", "count": 3000, "support": 0.03, "confidence": 0.3, "lift": 2.5, "zhang": 0.5, "same_aisle": False},
        {"X": "chips pretzels", "Y": "dips tapenades", "count": 4000, "support": 0.04, "confidence": 0.35, "lift": 3.8, "zhang": 0.6, "same_aisle": False},
        {"X": "chips pretzels", "Y": "soft drinks", "count": 3500, "support": 0.035, "confidence": 0.25, "lift": 2.1, "zhang": 0.4, "same_aisle": False},
        # Multi-item antecedent should be ignored in pairwise aisle graph
        {"X": "dry pasta + milk", "Y": "pasta sauce", "count": 1000, "support": 0.01, "confidence": 0.5, "lift": 5.0, "zhang": 0.8, "same_aisle": False},
    ]
    g = build_aisle_graph(rules, max_edges=10)
    assert g.number_of_edges() == 4
    zones = detect_shelf_zones(g)
    assert len(zones) == 2
    zone_sets = [set(z["aisles"]) for z in zones]
    assert {"dry pasta", "pasta sauce", "packaged cheese"} in zone_sets
    assert {"chips pretzels", "dips tapenades", "soft drinks"} in zone_sets


def test_segment_combos_tiers_and_diversity_cap():
    rules = [
        {"X": "Banana", "Y": "Strawberries", "count": 10000, "support": 0.01, "confidence": 0.2, "lift": 1.8, "zhang": 0.2, "same_aisle": True},
        # Tier 1 eligible (1.5 <= lift < 2.0) but not Tier 2
        {"X": "Whole Milk", "Y": "Sourdough Bread", "count": 9000, "support": 0.009, "confidence": 0.22, "lift": 1.65, "zhang": 0.3, "same_aisle": False},
        {"X": "Organic Avocado", "Y": "Limes", "count": 8000, "support": 0.008, "confidence": 0.25, "lift": 2.6, "zhang": 0.5, "same_aisle": False},
        # Three rules sharing the same consequent "Medium Salsa": diversity cap (2) should limit them
        {"X": "Tortilla Chips", "Y": "Medium Salsa", "count": 2000, "support": 0.002, "confidence": 0.30, "lift": 9.5, "zhang": 0.8, "same_aisle": False},
        {"X": "Blue Corn Chips", "Y": "Medium Salsa", "count": 1500, "support": 0.0015, "confidence": 0.28, "lift": 8.5, "zhang": 0.75, "same_aisle": False},
        {"X": "Sea Salt Chips", "Y": "Medium Salsa", "count": 1200, "support": 0.0012, "confidence": 0.25, "lift": 7.5, "zhang": 0.7, "same_aisle": False},
        {"X": "Spaghetti", "Y": "Marinara Sauce", "count": 4000, "support": 0.004, "confidence": 0.28, "lift": 5.2, "zhang": 0.7, "same_aisle": False},
    ]
    high_vol, high_lift = segment_combos(rules, top_n=2, high_volume_min_lift=1.5, high_lift_min_lift=2.0, max_per_consequent=2)
    assert [r["X"] for r in high_vol] == ["Whole Milk", "Organic Avocado"]
    assert [r["X"] for r in high_lift] == ["Tortilla Chips", "Blue Corn Chips"]
    assert all(not r["same_aisle"] for r in high_vol + high_lift)


def test_end_to_end_run_and_partial_product_timeout(tmp_path):
    bench_dir = tmp_path / "benchmark"
    rules_dir = tmp_path / "rules"
    fig_dir = tmp_path / "figures"
    bench_dir.mkdir()
    rules_dir.mkdir()

    # Product Apriori times out while Aisle Apriori succeeds -> shared legend must still work cleanly
    _write_benchmark_csv(
        bench_dir / "benchmark.csv",
        [
            ("support", "product", 100_000, 0.01, "apriori", "timeout", ""),
            ("support", "product", 100_000, 0.01, "fpgrowth", "ok", 0.4),
            ("support", "aisle", 100_000, 0.05, "apriori", "ok", 0.5),
            ("support", "aisle", 100_000, 0.05, "fpgrowth", "ok", 0.2),
            ("scale", "aisle", 20_000, 0.05, "apriori", "ok", 0.1),
            ("scale", "aisle", 100_000, 0.05, "apriori", "ok", 0.5),
        ],
    )
    _write_rules_csv(
        rules_dir / "aisle_rules.csv",
        [
            ["dry pasta", "pasta sauce", 5000, 0.05, 0.4, 4.2, 0.7, False],
            ["chips pretzels", "dips tapenades", 4000, 0.04, 0.35, 3.8, 0.6, False],
        ],
    )
    _write_rules_csv(
        rules_dir / "product_rules.csv",
        [
            ["Banana", "Strawberries", 9000, 0.009, 0.2, 1.8, 0.2, True],
            ["Organic Avocado", "Limes", 8000, 0.008, 0.25, 2.6, 0.5, False],
            ["Tortilla Chips", "Medium Salsa", 2000, 0.002, 0.30, 9.5, 0.8, False],
        ],
    )

    loaded_products = load_rules_csv(rules_dir / "product_rules.csv")
    assert loaded_products[0]["same_aisle"] is True
    assert loaded_products[1]["same_aisle"] is False

    md = run(bench_dir, rules_dir, fig_dir)
    assert "Zone 1" in md
    assert "Lift TB nội khu" in md
    assert "Organic Avocado" in md
    assert "A/B testing" in md
    assert "Heavy-user bias" in md
    for name in ("07_benchmark_runtime", "08_benchmark_scale", "09_aisle_network", "10_combo_landscape"):
        assert (fig_dir / f"{name}.png").is_file()
        assert (fig_dir / f"{name}.csv").is_file()
    assert (rules_dir / "insights.md").is_file()


def test_handles_empty_timeout_and_same_aisle_only_inputs(tmp_path):
    bench_dir = tmp_path / "bench"
    rules_dir = tmp_path / "rules"
    fig_dir = tmp_path / "figs"
    bench_dir.mkdir()
    rules_dir.mkdir()

    # Only timeout rows in benchmark.csv + header-only aisle_rules.csv + same-aisle-only product_rules.csv
    _write_benchmark_csv(
        bench_dir / "benchmark.csv",
        [("support", "aisle", 100_000, 0.01, "apriori", "timeout", "")],
    )
    _write_rules_csv(rules_dir / "aisle_rules.csv", [])
    _write_rules_csv(
        rules_dir / "product_rules.csv",
        [["Banana", "Strawberries", 9000, 0.009, 0.2, 1.8, 0.2, True]],
    )

    md = run(bench_dir, rules_dir, fig_dir)
    assert "Threats to Validity" in md
    assert not (fig_dir / "07_benchmark_runtime.png").exists()
    assert not (fig_dir / "09_aisle_network.png").exists()
    assert not (fig_dir / "10_combo_landscape.png").exists()

    # Direct caller guard when zones=[]
    g = build_aisle_graph(
        [{"X": "a", "Y": "b", "count": 10, "support": 0.01, "confidence": 0.2, "lift": 2.0, "zhang": 0.5, "same_aisle": False}]
    )
    assert draw_aisle_network(g, [], fig_dir) is False
