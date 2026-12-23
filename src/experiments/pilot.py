"""Find the min_support values to benchmark, separately for products and aisles.

Usage (from the repository root, after src.data.preprocess):
    python -m src.experiments.pilot

Lowers min_support step by step with FP-Growth and counts the frequent itemsets. Writes
pilot.csv (every step) and supports.json (the chosen values, read by the benchmark).
"""

import argparse
import csv
import json
import math
import tomllib
from pathlib import Path

from src.data.cache import KAGGLE_OUTPUT, REPO_ROOT
from src.experiments.measure import min_count_for, run_isolated

LEVELS = ("product", "aisle")
DEFAULT_CONFIG = REPO_ROOT / "configs" / "benchmark.toml"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "benchmark"
STEP = 0.8
NEAR = 3  # a target counts as reached when some step is within this factor of it


def support_grid(max_support: float, min_orders: int, n: int) -> list[float]:
    """Return falling supports, rounded to two digits, that keep at least `min_orders` orders."""
    grid, support = [], max_support
    while support * n >= min_orders:
        rounded = float(f"{support:.2g}")
        if rounded * n >= min_orders and rounded not in grid:
            grid.append(rounded)
        support *= STEP
    return grid


def choose_supports(points: list[tuple[float, int]], targets: list[int]) -> list[float]:
    """Pick the support nearest to each target number of itemsets, on a log scale."""
    chosen = set()
    counted = [(support, count) for support, count in points if count > 0]
    for target in targets:
        if not counted:
            break
        support, count = min(counted, key=lambda point: abs(math.log(point[1] / target)))
        if target / NEAR <= count <= target * NEAR:
            chosen.add(support)
    return sorted(chosen, reverse=True)


def run(cache: Path, out: Path, config: dict) -> dict[str, list[float]]:
    out.mkdir(parents=True, exist_ok=True)
    settings, chosen, rows = config["pilot"], {}, []
    targets = settings["itemset_targets"]
    for level in LEVELS:
        path = cache / f"{level}_bench_{settings['size']}.pkl"
        n, points = settings["size"], []  # a sample named bench_<size> holds <size> orders
        for support in support_grid(settings["max_support"], settings["min_orders"], n):
            spec = {"path": str(path), "algorithm": "fpgrowth", "engine": "pyfim_default",
                    "min_count": min_count_for(support, n)}
            result = run_isolated(spec, **config["limits"])
            rows.append({"level": level, "min_support": support, "min_count": spec["min_count"],
                         "status": result["status"], "itemsets": result.get("itemsets", ""),
                         "longest": result.get("longest", ""), "seconds": result.get("seconds", "")})
            print(f"{level} {support:.3%}: {result.get('itemsets', result['status'])}", flush=True)
            if result["status"] != "ok":
                break
            points.append((support, result["itemsets"]))
            if result["itemsets"] >= max(targets):
                break
        chosen[level] = choose_supports(points, targets)
        if not chosen[level]:
            raise ValueError(f"no support at {level} level gives close to any of {targets} itemsets")
        if len(chosen[level]) < len(targets):
            print(f"{level}: only {len(chosen[level])} of {len(targets)} itemset targets reached")
    with (out / "pilot.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "supports.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose min_support values for the benchmark.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(run(args.cache, args.output, tomllib.loads(args.config.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
