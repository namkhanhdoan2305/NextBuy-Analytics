"""Benchmark Apriori, FP-Growth, Eclat and dEclat (RQ1).

Usage (from the repository root, after src.experiments.pilot):
    python -m src.experiments.benchmark                     every suite in configs/benchmark.toml
    python -m src.experiments.benchmark --suites support    only some suites
    python -m src.experiments.benchmark --resume            continue after an interruption

Each run is a separate process and one row of benchmark.csv, written as soon as it ends. Repeats
are spread over the whole session and the algorithm order is shuffled, so a slow period on the
machine does not hit one algorithm only. After a timeout or a crash, the harder cells of the same
algorithm, and later repeats of the failed cell, are recorded as "skipped". So are the cells left
when the time budget is used up. --resume runs failed and skipped cells again.
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
import tomllib
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.algorithms.registry import ALGORITHMS
from src.data.cache import KAGGLE_OUTPUT
from src.experiments.measure import min_count_for, run_isolated
from src.experiments.pilot import DEFAULT_CONFIG, DEFAULT_OUTPUT, LEVELS

FIELDS = (
    "suite", "level", "dataset", "size", "min_support", "min_count", "algorithm", "engine",
    "target", "repeat", "status", "seconds", "read_seconds", "loaded_mb", "peak_mb", "extra_mb",
    "read_mb", "peak_reset",
    "itemsets", "longest", "fingerprint", "candidates", "scans", "list_entries", "tree_nodes",
    "trees", "orders", "error",
)  # fmt: skip
RUN_KEY = ("suite", "level", "dataset", "min_support", "algorithm", "engine", "target", "repeat")


def valid_supports(supports: list[float], smallest: int, min_orders: int) -> list[float]:
    """Keep the supports that still mean `min_orders` orders on a smaller sample."""
    valid = [s for s in supports if min_count_for(s, smallest) >= min_orders]
    if not valid:
        raise ValueError(f"no support in {supports} reaches min_orders={min_orders} of {smallest} orders")
    return valid


def plan(config: dict, supports: dict[str, list[float]], suites: list[str] | None = None) -> list[dict]:
    """List every cell to measure. Within a `group`, a higher `step` is a harder cell."""
    cells = []

    def add(suite: str, level: str, dataset: str, size: int, support: float, step: int,
            algorithms=None, engines=None, targets=("all",)) -> None:
        for algorithm in algorithms or config["suites"][suite].get("algorithms", ALGORITHMS):
            for engine in engines or config["suites"][suite]["engines"]:
                for target in targets:
                    cells.append({
                        "suite": suite, "level": level, "dataset": dataset, "size": size,
                        "min_support": support, "algorithm": algorithm, "engine": engine,
                        "target": target, "step": step,
                    })

    for suite, settings in config["suites"].items():
        if suites and suite not in suites:
            continue
        min_orders = settings.get("min_orders", config["pilot"]["min_orders"])
        for level in LEVELS:
            falling = sorted(supports[level], reverse=True)
            if suite == "scale":
                sizes = sorted(settings["sizes"])
                support = valid_supports(falling, sizes[0], min_orders)[-1]
                for step, size in enumerate(sizes):
                    add(suite, level, f"bench_{size}", size, support, step)
            elif suite == "seeds":
                for seed in settings["seeds"]:
                    size = settings["size"]
                    add(suite, level, f"bench_{size}_seed{seed}", size, falling[len(falling) // 2], 0)
            elif suite in ("support", "variants", "python", "condensed"):
                size = settings["size"]
                for step, support in enumerate(valid_supports(falling, size, min_orders)):
                    if suite == "condensed":
                        add(suite, level, f"bench_{size}", size, support, step, ["fpgrowth"],
                            ["pyfim_default"], ("all", "closed", "maximal"))
                    else:
                        add(suite, level, f"bench_{size}", size, support, step)
            else:
                raise ValueError(f"unknown suite {suite!r}")
    return cells


def group_of(cell: dict) -> tuple:
    """Cells of one group differ only in difficulty."""
    dataset = "" if cell["suite"] == "scale" else cell["dataset"]
    return (cell["suite"], cell["level"], dataset, cell["algorithm"], cell["engine"], cell["target"])


def supports_used(cells: list[dict], supports: dict[str, list[float]]) -> dict:
    """Return {suite: {level: {used, not_used}}}: not every suite can use every support."""
    used: dict = {}
    for cell in cells:
        used.setdefault(cell["suite"], {}).setdefault(cell["level"], set()).add(cell["min_support"])
    return {
        suite: {
            level: {
                "used": sorted(values, reverse=True),
                "not_used": sorted(set(supports[level]) - values, reverse=True),
            }
            for level, values in levels.items()
        }
        for suite, levels in used.items()
    }


def key_of(row: dict) -> tuple:
    return tuple(str(row[name]) for name in RUN_KEY)


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def finished_rows(path: Path) -> list[dict]:
    """Return the rows to keep on --resume. A line cut off by a crash is left out."""
    text = path.read_text(encoding="utf-8")
    complete = text[: text.rfind("\n") + 1]
    rows = list(csv.DictReader(complete.splitlines()))
    return [row for row in rows if row["status"] in ("ok", "timeout")]


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def disagreements(rows: list[dict]) -> list[tuple]:
    """Return the (level, dataset, min_count, target) where finished runs found different results."""
    seen: dict[tuple, set] = {}
    for row in rows:
        if row["status"] == "ok":
            key = (row["level"], row["dataset"], row["min_count"], row["target"])
            seen.setdefault(key, set()).add(row["fingerprint"])
    return [key for key, prints in seen.items() if len(prints) > 1]


def environment() -> dict:
    """Describe the machine, for the experimental setup section of the report."""
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        names = [x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    try:
        pyfim = version("pyfim")
    except PackageNotFoundError:
        pyfim = None
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count(),
        "memory_gb": round(memory, 1), "python": platform.python_version(), "pyfim": pyfim,
    }  # fmt: skip


def run(cache: Path, out: Path, config: dict, supports: dict[str, list[float]],
        suites: list[str] | None = None, resume: bool = False) -> list[tuple]:
    """Measure every planned cell and return the disagreements between algorithms."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "benchmark.csv"
    if path.exists() and not resume:
        raise FileExistsError(f"{path} exists: use --resume, or move it away to start again")
    earlier = finished_rows(path) if path.exists() else []
    done = {key_of(row): row["status"] for row in earlier}
    cells = plan(config, supports, suites)
    absent = {f for c in cells if not (f := cache / f"{c['level']}_{c['dataset']}.pkl").is_file()}
    if absent:
        raise FileNotFoundError(f"run src.data.preprocess first, missing: {sorted(map(str, absent))}")
    failed_at: dict[tuple, int] = {}

    rng = random.Random(0)
    schedule = []
    for repeat in range(max((config["suites"][c["suite"]]["repeats"] for c in cells), default=0)):
        batch = [c for c in cells if repeat < config["suites"][c["suite"]]["repeats"]]
        rng.shuffle(batch)
        schedule += [{**c, "repeat": repeat} for c in sorted(batch, key=lambda c: c["step"])]

    running = {cell["suite"] for cell in cells}
    foreign = {key for key in done if key[0] in running} - {key_of(cell) for cell in schedule}
    if foreign:
        raise ValueError(f"{path} was made with other settings, for example {min(foreign)}: "
                         "move it away to start again")

    used = supports_used(cells, supports)
    for suite, levels in used.items():
        for level, values in levels.items():
            print(f"{suite} {level}: min_support {values['used']}, not used {values['not_used']}")
    used = {**read_json(out / "supports_used.json", {}), **used}
    (out / "supports_used.json").write_text(json.dumps(used, indent=2), encoding="utf-8")
    # One entry per session, so a resumed benchmark shows if the machine changed.
    sessions = [*read_json(out / "environment.json", []), environment()]
    (out / "environment.json").write_text(json.dumps(sessions, indent=2), encoding="utf-8")
    deadline = time.monotonic() + 3600 * config.get("run", {}).get("budget_hours", math.inf)

    fresh = path.with_suffix(".tmp")
    with fresh.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(earlier)
    fresh.replace(path)  # in one step, so a crash here cannot lose earlier results

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        for number, cell in enumerate(schedule, 1):
            group = group_of(cell)
            status = done.get(key_of(cell))
            if status is None:
                file = cache / f"{cell['level']}_{cell['dataset']}.pkl"
                # A sample named bench_<size> holds exactly <size> orders.
                row = {**cell, "min_count": min_count_for(cell["min_support"], cell["size"])}
                if cell["step"] >= failed_at.get(group, sys.maxsize):
                    row.update(status="skipped", error="this or an easier cell failed")
                elif time.monotonic() >= deadline:
                    row.update(status="skipped", error="time budget used")
                else:
                    spec = {"path": str(file), **{k: row[k] for k in ("algorithm", "engine", "min_count", "target")}}
                    row.update(run_isolated(spec, **config["limits"]))
                writer.writerow(row)
                f.flush()
                status = row["status"]
                took = f"{row['seconds']:.2f} s" if status == "ok" else status
                print(f"[{number}/{len(schedule)}] {cell['suite']} {cell['level']} {cell['dataset']} "
                      f"{cell['min_support']:.3%} {cell['engine']} {cell['algorithm']} "
                      f"{cell['target']}: {took}", flush=True)
            if status in ("timeout", "failed"):
                failed_at[group] = min(cell["step"], failed_at.get(group, sys.maxsize))
    return disagreements(read_rows(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the frequent itemset algorithms.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--suites", nargs="+", help="default: every suite in the config")
    parser.add_argument("--resume", action="store_true", help="keep finished runs in benchmark.csv")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    unknown = set(args.suites or []) - set(config["suites"])
    if unknown:
        parser.error(f"unknown suites: {', '.join(sorted(unknown))}")
    supports_file = args.output / "supports.json"
    if not supports_file.is_file():
        parser.error(f"{supports_file} not found: run src.experiments.pilot first")
    supports = json.loads(supports_file.read_text(encoding="utf-8"))
    wrong = run(args.cache, args.output, config, supports, args.suites, args.resume)
    if wrong:
        sys.exit(f"ERROR: the algorithms disagree on {wrong}")
    print("All finished runs of the same task found the same result.")


if __name__ == "__main__":
    main()
