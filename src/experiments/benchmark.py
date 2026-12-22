"""RQ1: how runtime and memory grow with the number of baskets and as min_support falls.

Usage (from the repository root, after src.data.preprocess):
    python -m src.experiments.benchmark
    python -m src.experiments.benchmark --pilot     # smallest sample, one repeat: a quick check
    python -m src.experiments.benchmark --algorithms fpgrowth --levels aisle --sizes 20000 50000

Settings are in configs/experiments.toml, section [benchmark]. Each run (level, algorithm,
sample, min_support, repeat) happens in a fresh process, so
    - no run leaves memory or warm caches behind for the next one,
    - a run that exceeds timeout_seconds is killed and recorded as "timeout",
    - the peak memory belongs to that run alone.

Output in <output>:
    benchmark.csv          one row per run, written as each run ends, so a crash keeps the rest
    benchmark_summary.csv  median over repeats of each (level, algorithm, sample, min_support)

`seconds` covers mining only, not loading. Memory is read from /proc/self/status, so it is
measured on Linux (Kaggle) only; elsewhere those columns are empty. base_mb is the resident
memory after loading the baskets, peak_mb the peak while mining, extra_mb their difference.
The kernel's peak counter is reset after loading; where that is refused (peak_reset False),
a loading peak above the mining peak would hide the latter.

Different algorithms that finish on the same input must find the same number of itemsets;
the script ends with a warning for every input where they do not.
"""

import csv
import gc
import multiprocessing as mp
import statistics
import time
from pathlib import Path
from queue import Empty

from src.algorithms import NAMES, available, load, min_count
from src.data.preprocess import load_baskets
from src.experiments.common import LEVELS, load_config, parser, write_csv

COLUMNS = (
    "level", "algorithm", "sample", "min_support", "min_count", "repeat", "status",
    "seconds", "itemsets", "longest", "base_mb", "peak_mb", "extra_mb", "peak_reset", "error",
)


# --- One run, in its own process ---------------------------------------------------------------


def _memory_mb() -> tuple[float | None, float | None]:
    """(current, peak) resident memory of this process in MiB, or (None, None) off Linux."""
    try:
        text = Path("/proc/self/status").read_text()
    except OSError:
        return None, None
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            values[key] = int(rest.split()[0]) / 1024
    return values.get("VmRSS"), values.get("VmHWM")


def _reset_peak() -> bool:
    """Set the kernel's peak memory counter to the current memory; False where refused."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


def _child(algorithm: str, path: str, min_support: float, queue) -> None:
    try:
        baskets = load_baskets(path)
        miner = load(algorithm)
        gc.collect()
        reset = _reset_peak()
        base, _ = _memory_mb()
        start = time.perf_counter()
        itemsets = miner(baskets, min_support)
        seconds = time.perf_counter() - start
        _, peak = _memory_mb()
        memory = {}
        if base is not None and peak is not None:
            memory = {"base_mb": round(base, 1), "peak_mb": round(peak, 1), "extra_mb": round(peak - base, 1)}
        queue.put(
            {
                "status": "ok",
                "seconds": round(seconds, 4),
                "itemsets": len(itemsets),
                "longest": max(map(len, itemsets), default=0),
                "peak_reset": reset,
                **memory,
            }
        )
    except BaseException as e:  # MemoryError too: report it rather than die silently
        queue.put({"status": "error", "error": f"{type(e).__name__}: {e}"})


def run_one(algorithm: str, path: Path, min_support: float, timeout: float) -> dict:
    """Mine `path` once in a fresh process; return the measurements or the reason it failed."""
    ctx = mp.get_context("spawn")  # a clean interpreter, the same on Linux and Windows
    queue = ctx.Queue()
    proc = ctx.Process(target=_child, args=(algorithm, str(path), min_support, queue), daemon=True)
    proc.start()
    deadline = time.monotonic() + timeout
    result = None
    while result is None:
        try:
            result = queue.get(timeout=0.5)
        except Empty:
            if not proc.is_alive():
                try:  # it may have answered just before exiting
                    result = queue.get(timeout=1)
                except Empty:
                    hint = " (killed: out of memory?)" if proc.exitcode == -9 else ""
                    result = {"status": "error", "error": f"process exited with code {proc.exitcode}{hint}"}
            elif time.monotonic() > deadline:
                result = {"status": "timeout"}
    proc.join(timeout=10)
    if proc.is_alive():
        proc.kill()
        proc.join()
    return result


# --- The whole grid ------------------------------------------------------------------------------


def bench_samples(cache: Path, level: str) -> dict[int, Path]:
    """{sample size: file} of the benchmark samples in the cache, smallest first."""
    found = {int(p.stem.rsplit("_", 1)[1]): p for p in cache.glob(f"{level}_bench_*.pkl")}
    return dict(sorted(found.items()))


def usable_algorithms(names: list[str]) -> list[str]:
    ready = available()
    kept = [n for n in names if ":" in n or n in ready]
    for name in names:
        if name not in kept:
            note = "not written yet" if name in NAMES else "unknown"
            print(f"skip algorithm {name}: {note} (src/algorithms/{name}.py)")
    return kept


def summarise(rows: list[dict]) -> list[dict]:
    """Median over repeats of the ok runs, plus how many runs ended in each status."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["level"], row["algorithm"], row["sample"], row["min_support"]), []).append(row)
    out = []
    for (level, algorithm, sample, support), runs in groups.items():
        ok = [r for r in runs if r["status"] == "ok"]
        summary = {"level": level, "algorithm": algorithm, "sample": sample, "min_support": support,
                   "runs": len(runs), "ok": len(ok)}
        for column in ("seconds", "extra_mb", "peak_mb"):
            values = [r[column] for r in ok if r.get(column) is not None]
            summary[f"median_{column}"] = statistics.median(values) if values else None
        summary["itemsets"] = ok[0]["itemsets"] if ok else None
        summary["status"] = "ok" if ok else runs[0]["status"]
        out.append(summary)
    return out


def mismatches(rows: list[dict]) -> list[str]:
    """Inputs where algorithms that finished disagree on the number of itemsets."""
    found: dict[tuple, dict[str, int]] = {}
    for row in rows:
        if row["status"] == "ok":
            key = (row["level"], row["sample"], row["min_support"])
            found.setdefault(key, {})[row["algorithm"]] = row["itemsets"]
    return [f"{key}: {counts}" for key, counts in found.items() if len(set(counts.values())) > 1]


def run(cache: Path, out: Path, config: dict, pilot: bool = False, sizes: list[int] | None = None) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    algorithms = usable_algorithms(config["algorithms"])
    repeats = 1 if pilot else config["repeats"]
    rows: list[dict] = []

    with (out / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for level in config["levels"]:
            if level not in LEVELS:
                raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")
            samples = bench_samples(cache, level)
            if sizes:
                samples = {n: p for n, p in samples.items() if n in sizes}
            if pilot:
                samples = dict(list(samples.items())[:1])
            if not samples:
                print(f"skip level {level}: no {level}_bench_*.pkl in {cache}")
                continue
            supports = sorted(config["min_supports"][level], reverse=True)
            for algorithm in algorithms:
                failed: list[tuple[int, float]] = []
                for size, path in samples.items():
                    for support in supports:
                        base = {"level": level, "algorithm": algorithm, "sample": size,
                                "min_support": support, "min_count": min_count(support, size)}
                        if any(size >= s and support <= p for s, p in failed):
                            row = {**base, "repeat": 0, "status": "skipped"}
                            rows.append(row)
                            writer.writerow(row)
                            continue
                        for repeat in range(repeats):
                            row = {**base, "repeat": repeat,
                                   **run_one(algorithm, path, support, config["timeout_seconds"])}
                            rows.append(row)
                            writer.writerow(row)
                            f.flush()
                            shown = f"{row['seconds']:.2f}s, {row['itemsets']:,} itemsets" if row["status"] == "ok" else row["status"]
                            print(f"{level:7} {algorithm:10} n={size:>7,} s={support:<7} #{repeat}: {shown}")
                            if row["status"] != "ok":
                                failed.append((size, support))
                                break

    write_csv(out / "benchmark_summary.csv", summarise(rows))
    for problem in mismatches(rows):
        print(f"WARNING: algorithms disagree on {problem}")
    return rows


def main() -> None:
    p = parser("RQ1: benchmark the frequent itemset algorithms.")
    p.add_argument("--pilot", action="store_true", help="smallest sample and one repeat only")
    p.add_argument("--algorithms", nargs="+", help="override the config")
    p.add_argument("--levels", nargs="+", choices=LEVELS, help="override the config")
    p.add_argument("--sizes", nargs="+", type=int, help="sample sizes to run (default: all)")
    args = p.parse_args()
    config = load_config(args.config, "benchmark")
    if args.algorithms:
        config["algorithms"] = args.algorithms
    if args.levels:
        config["levels"] = args.levels
    run(args.cache, args.output, config, pilot=args.pilot, sizes=args.sizes)
    print(f"results written to {args.output}")


if __name__ == "__main__":
    main()
