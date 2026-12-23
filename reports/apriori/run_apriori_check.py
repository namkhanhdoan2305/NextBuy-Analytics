"""Run Apriori on every RQ1 benchmark setting, verify against pyfim, and summarize top itemsets.

Usage (from the repository root, after src.data.preprocess):
    python reports/apriori/run_apriori_check.py --cache data/cache
    python reports/apriori/run_apriori_check.py --cache /kaggle/working/cache --timeout 600

Outputs (written to --output, default results/apriori):
    apriori_check.csv   one row per (level, sample, min_support)
    top_itemsets.csv    top 10 frequent itemsets (size >= 2) with names on bench_20000
"""

import argparse
import csv
import gc
import importlib.metadata
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path
from queue import Empty

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.algorithms import min_count  # noqa: E402
from src.data.preprocess import KAGGLE_OUTPUT, load_baskets  # noqa: E402

SUPPORTS = {
    "aisle": [0.05, 0.02, 0.01, 0.005],
    "product": [0.01, 0.005, 0.002, 0.001],
}
TOP_SETTINGS = (
    ("aisle", 20_000, 0.05),
    ("product", 20_000, 0.005),
)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _read_linux_memory_mb() -> tuple[float | None, float | None]:
    """Return (VmRSS, VmHWM) in MiB on Linux, or (None, None) elsewhere."""
    try:
        text = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        return None, None
    values: dict[str, float] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            values[key] = int(rest.split()[0]) / 1024
    return values.get("VmRSS"), values.get("VmHWM")


def _child(path: str, min_support: float, queue) -> None:
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.algorithms import min_count as mc_fn
        from src.algorithms.apriori import apriori
        from src.data.preprocess import load_baskets as load_fn

        try:
            import psutil
        except ImportError:
            psutil = None

        baskets = load_fn(path)
        gc.collect()

        proc = psutil.Process() if psutil is not None else None
        base_mb: float | None = None
        if sys.platform.startswith("linux"):
            base_mb, _ = _read_linux_memory_mb()
        if base_mb is None and proc is not None:
            base_mb = proc.memory_info().rss / (1024 * 1024)

        start = time.perf_counter()
        result = apriori(baskets, min_support)
        seconds = time.perf_counter() - start

        peak_mb: float | None = None
        if sys.platform == "win32" and proc is not None:
            mem = proc.memory_info()
            peak_wset = getattr(mem, "peak_wset", None)
            if peak_wset is not None:
                peak_mb = peak_wset / (1024 * 1024)
        elif sys.platform.startswith("linux"):
            _, peak_mb = _read_linux_memory_mb()

        pyfim_match = ""
        try:
            import fim
        except ImportError:
            pass
        else:
            threshold = mc_fn(min_support, len(baskets))
            expected = {
                frozenset(s): c
                for s, c in fim.apriori(
                    [sorted(set(b)) for b in baskets],
                    target="s",
                    supp=-threshold,
                    zmin=1,
                )
            }
            pyfim_match = "YES" if result == expected else "NO"

        queue.put(
            {
                "status": "ok",
                "seconds": round(seconds, 4),
                "itemsets": len(result),
                "longest": max(map(len, result), default=0),
                "base_mb": round(base_mb, 1) if base_mb is not None else "",
                "peak_mb": round(peak_mb, 1) if peak_mb is not None else "",
                "pyfim_match": pyfim_match,
                "error": "",
            }
        )
    except BaseException as exc:
        queue.put({"status": "error", "error": f"{type(exc).__name__}: {exc}"})


def run_one(path: Path, min_support: float, timeout: float) -> dict:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_child, args=(str(path), min_support, queue), daemon=True)
    proc.start()
    deadline = time.monotonic() + timeout
    result = None
    while result is None:
        try:
            result = queue.get(timeout=0.5)
        except Empty:
            if not proc.is_alive():
                try:
                    result = queue.get(timeout=1.0)
                except Empty:
                    result = {"status": "error", "error": f"process exited with code {proc.exitcode}"}
            elif time.monotonic() > deadline:
                result = {"status": "timeout", "error": f"exceeded {timeout}s"}
    proc.join(timeout=10)
    if proc.is_alive():
        proc.kill()
        proc.join()
    return result


def bench_samples(cache: Path, level: str) -> dict[int, Path]:
    found = {int(p.stem.rsplit("_", 1)[1]): p for p in cache.glob(f"{level}_bench_*.pkl")}
    return dict(sorted(found.items()))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_top_itemsets(cache: Path) -> list[dict]:
    from src.algorithms.apriori import apriori

    names_path = cache / "names.pkl"
    if not names_path.is_file():
        print(f"Skipping top_itemsets: {names_path} not found", flush=True)
        return []
    names = load_baskets(names_path)
    top_rows: list[dict] = []
    for level, size, support in TOP_SETTINGS:
        path = cache / f"{level}_bench_{size}.pkl"
        if not path.is_file():
            print(f"Skipping top_itemsets for {level} {size}: {path} not found", flush=True)
            continue
        baskets = load_baskets(path)
        n = len(baskets)
        start = time.perf_counter()
        result = apriori(baskets, support)
        elapsed = time.perf_counter() - start
        larger = sorted((s for s in result if len(s) >= 2), key=lambda s: (-result[s], sorted(s)))
        print(
            f"\nTop 10 {level} (n={n:,}, min_support={support}, "
            f"{len(result):,} itemsets, {elapsed:.2f}s):",
            flush=True,
        )
        for rank, itemset in enumerate(larger[:10], start=1):
            label = " + ".join(names[level][i] for i in sorted(itemset))
            count = result[itemset]
            sup = count / n
            print(f"  {rank:>2}. {sup:.4f} ({count:>5,})  {label}", flush=True)
            top_rows.append(
                {
                    "level": level,
                    "sample": n,
                    "min_support": support,
                    "rank": rank,
                    "itemset": label,
                    "ids": " ".join(str(i) for i in sorted(itemset)),
                    "size": len(itemset),
                    "count": count,
                    "support": round(sup, 6),
                }
            )
    return top_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Apriori on the RQ1 benchmark grid.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "apriori")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    print(
        f"Python {platform.python_version()} | "
        f"polars {_pkg_version('polars')} | "
        f"pyfim {_pkg_version('pyfim')} | "
        f"psutil {_pkg_version('psutil')}",
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)

    check_fields = [
        "level",
        "sample",
        "min_support",
        "min_count",
        "status",
        "seconds",
        "itemsets",
        "longest",
        "base_mb",
        "peak_mb",
        "pyfim_match",
        "error",
    ]
    rows: list[dict] = []
    any_mismatch = False
    any_failure = False

    for level, supports in SUPPORTS.items():
        samples = bench_samples(args.cache, level)
        if not samples:
            print(f"No {level}_bench_*.pkl files found in {args.cache}", flush=True)
            continue
        failed_bounds: list[tuple[int, float]] = []
        for size, path in samples.items():
            for support in supports:
                mc = min_count(support, size)
                if any(size >= fs and support <= fsup for fs, fsup in failed_bounds):
                    row = {
                        "level": level,
                        "sample": size,
                        "min_support": support,
                        "min_count": mc,
                        "status": "skipped",
                        "seconds": "",
                        "itemsets": "",
                        "longest": "",
                        "base_mb": "",
                        "peak_mb": "",
                        "pyfim_match": "",
                        "error": "",
                    }
                    rows.append(row)
                    print(f"{level:7} n={size:<7} s={support:<6} status=skipped", flush=True)
                    continue

                res = run_one(path, support, args.timeout)
                if res["status"] in ("timeout", "error"):
                    failed_bounds.append((size, support))
                    any_failure = True
                if res.get("pyfim_match") == "NO":
                    any_mismatch = True

                row = {
                    "level": level,
                    "sample": size,
                    "min_support": support,
                    "min_count": mc,
                    "status": res["status"],
                    "seconds": res.get("seconds", ""),
                    "itemsets": res.get("itemsets", ""),
                    "longest": res.get("longest", ""),
                    "base_mb": res.get("base_mb", ""),
                    "peak_mb": res.get("peak_mb", ""),
                    "pyfim_match": res.get("pyfim_match", ""),
                    "error": res.get("error", ""),
                }
                rows.append(row)
                print(
                    f"{level:7} n={size:<7} s={support:<6} status={row['status']:<7} "
                    f"sec={str(row['seconds']):<8} items={str(row['itemsets']):<7} "
                    f"longest={str(row['longest']):<3} base_mb={str(row['base_mb']):<7} "
                    f"peak_mb={str(row['peak_mb']):<7} pyfim={row['pyfim_match']} {row['error']}",
                    flush=True,
                )

    if rows:
        write_csv(args.output / "apriori_check.csv", check_fields, rows)
        print(f"\nSaved {args.output / 'apriori_check.csv'}", flush=True)

    top_rows = collect_top_itemsets(args.cache)
    if top_rows:
        top_fields = [
            "level",
            "sample",
            "min_support",
            "rank",
            "itemset",
            "ids",
            "size",
            "count",
            "support",
        ]
        write_csv(args.output / "top_itemsets.csv", top_fields, top_rows)
        print(f"\nSaved {args.output / 'top_itemsets.csv'}", flush=True)

    if any_mismatch:
        print("PYFIM MISMATCH DETECTED.", flush=True)
        sys.exit(2)
    if any_failure:
        print("SOME RUNS FAILED OR TIMED OUT.", flush=True)
        sys.exit(1)
    if not rows:
        print("No benchmark files processed.", flush=True)
        sys.exit(1)
    print("ALL RUNS COMPLETED CLEANLY.", flush=True)


if __name__ == "__main__":
    main()
