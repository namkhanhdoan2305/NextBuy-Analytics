"""Check Apriori on the RQ1 grid (with pyfim verification), mine RQ2 rules, and run RQ3 evaluation.

Usage (from the repository root, after src.data.preprocess):
    python reports/apriori/run_apriori_check.py --cache data/cache
    python reports/apriori/run_apriori_check.py --cache data/cache --section eval
    python reports/apriori/run_apriori_check.py --cache /kaggle/working/cache --section grid

Outputs (written to --output, default results/apriori):
    apriori_check.csv          one row per (level, sample, min_support) with pyfim check
    top_itemsets.csv           top 10 frequent itemsets (size >= 2) with names on bench_20000
    aisle_rules_summary.csv    summary stats for RQ2 rules on full aisle_mine
    aisle_rules_top50.csv      top 50 RQ2 rules by lift with names
    aisle_evaluation_valid.csv full RQ3 grid results on aisle valid split
    aisle_evaluation_test.csv  final RQ3 results on aisle test split (vs popularity baseline)
    work_20000.csv             Apriori internal work counters (candidates, scans) on bench_20000
"""

import argparse
import csv
import gc
import importlib.metadata
import multiprocessing as mp
import platform
import statistics
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from queue import Empty
from typing import NamedTuple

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

# RQ2 & RQ3 settings matching configs/experiments.toml (aisle level)
RQ2_MIN_SUPPORT = 0.01
RQ2_MIN_CONFIDENCE = 0.1
RQ2_MAX_LEN = 3
RQ2_MAX_CONSEQUENT = 1

RQ3_KNOWN_SHARE = 0.5
RQ3_MAX_LEN = 3
RQ3_MIN_SUPPORTS = [0.005, 0.002, 0.001]
RQ3_MIN_CONFIDENCES = [0.02, 0.05, 0.1, 0.2]
RQ3_KS = [5, 10]
RQ3_SELECT_METRIC = "recall"
METRICS = ("hit", "precision", "recall")
RULE_METHODS = ("rules", "rules+popular")

Itemsets = dict[frozenset[int], int]
Case = tuple[tuple[int, ...], frozenset[int]]


class Rule(NamedTuple):
    antecedent: frozenset[int]
    consequent: frozenset[int]
    count: int
    support: float
    confidence: float
    lift: float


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


def label_items(items, names: dict[int, str]) -> str:
    return " + ".join(names.get(i, str(i)) for i in sorted(items))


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
            label = label_items(itemset, names[level])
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


def run_grid(cache: Path, out: Path, timeout: float) -> tuple[bool, bool, int]:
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
        samples = bench_samples(cache, level)
        if not samples:
            print(f"No {level}_bench_*.pkl files found in {cache}", flush=True)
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

                res = run_one(path, support, timeout)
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
        write_csv(out / "apriori_check.csv", check_fields, rows)
        print(f"\nSaved {out / 'apriori_check.csv'}", flush=True)

    top_rows = collect_top_itemsets(cache)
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
        write_csv(out / "top_itemsets.csv", top_fields, top_rows)
        print(f"Saved {out / 'top_itemsets.csv'}", flush=True)

    return any_mismatch, any_failure, len(rows)


# --- RQ2 rules & RQ3 offline recommendation evaluation (aisle level, via Apriori) ---------------


def generate_rules(
    itemsets: Itemsets, n: int, min_confidence: float = 0.0, max_consequent: int = 1
) -> list[Rule]:
    rules: list[Rule] = []
    for itemset, count in itemsets.items():
        for size in range(1, min(max_consequent, len(itemset) - 1) + 1):
            for chosen in combinations(sorted(itemset), size):
                consequent = frozenset(chosen)
                antecedent = itemset - consequent
                confidence = count / itemsets[antecedent]
                if confidence >= min_confidence - 1e-12:
                    lift = confidence * n / itemsets[consequent]
                    rules.append(Rule(antecedent, consequent, count, count / n, confidence, lift))
    rules.sort(key=lambda r: (-r.lift, -r.confidence, -r.count, sorted(r.antecedent), sorted(r.consequent)))
    return rules


def cart_orders(
    products: list[list[int]], aisles: list[list[int]], product_to_aisle: dict[int, int]
) -> list[list[int]]:
    out: list[list[int]] = []
    for basket, kept in zip(products, aisles, strict=True):
        allowed, seen, order = set(kept), set(), []
        for product in basket:
            aisle = product_to_aisle[product]
            if aisle in allowed and aisle not in seen:
                seen.add(aisle)
                order.append(aisle)
        out.append(order)
    return out


def split_basket(basket: list[int], known_share: float) -> Case:
    shown = min(len(basket) - 1, max(1, int(len(basket) * known_share)))
    return tuple(basket[:shown]), frozenset(basket[shown:])


def build_aisle_cases(
    cache: Path, name: str, product_to_aisle: dict[int, int], known_share: float
) -> list[Case]:
    products = load_baskets(cache / f"product_{name}.pkl")
    aisles = load_baskets(cache / f"aisle_{name}.pkl")
    baskets = cart_orders(products, aisles, product_to_aisle)
    return [split_basket(b, known_share) for b in baskets if len(b) >= 2]


def popularity(baskets: list[list[int]]) -> list[int]:
    counts = Counter(item for basket in baskets for item in set(basket))
    return sorted(counts, key=lambda i: (-counts[i], i))


def pad_items(items: list[int], popular: list[int], present: set[int], k: int) -> list[int]:
    out, chosen = list(items), set(items)
    for item in popular:
        if len(out) >= k:
            break
        if item not in present and item not in chosen:
            out.append(item)
            chosen.add(item)
    return out


class RuleRecommender:
    def __init__(self, rules: list[Rule]) -> None:
        self.by_antecedent: dict[frozenset[int], list[tuple[int, float, float]]] = {}
        for r in rules:
            if len(r.consequent) == 1:
                (item,) = r.consequent
                self.by_antecedent.setdefault(r.antecedent, []).append((item, r.confidence, r.lift))
        self.items = set().union(*self.by_antecedent) if self.by_antecedent else set()
        self.longest = max(map(len, self.by_antecedent), default=0)

    def ranked(self, known) -> list[tuple[int, float, float]]:
        present = set(known)
        usable = sorted(present & self.items)
        best: dict[int, tuple[float, float]] = {}
        for size in range(1, min(self.longest, len(usable)) + 1):
            for combo in combinations(usable, size):
                for item, confidence, lift in self.by_antecedent.get(frozenset(combo), ()):
                    if item not in present and (confidence, lift) > best.get(item, (-1.0, -1.0)):
                        best[item] = (confidence, lift)
        return sorted(((i, c, l) for i, (c, l) in best.items()), key=lambda t: (-t[1], -t[2], t[0]))


class Score:
    def __init__(self) -> None:
        self.baskets = self.covered = self.recommended = 0
        self.hit = self.precision = self.recall = 0.0

    def add(self, recommended: list[int], hidden: frozenset[int], k: int) -> None:
        hits = len(hidden.intersection(recommended))
        self.baskets += 1
        self.covered += bool(recommended)
        self.recommended += len(recommended)
        self.hit += hits > 0
        self.precision += hits / k
        self.recall += hits / len(hidden)

    def row(self) -> dict:
        n = self.baskets or 1
        return {
            "baskets": self.baskets,
            **{m: round(getattr(self, m) / n, 5) for m in METRICS},
            "coverage": round(self.covered / n, 5),
            "mean_recommended": round(self.recommended / n, 3),
        }


def score_popular(cases: list[Case], popular: list[int], ks: list[int]) -> dict[int, Score]:
    scores = {k: Score() for k in ks}
    top_k = max(ks)
    for known, hidden in cases:
        top = pad_items([], popular, set(known), top_k)
        for k in ks:
            scores[k].add(top[:k], hidden, k)
    return scores


def score_rules(
    cases: list[Case],
    recommender: RuleRecommender,
    popular: list[int],
    confidences: list[float],
    ks: list[int],
) -> dict[tuple[str, float, int], Score]:
    scores = {(m, c, k): Score() for m in RULE_METHODS for c in confidences for k in ks}
    top_k = max(ks)
    for known, hidden in cases:
        ranked = recommender.ranked(known)
        present = set(known)
        for c in confidences:
            items = [i for i, conf, _ in ranked if conf >= c - 1e-12][:top_k]
            filled = pad_items(items, popular, present, top_k)
            for k in ks:
                scores[("rules", c, k)].add(items[:k], hidden, k)
                scores[("rules+popular", c, k)].add(filled[:k], hidden, k)
    return scores


def choose_best(rows: list[dict], metric: str) -> dict[tuple[str, int], tuple[float, float]]:
    best: dict[tuple[str, int], dict] = {}
    for row in rows:
        if row["method"] not in RULE_METHODS:
            continue
        key = (row["method"], row["k"])
        rank = (row[metric], row["min_support"], row["min_confidence"])
        if key not in best or rank > (best[key][metric], best[key]["min_support"], best[key]["min_confidence"]):
            best[key] = row
    return {key: (row["min_support"], row["min_confidence"]) for key, row in best.items()}


def run_aisle_rules_and_eval(cache: Path, out: Path) -> None:
    from src.algorithms.apriori import apriori

    names = load_baskets(cache / "names.pkl")
    aisle_names = names["aisle"]
    product_to_aisle = names["product_to_aisle"]

    mine = load_baskets(cache / "aisle_mine.pkl")
    n_mine = len(mine)
    popular = popularity(mine)

    lowest_support = min(RQ3_MIN_SUPPORTS)
    print(
        f"\n[RQ2/RQ3] Mining aisle_mine.pkl ({n_mine:,} orders) with Apriori "
        f"at min_support={lowest_support}, max_len={RQ3_MAX_LEN}...",
        flush=True,
    )
    start = time.perf_counter()
    all_itemsets = apriori(mine, lowest_support, max_len=RQ3_MAX_LEN)
    mine_seconds = time.perf_counter() - start
    print(f"  Done: {len(all_itemsets):,} itemsets in {mine_seconds:.2f}s", flush=True)
    del mine

    # --- RQ2: Association rules at min_support=0.01, min_confidence=0.1, max_len=3 ---
    rq2_threshold = min_count(RQ2_MIN_SUPPORT, n_mine)
    rq2_itemsets = {s: c for s, c in all_itemsets.items() if c >= rq2_threshold}
    rules = generate_rules(rq2_itemsets, n_mine, RQ2_MIN_CONFIDENCE, RQ2_MAX_CONSEQUENT)
    by_size = Counter(map(len, rq2_itemsets))
    by_left = Counter(len(r.antecedent) for r in rules)
    lifts = [r.lift for r in rules]
    summary_row = {
        "level": "aisle",
        "algorithm": "apriori",
        "n_baskets": n_mine,
        "min_support": RQ2_MIN_SUPPORT,
        "min_count": rq2_threshold,
        "min_confidence": RQ2_MIN_CONFIDENCE,
        "itemsets_total": len(rq2_itemsets),
        "itemsets_size_1": by_size.get(1, 0),
        "itemsets_size_2": by_size.get(2, 0),
        "itemsets_size_3": by_size.get(3, 0),
        "rules_total": len(rules),
        "rules_1_to_1": by_left.get(1, 0),
        "rules_2_to_1": by_left.get(2, 0),
        "rules_lift_gt_1": sum(1 for r in rules if r.lift > 1.0),
        "max_confidence": round(max((r.confidence for r in rules), default=0.0), 4),
        "max_lift": round(max(lifts, default=0.0), 4),
        "median_lift": round(statistics.median(lifts), 4) if lifts else 0.0,
        "mine_seconds_at_0001": round(mine_seconds, 2),
    }
    write_csv(out / "aisle_rules_summary.csv", list(summary_row.keys()), [summary_row])

    top_rule_rows = [
        {
            "rank": rank,
            "antecedent": label_items(r.antecedent, aisle_names),
            "consequent": label_items(r.consequent, aisle_names),
            "antecedent_ids": " ".join(map(str, sorted(r.antecedent))),
            "consequent_ids": " ".join(map(str, sorted(r.consequent))),
            "count": r.count,
            "support": round(r.support, 6),
            "confidence": round(r.confidence, 4),
            "lift": round(r.lift, 4),
        }
        for rank, r in enumerate(rules[:50], start=1)
    ]
    if top_rule_rows:
        write_csv(out / "aisle_rules_top50.csv", list(top_rule_rows[0].keys()), top_rule_rows)

    print("\n[RQ2] Aisle rules summary (min_support=0.01, min_confidence=0.1, max_len=3):", flush=True)
    for k, v in summary_row.items():
        print(f"  {k}: {v}", flush=True)
    print("\n[RQ2] Top 20 aisle rules by lift:", flush=True)
    for r in top_rule_rows[:20]:
        print(
            f"  {r['rank']:>2}. lift={r['lift']:.4f} conf={r['confidence']:.4f} "
            f"supp={r['support']:.6f} ({r['count']:>7,})  {r['antecedent']} -> {r['consequent']}",
            flush=True,
        )

    # --- RQ3: Offline recommendation evaluation at aisle level ---
    ks = sorted(RQ3_KS)
    confidences = sorted(RQ3_MIN_CONFIDENCES)
    supports = sorted(RQ3_MIN_SUPPORTS)

    def make_recommender(support: float) -> tuple[RuleRecommender, int]:
        threshold = min_count(support, n_mine)
        kept = {s: c for s, c in all_itemsets.items() if c >= threshold}
        gen = generate_rules(kept, n_mine, confidences[0], max_consequent=1)
        return RuleRecommender(gen), len(gen)

    def rows_for(split_name: str, cases: list[Case], grid: dict[float, list[float]]) -> list[dict]:
        base = {"level": "aisle", "split": split_name}
        out_rows = [
            {
                **base,
                "method": "popular",
                "min_support": "",
                "min_confidence": "",
                "k": k,
                "rules": "",
                **s.row(),
            }
            for k, s in score_popular(cases, popular, ks).items()
        ]
        for support, cs in sorted(grid.items()):
            rec, n_rules = make_recommender(support)
            confs_seen = [conf for vals in rec.by_antecedent.values() for _, conf, _ in vals]
            rules_at = {c: sum(conf >= c - 1e-12 for conf in confs_seen) for c in cs}
            for (method, c, k), s in score_rules(cases, rec, popular, cs, ks).items():
                out_rows.append(
                    {
                        **base,
                        "method": method,
                        "min_support": support,
                        "min_confidence": c,
                        "k": k,
                        "rules": rules_at[c],
                        **s.row(),
                    }
                )
            print(f"  [RQ3] {split_name}: min_support={support} done ({n_rules:,} rules at c={cs[0]})", flush=True)
        return out_rows

    print("\n[RQ3] Evaluating valid split...", flush=True)
    valid_cases = build_aisle_cases(cache, "valid", product_to_aisle, RQ3_KNOWN_SHARE)
    print(f"  valid baskets (len >= 2): {len(valid_cases):,}", flush=True)
    valid_rows = rows_for("valid", valid_cases, {s: confidences for s in supports})
    del valid_cases

    chosen = choose_best(valid_rows, RQ3_SELECT_METRIC)
    test_grid: dict[float, list[float]] = {}
    for support, c in chosen.values():
        test_grid.setdefault(support, [])
        if c not in test_grid[support]:
            test_grid[support].append(c)

    print("\n[RQ3] Chosen settings on valid (by recall):", flush=True)
    for (method, k), (s, c) in sorted(chosen.items()):
        match = next(
            r
            for r in valid_rows
            if r["method"] == method and r["k"] == k and r["min_support"] == s and r["min_confidence"] == c
        )
        print(
            f"  {method:13} K={k:<2} s={s:<5} c={c:<4} rules={match['rules']:<6} "
            f"hit={match['hit']:.5f} prec={match['precision']:.5f} "
            f"rec={match['recall']:.5f} cov={match['coverage']:.5f} "
            f"mean_rec={match['mean_recommended']:.3f}",
            flush=True,
        )

    print("\n[RQ3] Evaluating test split...", flush=True)
    test_cases = build_aisle_cases(cache, "test", product_to_aisle, RQ3_KNOWN_SHARE)
    print(f"  test baskets (len >= 2): {len(test_cases):,}", flush=True)
    test_rows = [
        row
        for row in rows_for("test", test_cases, {s: sorted(cs) for s, cs in test_grid.items()})
        if row["method"] == "popular"
        or chosen.get((row["method"], row["k"])) == (row["min_support"], row["min_confidence"])
    ]

    eval_fields = [
        "level",
        "split",
        "method",
        "min_support",
        "min_confidence",
        "k",
        "rules",
        "baskets",
        "hit",
        "precision",
        "recall",
        "coverage",
        "mean_recommended",
    ]
    write_csv(out / "aisle_evaluation_valid.csv", eval_fields, valid_rows)
    write_csv(out / "aisle_evaluation_test.csv", eval_fields, test_rows)

    print("\n[RQ3] Final test results (aisle):", flush=True)
    for row in test_rows:
        setting = "-" if row["method"] == "popular" else f"s={row['min_support']} c={row['min_confidence']}"
        print(
            f"  {row['method']:13} K={row['k']:<2} {setting:14} rules={str(row['rules']):<6} "
            f"hit={row['hit']:.5f} prec={row['precision']:.5f} "
            f"rec={row['recall']:.5f} cov={row['coverage']:.5f} "
            f"mean_rec={row['mean_recommended']:.3f}",
            flush=True,
        )
    print(f"\nSaved {out / 'aisle_rules_summary.csv'}", flush=True)
    print(f"Saved {out / 'aisle_rules_top50.csv'}", flush=True)
    print(f"Saved {out / 'aisle_evaluation_valid.csv'}", flush=True)
    print(f"Saved {out / 'aisle_evaluation_test.csv'}", flush=True)


def run_work(cache: Path, out: Path) -> int:
    from src.algorithms.apriori import mine

    fields = [
        "level",
        "sample",
        "min_support",
        "min_count",
        "seconds",
        "itemsets",
        "longest",
        "candidates",
        "scans",
    ]
    rows: list[dict] = []
    print("\n[Work] Counting Apriori candidates and scans on bench_20000 (origin/main interface):", flush=True)
    for level, supports in SUPPORTS.items():
        path = cache / f"{level}_bench_20000.pkl"
        if not path.is_file():
            print(f"Skipping work counters for {level}: {path} not found", flush=True)
            continue
        baskets = load_baskets(path)
        n = len(baskets)
        for support in supports:
            mc = min_count(support, n)
            work: Counter = Counter()
            start = time.perf_counter()
            result = mine(baskets, mc, work)
            elapsed = time.perf_counter() - start
            row = {
                "level": level,
                "sample": n,
                "min_support": support,
                "min_count": mc,
                "seconds": round(elapsed, 4),
                "itemsets": len(result),
                "longest": max(map(len, result), default=0),
                "candidates": work["candidates"],
                "scans": work["scans"],
            }
            rows.append(row)
            print(
                f"  {level:7} n={n:<6} s={support:<6} mc={mc:<5} "
                f"sec={row['seconds']:<7} items={row['itemsets']:<6} "
                f"longest={row['longest']} candidates={row['candidates']:<7} scans={row['scans']}",
                flush=True,
            )
    if rows:
        write_csv(out / "work_20000.csv", fields, rows)
        print(f"Saved {out / 'work_20000.csv'}", flush=True)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Apriori exactness, RQ2 rules, RQ3 evaluation, and work counters.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "apriori")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--section", choices=("all", "grid", "eval", "work"), default="all")
    args = parser.parse_args()

    print(
        f"Python {platform.python_version()} | "
        f"polars {_pkg_version('polars')} | "
        f"pyfim {_pkg_version('pyfim')} | "
        f"psutil {_pkg_version('psutil')}",
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)

    any_mismatch = False
    any_failure = False
    grid_rows = 0
    work_rows = 0

    if args.section in ("all", "grid"):
        any_mismatch, any_failure, grid_rows = run_grid(args.cache, args.output, args.timeout)

    if args.section in ("all", "eval"):
        run_aisle_rules_and_eval(args.cache, args.output)

    if args.section in ("all", "work"):
        work_rows = run_work(args.cache, args.output)

    if any_mismatch:
        print("PYFIM MISMATCH DETECTED.", flush=True)
        sys.exit(2)
    if any_failure:
        print("SOME RUNS FAILED OR TIMED OUT.", flush=True)
        sys.exit(1)
    if args.section == "grid" and grid_rows == 0:
        print("No benchmark files processed.", flush=True)
        sys.exit(1)
    if args.section == "work" and work_rows == 0:
        print("No bench_20000 files processed.", flush=True)
        sys.exit(1)
    print("\nALL REQUESTED SECTIONS COMPLETED CLEANLY.", flush=True)


if __name__ == "__main__":
    main()
