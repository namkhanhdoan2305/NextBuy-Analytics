"""RQ3: do the mined rules predict the rest of a basket? Offline evaluation on valid and test.

Usage (from the repository root, after src.data.preprocess):
    python -m src.experiments.evaluate
    python -m src.experiments.evaluate --levels aisle

Settings are in configs/experiments.toml, section [evaluation]. For each basket of valid or
test with at least 2 items at that level:
    1. Put its items in cart order. Products keep add-to-cart order; an aisle takes the place
       of its first product in the cart.
    2. Show the first known_share of them (at least 1, at most all but 1): X. Hide the rest: Y.
    3. Each method ranks items not in X; its first K are the recommendations R.
    4. hit@K = 1 if R and Y share an item, precision@K = |R & Y| / K, recall@K = |R & Y| / |Y|,
       f1@K = 2 * precision * recall / (precision + recall), or 0 without a hit; all computed
       per basket, then averaged over baskets (so f1 is not the f1 of the averages). Precision
       divides by K even when a method returns fewer items.

Methods:
    rules          rules X' -> {c} with X' inside X and c not in X; c is scored by the best
                   confidence among them (ties: lift). It can return fewer than K items, or
                   none: "coverage" is the share of baskets where it returns at least one.
    rules+popular  the same list, filled up to K with the most frequent items of `mine`
    popular        the K most frequent items of `mine` that are not in X: the baseline

Rules come from `mine` only, with single-item consequents. Each method picks, for each K, the
(min_support, min_confidence) pair of the grid with the best `select_metric` on valid. Test is
then run once, with those pairs only.

Itemsets are mined once per level at the lowest min_support of the grid. Those of a higher
min_support are the ones whose count reaches its threshold: counts are exact, so this gives
what mining at that support would.

Output in <output>:
    evaluation_valid.csv   every grid point on valid
    evaluation_test.csv    the chosen settings on test, and the baseline
"""

import time
from collections import Counter
from itertools import combinations
from pathlib import Path

from src.algorithms import load, min_count
from src.data.preprocess import load_baskets
from src.experiments.common import LEVELS, load_config, parser, write_csv
from src.experiments.rules import Rule, generate_rules

METRICS = ("hit", "precision", "recall", "f1")
RULE_METHODS = ("rules", "rules+popular")
Case = tuple[tuple[int, ...], frozenset[int]]  # (shown items in cart order, hidden items)


# --- Building the test cases ---------------------------------------------------------------------


def cart_orders(products: list[list[int]], aisles: list[list[int]], product_to_aisle: dict[int, int]) -> list[list[int]]:
    """Each aisle basket in cart order: an aisle comes in with its first product.

    Row i of `products` and `aisles` is the same order (see src.data.preprocess); aisles not in
    the aisle basket (excluded ones) are left out.
    """
    out = []
    for basket, kept in zip(products, aisles, strict=True):
        allowed, seen, order = set(kept), set(), []
        for product in basket:
            aisle = product_to_aisle[product]
            if aisle in allowed and aisle not in seen:
                seen.add(aisle)
                order.append(aisle)
        out.append(order)
    return out


def split(basket: list[int], known_share: float) -> Case:
    """(first items, the rest) of a basket with at least 2 items."""
    shown = min(len(basket) - 1, max(1, int(len(basket) * known_share)))
    return tuple(basket[:shown]), frozenset(basket[shown:])


def build_cases(cache: Path, name: str, level: str, product_to_aisle: dict[int, int], known_share: float) -> list[Case]:
    products = load_baskets(cache / f"product_{name}.pkl")
    if level == "product":
        baskets = products
    else:
        baskets = cart_orders(products, load_baskets(cache / f"aisle_{name}.pkl"), product_to_aisle)
    return [split(b, known_share) for b in baskets if len(b) >= 2]


# --- Recommenders --------------------------------------------------------------------------------


class RuleRecommender:
    """Scores the items that rules with a single-item consequent add to a partial basket."""

    def __init__(self, rules: list[Rule]) -> None:
        self.by_antecedent: dict[frozenset[int], list[tuple[int, float, float]]] = {}
        for r in rules:
            if len(r.consequent) == 1:
                (item,) = r.consequent
                self.by_antecedent.setdefault(r.antecedent, []).append((item, r.confidence, r.lift))
        self.items = set().union(*self.by_antecedent) if self.by_antecedent else set()
        self.longest = max(map(len, self.by_antecedent), default=0)

    def ranked(self, known) -> list[tuple[int, float, float]]:
        """(item, confidence, lift) of every item a rule adds to `known`, best first."""
        present = set(known)
        usable = sorted(present & self.items)
        best: dict[int, tuple[float, float]] = {}
        for size in range(1, min(self.longest, len(usable)) + 1):
            for combo in combinations(usable, size):
                for item, confidence, lift in self.by_antecedent.get(frozenset(combo), ()):
                    if item not in present and (confidence, lift) > best.get(item, (-1.0, -1.0)):
                        best[item] = (confidence, lift)
        return sorted(((i, c, l) for i, (c, l) in best.items()), key=lambda t: (-t[1], -t[2], t[0]))


def popularity(baskets: list[list[int]]) -> list[int]:
    """Items by how many baskets hold them, most first (ties by id)."""
    counts = Counter(item for basket in baskets for item in set(basket))
    return sorted(counts, key=lambda i: (-counts[i], i))


def pad(items: list[int], popular: list[int], present: set[int], k: int) -> list[int]:
    """`items` filled up to `k` with the most popular items not already present or chosen."""
    out, chosen = list(items), set(items)
    for item in popular:
        if len(out) >= k:
            break
        if item not in present and item not in chosen:
            out.append(item)
            chosen.add(item)
    return out


# --- Scoring -------------------------------------------------------------------------------------


class Score:
    """Running averages of the metrics over baskets."""

    def __init__(self) -> None:
        self.baskets = self.covered = self.recommended = 0
        self.hit = self.precision = self.recall = self.f1 = 0.0

    def add(self, recommended: list[int], hidden: frozenset[int], k: int) -> None:
        hits = len(hidden.intersection(recommended))
        precision, recall = hits / k, hits / len(hidden)
        self.baskets += 1
        self.covered += bool(recommended)
        self.recommended += len(recommended)
        self.hit += hits > 0
        self.precision += precision
        self.recall += recall
        if hits:
            self.f1 += 2 * precision * recall / (precision + recall)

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
    for known, hidden in cases:
        top = pad([], popular, set(known), max(ks))
        for k in ks:
            scores[k].add(top[:k], hidden, k)
    return scores


def score_rules(cases: list[Case], recommender: RuleRecommender, popular: list[int],
                confidences: list[float], ks: list[int]) -> dict[tuple[str, float, int], Score]:
    """Scores of both rule methods for every (min_confidence, K), from one ranking per basket.

    The rules kept at a higher min_confidence are a subset of those at a lower one, and an item's
    best rule either passes the threshold or none of its rules do, so filtering the ranking by
    confidence gives the same list as rebuilding it from the filtered rules.
    """
    scores = {(m, c, k): Score() for m in RULE_METHODS for c in confidences for k in ks}
    top = max(ks)
    for known, hidden in cases:
        ranked = recommender.ranked(known)
        present = set(known)
        for c in confidences:
            items = [i for i, conf, _ in ranked if conf >= c - 1e-12][:top]
            filled = pad(items, popular, present, top)
            for k in ks:
                scores[("rules", c, k)].add(items[:k], hidden, k)
                scores[("rules+popular", c, k)].add(filled[:k], hidden, k)
    return scores


# --- The experiment ------------------------------------------------------------------------------


def choose(rows: list[dict], metric: str) -> dict[tuple[str, int], tuple[float, float]]:
    """{(method, K): (min_support, min_confidence)} with the best `metric` on valid.

    Ties go to the higher thresholds: fewer rules for the same quality.
    """
    best: dict[tuple[str, int], dict] = {}
    for row in rows:
        if row["method"] not in RULE_METHODS:
            continue
        key = (row["method"], row["k"])
        rank = (row[metric], row["min_support"], row["min_confidence"])
        if key not in best or rank > (best[key][metric], best[key]["min_support"], best[key]["min_confidence"]):
            best[key] = row
    return {key: (row["min_support"], row["min_confidence"]) for key, row in best.items()}


def evaluate_level(cache: Path, level: str, config: dict, product_to_aisle: dict[int, int]) -> tuple[list[dict], list[dict]]:
    """(valid rows, test rows) for one level."""
    ks, confidences = sorted(config["ks"]), sorted(config["min_confidences"])
    supports = sorted(config["min_supports"][level])

    mine = load_baskets(cache / f"{level}_mine.pkl")
    n = len(mine)
    popular = popularity(mine)
    start = time.perf_counter()
    itemsets = load(config["algorithm"])(mine, supports[0], config["max_len"])
    print(f"{level}: {len(itemsets):,} itemsets at min_support {supports[0]} in {time.perf_counter() - start:.1f}s")
    del mine

    def recommender(support: float) -> tuple[RuleRecommender, int]:
        threshold = min_count(support, n)
        kept = {s: c for s, c in itemsets.items() if c >= threshold}
        rules = generate_rules(kept, n, confidences[0], max_consequent=1)
        return RuleRecommender(rules), len(rules)

    def rows_for(name: str, cases: list[Case], grid: dict[float, list[float]]) -> list[dict]:
        base = {"level": level, "split": name}
        rows = [{**base, "method": "popular", "min_support": None, "min_confidence": None, "k": k,
                 "rules": None, **s.row()} for k, s in score_popular(cases, popular, ks).items()]
        for support, cs in sorted(grid.items()):
            rec, n_rules = recommender(support)
            confidences_seen = [conf for v in rec.by_antecedent.values() for _, conf, _ in v]
            rules_at = {c: sum(conf >= c - 1e-12 for conf in confidences_seen) for c in cs}
            for (method, c, k), s in score_rules(cases, rec, popular, cs, ks).items():
                rows.append({**base, "method": method, "min_support": support, "min_confidence": c, "k": k,
                             "rules": rules_at[c], **s.row()})
            print(f"  {name}: min_support {support} done ({n_rules:,} rules at confidence {cs[0]})")
        return rows

    valid_cases = build_cases(cache, "valid", level, product_to_aisle, config["known_share"])
    valid = rows_for("valid", valid_cases, {s: confidences for s in supports})
    del valid_cases

    chosen = choose(valid, config["select_metric"])
    grid: dict[float, list[float]] = {}
    for support, c in chosen.values():
        grid.setdefault(support, [])
        if c not in grid[support]:
            grid[support].append(c)
    test_cases = build_cases(cache, "test", level, product_to_aisle, config["known_share"])
    test = [
        row for row in rows_for("test", test_cases, {s: sorted(cs) for s, cs in grid.items()})
        if row["method"] == "popular" or chosen.get((row["method"], row["k"])) == (row["min_support"], row["min_confidence"])
    ]
    return valid, test


def run(cache: Path, out: Path, config: dict, levels=LEVELS) -> tuple[list[dict], list[dict]]:
    out.mkdir(parents=True, exist_ok=True)
    if config["select_metric"] not in METRICS:
        raise ValueError(f"select_metric must be one of {METRICS}")
    product_to_aisle = load_baskets(cache / "names.pkl")["product_to_aisle"]
    valid, test = [], []
    for level in levels:
        v, t = evaluate_level(cache, level, config, product_to_aisle)
        valid += v
        test += t
    write_csv(out / "evaluation_valid.csv", valid)
    write_csv(out / "evaluation_test.csv", test)
    print("\ntest:")
    for row in test:
        setting = "" if row["method"] == "popular" else f"s={row['min_support']} c={row['min_confidence']}"
        print(f"  {row['level']:7} {row['method']:13} K={row['k']:<3} {setting:20} "
              + "  ".join(f"{m} {row[m]:.4f}" for m in (*METRICS, "coverage")))
    return valid, test


def main() -> None:
    p = parser("RQ3: offline evaluation of rule-based recommendations.")
    p.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    args = p.parse_args()
    run(args.cache, args.output, load_config(args.config, "evaluation"), args.levels)
    print(f"results written to {args.output}")


if __name__ == "__main__":
    main()
