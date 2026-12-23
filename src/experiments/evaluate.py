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
    rules          rules X' -> {c} with X' inside X and c not in X, kept if they reach
                   min_confidence and min_lift. Each weighs confidence * lift ** alpha, and an
                   item scores its best rule ("max") or all of them added up ("sum"): an item
                   that several items of X point to then ranks higher. It can return fewer than
                   K items, or none: "coverage" is the share of baskets where it returns one.
    rules+popular  the same list, filled up to K with the most frequent items of `mine`
    popular        the K most frequent items of `mine` that are not in X: the baseline

"max" with alpha 0 ranks by the best confidence alone. Rules come from `mine` only, with
single-item consequents. Each method picks, for each K, the setting (min_support,
min_confidence, min_lift, aggregate, alpha) of the grid with the best `select_metric` on valid.
Test is then run once, with those settings only.

Itemsets are mined once per level at the lowest min_support of the grid. Those of a higher
min_support are the ones whose count reaches its threshold: counts are exact, so this gives
what mining at that support would.

Output in <output>:
    evaluation_valid.csv   every grid point on valid
    evaluation_test.csv    the chosen settings on test, and the baseline
"""

import time
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

import numpy as np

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


class Setting(NamedTuple):
    """How the rules of one min_support turn into a ranking of items."""

    min_confidence: float
    min_lift: float     # 0: no lift filter
    aggregate: str      # "max": an item's best rule; "sum": all its rules added up
    alpha: float        # each rule weighs confidence * lift ** alpha; 0: confidence alone


class RuleRecommender:
    """Finds the rules (single-item consequent) that apply to a partial basket."""

    def __init__(self, rules: list[Rule]) -> None:
        self.by_antecedent: dict[frozenset[int], list[tuple[int, float, float]]] = {}
        for r in rules:
            if len(r.consequent) == 1:
                (item,) = r.consequent
                self.by_antecedent.setdefault(r.antecedent, []).append((item, r.confidence, r.lift))
        self.arrays = {
            a: (np.array([t[0] for t in v], dtype=np.int64), np.array([t[1] for t in v]), np.array([t[2] for t in v]))
            for a, v in self.by_antecedent.items()
        }
        self.items = set().union(*self.by_antecedent) if self.by_antecedent else set()
        self.longest = max(map(len, self.by_antecedent), default=0)

    def _antecedents(self, present: set[int]):
        usable = sorted(present & self.items)
        for size in range(1, min(self.longest, len(usable)) + 1):
            for combo in combinations(usable, size):
                antecedent = frozenset(combo)
                if antecedent in self.by_antecedent:
                    yield antecedent

    def ranked(self, known) -> list[tuple[int, float, float]]:
        """(item, confidence, lift) of each item's best rule, best first: the "max", alpha 0 ranking.

        Kept as the plain reference that `matches` + `Ranker` are tested against.
        """
        present = set(known)
        best: dict[int, tuple[float, float]] = {}
        for antecedent in self._antecedents(present):
            for item, confidence, lift in self.by_antecedent[antecedent]:
                if item not in present and (confidence, lift) > best.get(item, (-1.0, -1.0)):
                    best[item] = (confidence, lift)
        return sorted(((i, c, l) for i, (c, l) in best.items()), key=lambda t: (-t[1], -t[2], t[0]))

    def matches(self, known) -> "Ranker | None":
        """Every rule whose antecedent lies in `known` and whose item does not; None if no rule."""
        present = set(known)
        parts = [self.arrays[a] for a in self._antecedents(present)]
        if not parts:
            return None
        items = np.concatenate([p[0] for p in parts])
        keep = ~np.isin(items, np.fromiter(present, dtype=np.int64, count=len(present)))
        if not keep.any():
            return None
        return Ranker(items[keep], np.concatenate([p[1] for p in parts])[keep],
                      np.concatenate([p[2] for p in parts])[keep])


class Ranker:
    """The rules that apply to one basket, ranked under any Setting without matching them again."""

    def __init__(self, items: np.ndarray, confidence: np.ndarray, lift: np.ndarray) -> None:
        self.unique, self.index = np.unique(items, return_inverse=True)
        self.confidence, self.lift = confidence, lift
        self._weights: dict[float, np.ndarray] = {}
        self._masks: dict[tuple[float, float], np.ndarray] = {}

    def top(self, s: Setting, n: int) -> list[int]:
        """The `n` best items under `s`, best first (ties by id)."""
        key = (s.min_confidence, s.min_lift)
        if key not in self._masks:
            self._masks[key] = (self.confidence >= s.min_confidence - 1e-12) & (self.lift >= s.min_lift - 1e-12)
        mask = self._masks[key]
        if not mask.any():
            return []
        if s.alpha not in self._weights:
            self._weights[s.alpha] = self.confidence * self.lift ** s.alpha if s.alpha else self.confidence
        weights, index = self._weights[s.alpha][mask], self.index[mask]
        if s.aggregate == "sum":
            total = np.bincount(index, weights=weights, minlength=len(self.unique))
        else:
            total = np.zeros(len(self.unique))
            np.maximum.at(total, index, weights)
        order = np.lexsort((self.unique, -total))  # highest total first, then lowest id
        order = order[total[order] > 0][:n]
        return self.unique[order].tolist()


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
                settings: list[Setting], ks: list[int]) -> dict[tuple[str, Setting, int], Score]:
    """Scores of both rule methods for every (Setting, K).

    The rules of a basket are matched once; each Setting then only filters and weighs them.
    """
    scores = {(m, s, k): Score() for m in RULE_METHODS for s in settings for k in ks}
    top = max(ks)
    for known, hidden in cases:
        ranker = recommender.matches(known)
        present = set(known)
        for s in settings:
            items = ranker.top(s, top) if ranker else []
            filled = pad(items, popular, present, top)
            for k in ks:
                scores[("rules", s, k)].add(items[:k], hidden, k)
                scores[("rules+popular", s, k)].add(filled[:k], hidden, k)
    return scores


# --- The experiment ------------------------------------------------------------------------------


SETTING_COLUMNS = ("min_support", "min_confidence", "min_lift", "aggregate", "alpha")


def setting_of(row: dict) -> tuple:
    return tuple(row[c] for c in SETTING_COLUMNS)


def choose(rows: list[dict], metric: str) -> dict[tuple[str, int], tuple]:
    """{(method, K): (min_support, min_confidence, min_lift, aggregate, alpha)} best on valid.

    Ties go to the simpler setting: higher thresholds (fewer rules), then "max" over "sum",
    then the lower alpha.
    """
    def rank(row: dict) -> tuple:
        return (row[metric], row["min_support"], row["min_confidence"], row["min_lift"],
                row["aggregate"] == "max", -row["alpha"])

    best: dict[tuple[str, int], dict] = {}
    for row in rows:
        if row["method"] not in RULE_METHODS:
            continue
        key = (row["method"], row["k"])
        if key not in best or rank(row) > rank(best[key]):
            best[key] = row
    return {key: setting_of(row) for key, row in best.items()}


def settings_from(config: dict) -> list[Setting]:
    """Every combination of the grid's min_confidence, min_lift and scorer."""
    for scorer in config["scorers"]:
        if scorer["aggregate"] not in ("max", "sum") or scorer["alpha"] < 0:
            raise ValueError(f"bad scorer {scorer}: aggregate is 'max' or 'sum', alpha at least 0")
    return [
        Setting(c, lift, scorer["aggregate"], float(scorer["alpha"]))
        for c, lift, scorer in product(sorted(config["min_confidences"]), sorted(config["min_lifts"]), config["scorers"])
    ]


def evaluate_level(cache: Path, level: str, config: dict, product_to_aisle: dict[int, int]) -> tuple[list[dict], list[dict]]:
    """(valid rows, test rows) for one level."""
    ks, settings = sorted(config["ks"]), settings_from(config)
    supports = sorted(config["min_supports"][level])
    lowest_confidence = min(config["min_confidences"])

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
        rules = generate_rules(kept, n, lowest_confidence, max_consequent=1)
        return RuleRecommender(rules), len(rules)

    def rows_for(name: str, cases: list[Case], grid: dict[float, list[Setting]]) -> list[dict]:
        base = {"level": level, "split": name}
        none = dict.fromkeys(SETTING_COLUMNS)
        rows = [{**base, "method": "popular", **none, "k": k, "rules": None, **s.row()}
                for k, s in score_popular(cases, popular, ks).items()]
        for support, chosen_settings in sorted(grid.items()):
            start = time.perf_counter()
            rec, n_rules = recommender(support)
            seen = [(conf, lift) for v in rec.by_antecedent.values() for _, conf, lift in v]
            rules_at = {
                (s.min_confidence, s.min_lift): sum(c >= s.min_confidence - 1e-12 and l >= s.min_lift - 1e-12 for c, l in seen)
                for s in chosen_settings
            }
            for (method, s, k), score in score_rules(cases, rec, popular, chosen_settings, ks).items():
                rows.append({**base, "method": method, "min_support": support, **s._asdict(), "k": k,
                             "rules": rules_at[(s.min_confidence, s.min_lift)], **score.row()})
            print(f"  {name}: min_support {support} done in {time.perf_counter() - start:.0f}s "
                  f"({n_rules:,} rules, {len(chosen_settings)} settings)")
        return rows

    valid_cases = build_cases(cache, "valid", level, product_to_aisle, config["known_share"])
    valid = rows_for("valid", valid_cases, {s: settings for s in supports})
    del valid_cases

    chosen = choose(valid, config["select_metric"])
    grid: dict[float, list[Setting]] = {}
    for support, *rest in chosen.values():
        s = Setting(*rest)
        if s not in grid.setdefault(support, []):
            grid[support].append(s)
    test_cases = build_cases(cache, "test", level, product_to_aisle, config["known_share"])
    test = [
        row for row in rows_for("test", test_cases, grid)
        if row["method"] == "popular" or chosen.get((row["method"], row["k"])) == setting_of(row)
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
        setting = "" if row["method"] == "popular" else (
            f"s={row['min_support']} c={row['min_confidence']} lift>={row['min_lift']} "
            f"{row['aggregate']} a={row['alpha']}")
        print(f"  {row['level']:7} {row['method']:13} K={row['k']:<3} {setting:42} "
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
