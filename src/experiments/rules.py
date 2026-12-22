"""RQ2: association rules mined from the `mine` split, at product and aisle level.

Usage (from the repository root, after src.data.preprocess):
    python -m src.experiments.rules
    python -m src.experiments.rules --levels aisle

Settings are in configs/experiments.toml, section [rules]. For each level:
    1. mine frequent itemsets of {level}_mine.pkl with the chosen algorithm,
    2. turn every itemset into rules X -> Y (X and Y disjoint, X u Y the itemset),
    3. keep the rules whose confidence reaches min_confidence.

For a rule X -> Y over N baskets:
    support     count(X u Y) / N          how often the whole rule appears
    confidence  count(X u Y) / count(X)   how often Y follows when X is in the basket
    lift        confidence / support(Y)   above 1: X makes Y more likely than it is anyway

Output in <output>:
    rules_{level}.csv      every rule kept, highest lift first, with names
    itemsets_{level}.csv   every frequent itemset of 2+ items, with names
    rules_summary.csv      one row per level: threshold, mining time, counts by size
"""

import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

from src.algorithms import load, min_count
from src.data.preprocess import load_baskets
from src.experiments.common import LEVELS, label, load_config, parser, write_csv

Itemsets = dict[frozenset[int], int]


class Rule(NamedTuple):
    antecedent: frozenset[int]
    consequent: frozenset[int]
    count: int          # baskets that hold antecedent and consequent
    support: float
    confidence: float
    lift: float


def generate_rules(itemsets: Itemsets, n: int, min_confidence: float = 0.0, max_consequent: int = 1) -> list[Rule]:
    """All rules from `itemsets` (as an algorithm returns them, over `n` baskets).

    Every subset of a frequent itemset is itself in `itemsets`, so the support of each side is
    looked up, never recounted. Sorted by lift, then confidence, then count, highest first.
    """
    if not 0 <= min_confidence <= 1:
        raise ValueError(f"min_confidence must be in [0, 1], got {min_confidence}")
    rules = []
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


def rule_rows(rules: list[Rule], names: dict[int, str]) -> list[dict]:
    return [
        {
            "antecedent": label(r.antecedent, names),
            "consequent": label(r.consequent, names),
            "antecedent_ids": " ".join(map(str, sorted(r.antecedent))),
            "consequent_ids": " ".join(map(str, sorted(r.consequent))),
            "count": r.count,
            "support": round(r.support, 6),
            "confidence": round(r.confidence, 4),
            "lift": round(r.lift, 4),
        }
        for r in rules
    ]


def run(cache: Path, out: Path, config: dict, levels=LEVELS) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    names = load_baskets(cache / "names.pkl")
    miner = load(config["algorithm"])
    summary = []
    for level in levels:
        baskets = load_baskets(cache / f"{level}_mine.pkl")
        n = len(baskets)
        support = config["min_support"][level]
        start = time.perf_counter()
        itemsets = miner(baskets, support, config["max_len"])
        seconds = time.perf_counter() - start
        rules = generate_rules(itemsets, n, config["min_confidence"], config["max_consequent"])

        larger = sorted((s for s in itemsets if len(s) > 1), key=lambda s: (-itemsets[s], sorted(s)))
        write_csv(out / f"itemsets_{level}.csv", [
            {"itemset": label(s, names[level]), "ids": " ".join(map(str, sorted(s))), "size": len(s),
             "count": itemsets[s], "support": round(itemsets[s] / n, 6)}
            for s in larger
        ])
        write_csv(out / f"rules_{level}.csv", rule_rows(rules, names[level]))

        by_size = Counter(map(len, itemsets))
        by_left = Counter(len(r.antecedent) for r in rules)
        row = {
            "level": level, "algorithm": config["algorithm"], "baskets": n, "min_support": support,
            "min_count": min_count(support, n), "min_confidence": config["min_confidence"],
            "mining_seconds": round(seconds, 2), "itemsets": len(itemsets),
            **{f"itemsets_size_{k}": v for k, v in sorted(by_size.items())},
            "rules": len(rules),
            **{f"rules_antecedent_{k}": v for k, v in sorted(by_left.items())},
            "rules_lift_above_1": sum(r.lift > 1 for r in rules),
        }
        summary.append(row)
        print(f"{level}: {n:,} baskets, {len(itemsets):,} itemsets in {seconds:.1f}s, {len(rules):,} rules")
        for r in rules[: config["top"]]:
            print(f"  {label(r.antecedent, names[level])} -> {label(r.consequent, names[level])}"
                  f"   conf {r.confidence:.3f}  lift {r.lift:.2f}  supp {r.support:.4f}")
    write_csv(out / "rules_summary.csv", summary)
    return summary


def main() -> None:
    p = parser("RQ2: mine association rules from the `mine` split.")
    p.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    args = p.parse_args()
    run(args.cache, args.output, load_config(args.config, "rules"), args.levels)
    print(f"results written to {args.output}")


if __name__ == "__main__":
    main()
