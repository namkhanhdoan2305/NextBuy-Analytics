"""Combo suggestions: product rules that join different kinds of product.

Usage (from the repository root, after src.experiments.rules):
    python -m src.experiments.combos
    python -m src.experiments.combos --rules <dir with rules_product.csv> --output <dir>

The product rules with the highest lift mostly join flavours of one product, which is a
"mix and match" offer rather than a combo. This script reads rules_product.csv (nothing is mined
again) and, with the settings in configs/experiments.toml, section [combos]:
    1. drops rules with a product from an excluded aisle ("missing", "other"): its kind is unknown,
    2. keeps rules whose products all come from different aisles,
    3. keeps rules whose lift reaches min_lift,
    4. drops a rule when a shorter one with the same right side is at least as confident: the
       extra product adds nothing,
    5. keeps one rule per set of products, the one with the highest lift, then confidence,
    6. marks up to `top` combos as suggested, best lift first, with each product in at most
       `max_per_product` of them, so that one popular product does not fill the list.

An aisle is only a proxy for the kind of product: similar products can sit in two aisles, so read
the suggested combos before using them.

Output in <output>:
    combos.csv     every combo left after step 5, highest lift first; `suggested` is 1 or 0
"""

import csv
import tomllib
from collections import Counter
from pathlib import Path

from src.data.preprocess import DEFAULT_CONFIG as DATA_CONFIG
from src.data.preprocess import load_baskets
from src.experiments.common import label, load_config, parser, write_csv
from src.experiments.rules import Rule


def read_rules(path: Path) -> list[Rule]:
    """Load the rules written by src.experiments.rules."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: run src.experiments.rules first, or pass its output directory with --rules"
        )
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Rule(
                frozenset(map(int, row["antecedent_ids"].split())),
                frozenset(map(int, row["consequent_ids"].split())),
                int(row["count"]), float(row["support"]), float(row["confidence"]), float(row["lift"]),
            )
            for row in csv.DictReader(f)
        ]


def cross_aisle(rules: list[Rule], product_to_aisle: dict[int, int], excluded: set[int]) -> list[Rule]:
    """Rules whose products all come from different aisles, none of them in `excluded`."""
    kept = []
    for r in rules:
        aisles = [product_to_aisle[p] for p in r.antecedent | r.consequent]
        if len(set(aisles)) == len(aisles) and excluded.isdisjoint(aisles):
            kept.append(r)
    return kept


def drop_redundant(rules: list[Rule]) -> list[Rule]:
    """Drop X -> Y when some X' -> Y, X' a proper subset of X, is at least as confident."""
    by_right: dict[frozenset[int], list[Rule]] = {}
    for r in rules:
        by_right.setdefault(r.consequent, []).append(r)
    return [
        r for r in rules
        if not any(s.antecedent < r.antecedent and s.confidence >= r.confidence for s in by_right[r.consequent])
    ]


def one_per_set(rules: list[Rule]) -> list[Rule]:
    """The best rule of each set of products, by lift then confidence, best first."""
    ordered = sorted(
        rules, key=lambda r: (-r.lift, -r.confidence, -r.count, sorted(r.antecedent), sorted(r.consequent))
    )
    best: dict[frozenset[int], Rule] = {}
    for r in ordered:
        best.setdefault(r.antecedent | r.consequent, r)
    return list(best.values())


def suggest(combos: list[Rule], top: int, max_per_product: int) -> list[Rule]:
    """The first `top` combos, skipping any with a product already used `max_per_product` times."""
    used: Counter[int] = Counter()
    chosen = []
    for r in combos:
        if len(chosen) == top:
            break
        products = r.antecedent | r.consequent
        if all(used[p] < max_per_product for p in products):
            used.update(products)
            chosen.append(r)
    return chosen


def run(cache: Path, rules_dir: Path, out: Path, config: dict, excluded_aisles: list[str]) -> list[dict]:
    rules = read_rules(rules_dir / "rules_product.csv")
    names = load_baskets(cache / "names.pkl")
    product_to_aisle = names["product_to_aisle"]
    excluded = {a for a, name in names["aisle"].items() if name.strip() in excluded_aisles}

    crossing = cross_aisle(rules, product_to_aisle, excluded)
    strong = [r for r in crossing if r.lift >= config["min_lift"]]
    useful = drop_redundant(strong)
    combos = one_per_set(useful)
    suggested = suggest(combos, config["top"], config["max_per_product"])
    print(f"{len(rules):,} product rules")
    print(f"  {len(crossing):,} join different aisles")
    print(f"  {len(strong):,} of them have lift >= {config['min_lift']}")
    print(f"  {len(useful):,} left without redundant rules")
    print(f"  {len(combos):,} distinct combos, {len(suggested)} suggested:")

    def aisles(products: frozenset[int]) -> str:
        return " + ".join(names["aisle"][product_to_aisle[p]] for p in sorted(products))

    chosen = set(suggested)
    rows = [
        {
            "suggested": int(r in chosen),
            "buy": label(r.antecedent, names["product"]),
            "add": label(r.consequent, names["product"]),
            "buy_aisles": aisles(r.antecedent),
            "add_aisles": aisles(r.consequent),
            "size": len(r.antecedent | r.consequent),
            "count": r.count, "support": r.support, "confidence": r.confidence, "lift": r.lift,
        }
        for r in combos
    ]
    for r in suggested:
        print(f"  {label(r.antecedent, names['product'])} -> {label(r.consequent, names['product'])}"
              f"   [{aisles(r.antecedent)} -> {aisles(r.consequent)}]"
              f"   conf {r.confidence:.3f}  lift {r.lift:.2f}  count {r.count:,}")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "combos.csv", rows)
    return rows


def main() -> None:
    p = parser("Suggest combos from the product rules of src.experiments.rules.")
    p.add_argument("--rules", type=Path, help="directory of rules_product.csv (default: --output)")
    args = p.parse_args()
    excluded = tomllib.loads(DATA_CONFIG.read_text(encoding="utf-8"))["excluded_aisles"]
    run(args.cache, args.rules or args.output, args.output, load_config(args.config, "combos"), excluded)
    print(f"results written to {args.output}")


if __name__ == "__main__":
    main()
