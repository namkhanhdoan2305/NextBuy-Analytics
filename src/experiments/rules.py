"""Mine association rules for shelf layout (aisles) and combos (products) (RQ2).

Usage (from the repository root, after src.data.preprocess):
    python -m src.experiments.rules

Learns from the `mine` orders only. Writes to results/rules: aisle_rules.csv and
product_rules.csv (every rule that passes the filters) and rules.md (the best ones).

Each itemset is shown once, in the direction with the highest confidence. A combo is a rule
whose products all come from different aisles: products of one aisle are mostly flavours of the
same thing, so they are listed apart.
"""

import argparse
import csv
import tomllib
from pathlib import Path

from src.algorithms.pyfim_engine import mine
from src.algorithms.rules import Rule, make_rules
from src.data.cache import KAGGLE_OUTPUT, REPO_ROOT, load_baskets
from src.experiments.measure import min_count_for
from src.experiments.summary import number, percent, to_markdown

DEFAULT_CONFIG = REPO_ROOT / "configs" / "rules.toml"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "rules"


def drop_redundant(rules: list[Rule]) -> list[Rule]:
    """Drop X -> Y when a proper subset X' of X already predicts Y with >= confidence."""
    by_right: dict[int, list[tuple[frozenset[int], float]]] = {}
    for r in rules:
        by_right.setdefault(r.consequent, []).append((frozenset(r.antecedent), r.confidence))
    kept = []
    for r in rules:
        left = frozenset(r.antecedent)
        if not any(sub < left and conf >= r.confidence for sub, conf in by_right[r.consequent]):
            kept.append(r)
    return kept


def select(rules, min_support: float, min_confidence: float, min_lift: float, min_zhang: float) -> list[Rule]:
    """Return the strong, non-redundant rules, one per itemset, highest lift first."""
    filtered = [
        rule
        for rule in rules
        if (rule.support >= min_support - 1e-12 and rule.confidence >= min_confidence - 1e-12
            and rule.lift >= min_lift - 1e-12 and rule.zhang >= min_zhang - 1e-12)
    ]
    best: dict[frozenset, Rule] = {}
    for rule in drop_redundant(filtered):
        key = frozenset((*rule.antecedent, rule.consequent))
        if key not in best or rule.confidence > best[key].confidence:
            best[key] = rule
    return sorted(best.values(), key=lambda r: (-r.lift, r.antecedent, r.consequent))


def find(baskets: list[list[int]], settings: dict) -> list[Rule]:
    frequent = mine("fpgrowth", "pyfim_default", baskets, min_count_for(settings["min_support"], len(baskets)))
    limits = {k: settings[k] for k in ("min_support", "min_confidence", "min_lift", "min_zhang")}
    return select(make_rules(frequent, len(baskets), settings["max_items"]), **limits)


def table(rules: list[Rule], names: dict) -> list[dict]:
    return [
        {
            "Mua": " + ".join(names[i].replace("|", "/") for i in r.antecedent),
            "Thường mua thêm": names[r.consequent].replace("|", "/"),
            "Số đơn": number(r.count), "Support": percent(r.support),
            "Confidence": f"{number(r.confidence * 100, 1)}%", "Lift": number(r.lift, 2),
            "Zhang": number(r.zhang, 2),
        }
        for r in rules
    ]  # fmt: skip


def save(path: Path, rules: list[Rule], names: dict, same_aisle) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["X", "Y", "count", "support", "confidence", "lift", "zhang", "same_aisle"])
        for r in rules:
            writer.writerow([" + ".join(names[i] for i in r.antecedent), names[r.consequent], r.count,
                             r.support, r.confidence, r.lift, r.zhang, same_aisle(r)])


def _excluded_aisle_ids(names: dict) -> set[int]:
    data_cfg = REPO_ROOT / "configs" / "data.toml"
    excluded_names = (
        tomllib.loads(data_cfg.read_text(encoding="utf-8")).get("excluded_aisles", ("missing", "other"))
        if data_cfg.is_file()
        else ("missing", "other")
    )
    return {a for a, name in names["aisle"].items() if name.strip() in excluded_names}


def run(cache: Path, out: Path, config: dict) -> list[str]:
    """Return three Markdown sections: shelf layout, combos, products of the same aisle."""
    out.mkdir(parents=True, exist_ok=True)
    names = load_baskets(cache / "names.pkl")

    aisles = find(load_baskets(cache / "aisle_mine.pkl"), config["aisle"])
    save(out / "aisle_rules.csv", aisles, names["aisle"], lambda rule: False)
    print(f"aisle: {len(aisles)} rules")

    excluded_aisles = _excluded_aisle_ids(names)

    def same_aisle(rule: Rule) -> bool:
        items = (*rule.antecedent, rule.consequent)
        return len({names["product_to_aisle"][i] for i in items}) < len(items)

    def has_excluded_aisle(rule: Rule) -> bool:
        items = (*rule.antecedent, rule.consequent)
        return any(names["product_to_aisle"][i] in excluded_aisles for i in items)

    products = find(load_baskets(cache / "product_mine.pkl"), config["product"])
    # Exclude products from unknown aisles ("missing", "other") from cross-aisle combo output.
    clean_products = [r for r in products if same_aisle(r) or not has_excluded_aisle(r)]
    save(out / "product_rules.csv", clean_products, names["product"], same_aisle)
    combos = [r for r in clean_products if not same_aisle(r)]
    similar = [r for r in clean_products if same_aisle(r)]
    print(f"product: {len(clean_products)} rules, {len(combos)} across aisles")

    shown = config["product"]["shown"]
    sections = [
        f"### {title}\n\n{to_markdown(table(rules, level_names))}"
        for title, rules, level_names in (
            ("Nhóm hàng nên xếp gần nhau", aisles[: config["aisle"]["shown"]], names["aisle"]),
            ("Combo sản phẩm khác nhóm hàng", combos[:shown], names["product"]),
            ("Sản phẩm cùng nhóm hàng hay mua chung", similar[:shown], names["product"]),
        )
    ]  # fmt: skip
    (out / "rules.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return sections


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine association rules for shelves and combos.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run(args.cache, args.output, tomllib.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
