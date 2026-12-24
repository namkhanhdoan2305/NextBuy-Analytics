"""Do rules recommend better than the best sellers? (RQ3)

Usage (from the repository root, after src.data.preprocess):
    python -m src.experiments.recommend

For each order the first half of the cart is shown and the rest is hidden. Two methods recommend
K products that are not in the shown half:
    popular  the products found in most `mine` orders
    rules    the products suggested by rules X -> Y with X in the shown half, topped up with
             popular products when there are fewer than K

Rules and popularity are learned from `mine`. The support threshold and the way to score rules
are chosen on `valid`. `test` is used once, for the final table. Writes tuning.csv,
evaluation.csv and evaluation.md to results/rules.
"""

import argparse
import csv
import random
import tomllib
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from src.algorithms.pyfim_engine import mine
from src.algorithms.rules import Rule, make_rules
from src.data.cache import KAGGLE_OUTPUT, load_baskets
from src.experiments.measure import min_count_for
from src.experiments.rules import DEFAULT_CONFIG, DEFAULT_OUTPUT
from src.experiments.summary import number, percent, to_markdown

METRICS = ("hit", "precision", "recall", "f1")
SCORES = {
    "confidence": "confidence cao nhất",
    "lift": "lift cao nhất",
    "conf_lift": "max(conf × √lift)",
    "sum": "tổng confidence",
    "sum_lift": "tổng(conf × √lift)",
}
MAX_ITEMS = 3  # rules have at most two products on the left
POPULAR_KEPT = 500  # more than K plus the largest cart, so a list never runs short


def split_basket(basket: list[int]) -> tuple[list[int], list[int]]:
    """Show the first half (rounded up) in add-to-cart order, hide the rest."""
    middle = (len(basket) + 1) // 2
    return basket[:middle], basket[middle:]


def build_index(rules: list[Rule]) -> dict[tuple, list[Rule]]:
    """Return {X: its rules}. Rules with lift <= 1 say that X makes Y less likely, so they are dropped."""
    index: dict[tuple, list[Rule]] = {}
    for rule in rules:
        if rule.lift > 1:
            index.setdefault(rule.antecedent, []).append(rule)
    return index


def _index_items(index: dict[tuple, list[Rule]]) -> set[int]:
    return {item for left in index for item in left}


def _match_rules(given: list[int], index: dict, indexed: set[int]) -> list[tuple[int, float, float]]:
    """Return [(consequent, confidence, lift)] for every rule whose antecedent is in `given`."""
    if not index:
        return []
    have = set(given)
    usable = sorted(have & indexed)
    matched = []
    for size in range(1, min(MAX_ITEMS, len(usable) + 1)):
        for left in combinations(usable, size):
            for rule in index.get(left, ()):
                if rule.consequent not in have:
                    matched.append((rule.consequent, rule.confidence, rule.lift))
    return matched


def _rank_matched(
    given: list[int], matched: list[tuple[int, float, float]], popular: list[int], k: int, how: str
) -> tuple[list[int], int]:
    have = set(given)
    points: dict[int, float] = {}
    for item, conf, lift in matched:
        if how == "sum":
            points[item] = points.get(item, 0.0) + conf
        elif how == "sum_lift":
            points[item] = points.get(item, 0.0) + conf * (lift ** 0.5)
        elif how == "conf_lift":
            val = conf * (lift ** 0.5)
            if val > points.get(item, 0.0):
                points[item] = val
        elif how == "confidence":
            if conf > points.get(item, 0.0):
                points[item] = conf
        elif how == "lift":
            if lift > points.get(item, 0.0):
                points[item] = lift
        else:
            raise ValueError(f"unknown score method {how!r}")
    chosen = sorted(points, key=lambda item: (-points[item], item))[:k]
    from_rules = len(chosen)
    for item in popular:
        if len(chosen) == k:
            break
        if item not in have and item not in points:
            chosen.append(item)
    return chosen, from_rules


def recommend(given: list[int], index: dict, popular: list[int], k: int, how: str) -> tuple[list[int], int]:
    """Return (k products, how many of them come from rules)."""
    matched = _match_rules(given, index, _index_items(index)) if index else []
    return _rank_matched(given, matched, popular, k, how)


def score(lists: list[list[int]], hidden: list[list[int]], ks: list[int]) -> dict[tuple, np.ndarray]:
    """Return {(metric, k): one value per order}."""
    scores = {}
    for k in ks:
        hits = np.array([len(set(found[:k]) & set(answer)) for found, answer in zip(lists, hidden)])
        p = hits / k
        r = hits / np.array([len(answer) for answer in hidden])
        scores["hit", k] = (hits > 0).astype(float)
        scores["precision", k] = p
        scores["recall", k] = r
        scores["f1", k] = np.where(hits > 0, 2 * p * r / (p + r), 0.0)
    return scores


def tune(orders: list[list[int]], rules: list[Rule], popular: list[int], settings: dict) -> list[dict]:
    """Score every combination of support threshold and rule score, and mark the best one."""
    carts = [split_basket(order) for order in orders if len(order) >= 2]
    hidden, k, rows = [answer for _, answer in carts], settings["tune_k"], []
    for min_support in settings["min_supports"]:
        index = build_index([r for r in rules if r.support >= min_support])
        indexed = _index_items(index)
        matched_carts = [_match_rules(given, index, indexed) for given, _ in carts]
        for how in settings["scores"]:
            lists = [
                _rank_matched(given, matched, popular, k, how)[0]
                for (given, _), matched in zip(carts, matched_carts)
            ]
            scores = score(lists, hidden, [k])
            rows.append({"min_support": min_support, "score": how, "rules": sum(map(len, index.values())),
                         **{metric: scores[metric, k].mean() for metric in METRICS}, "chosen": False})
    max(rows, key=lambda row: (row["recall"], row["f1"], row["min_support"], row["score"]))["chosen"] = True
    return rows


def evaluate(orders: list[list[int]], index: dict, how: str, popular: list[int], ks: list[int]) -> list[dict]:
    """Compare popular baseline, rules-only ablation, and rules + popular fallback on the same orders."""
    carts = [split_basket(order) for order in orders if len(order) >= 2]
    hidden, longest = [answer for _, answer in carts], max(ks)
    indexed = _index_items(index)
    made = [_rank_matched(given, _match_rules(given, index, indexed), popular, longest, how) for given, _ in carts]
    lists = {
        "popular": [_rank_matched(given, [], popular, longest, how)[0] for given, _ in carts],
        "rules_only": [found[:from_rules] for found, from_rules in made],
        "rules": [found for found, _ in made],
    }
    scores = {method: score(found, hidden, ks) for method, found in lists.items()}
    rows = []
    ddof = 1 if len(carts) > 1 else 0
    for k in ks:
        for method, found in lists.items():
            row = {"method": method, "k": k, "orders": len(carts)}
            row |= {metric: scores[method][metric, k].mean() for metric in METRICS}
            row["products_recommended"] = len({item for items in found for item in items[:k]})
            row["orders_with_a_rule"] = np.mean([n > 0 for _, n in made]) if method in ("rules", "rules_only") else ""
            for metric in METRICS:
                # Same orders for both methods, so the interval is on the paired difference.
                gain = scores[method][metric, k] - scores["popular"][metric, k]
                row[f"{metric}_gain"] = gain.mean()
                row[f"{metric}_gain_ci95"] = 1.96 * gain.std(ddof=ddof) / np.sqrt(len(gain))
            rows.append(row)
    return rows


def save(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def share(value: float) -> str:
    return f"{number(value * 100, 2)}%"


def tuning_section(rows: list[dict], k: int) -> str:
    table = [
        {
            "min_support": percent(r["min_support"]), "Số luật": number(r["rules"]),
            "Cách chấm luật": SCORES[r["score"]], f"Hit@{k}": share(r["hit"]),
            f"Recall@{k}": f"**{share(r['recall'])}**" if r["chosen"] else share(r["recall"]),
            f"F1@{k}": share(r["f1"]),
        }
        for r in rows
    ]  # fmt: skip
    return f"### Chọn cấu hình trên tập valid\n\nDòng in đậm được chọn.\n\n{to_markdown(table)}"


def evaluation_section(rows: list[dict]) -> str:
    names = {
        "popular": "Món bán chạy",
        "rules_only": "Chỉ luật kết hợp",
        "rules": "Luật kết hợp + bổ sung bán chạy",
    }
    table = [
        {
            "K": str(r["k"]), "Cách gợi ý": names[r["method"]],
            **{("F1" if metric == "f1" else metric.capitalize()): share(r[metric]) for metric in METRICS},
            "Số sản phẩm được gợi ý": number(r["products_recommended"]),
        }
        for r in rows
    ]  # fmt: skip
    notes = []
    for r in rows:
        if r["method"] == "rules":
            notes.append(f"- K = {r['k']}: Recall của luật chênh {number(r['recall_gain'] * 100, 2)} "
                         f"± {number(r['recall_gain_ci95'] * 100, 2)} điểm %, F1 chênh "
                         f"{number(r['f1_gain'] * 100, 2)} ± {number(r['f1_gain_ci95'] * 100, 2)} điểm % "
                         "so với món bán chạy (khoảng tin cậy 95%).")
    rules_row = next(r for r in rows if r["method"] == "rules")
    notes.append(f"- {share(rules_row['orders_with_a_rule'])} số đơn có ít nhất một luật áp dụng được. "
                 "Đơn còn lại dùng món bán chạy khi bật bổ sung.")
    return (f"### Kết quả trên tập test ({number(rows[0]['orders'])} đơn)\n\n{to_markdown(table)}\n\n"
            + "\n".join(notes))


def run(cache: Path, out: Path, config: dict) -> list[str]:
    """Return two Markdown sections: the choice made on valid and the result on test."""
    out.mkdir(parents=True, exist_ok=True)
    settings = config["recommend"]
    if settings["max_items"] > MAX_ITEMS:
        raise ValueError(f"max_items can be at most {MAX_ITEMS}")
    baskets = load_baskets(cache / "product_mine.pkl")
    n = len(baskets)
    counts = Counter(item for basket in baskets for item in basket)
    popular = sorted(counts, key=lambda item: (-counts[item], item))[:POPULAR_KEPT]
    frequent = mine("fpgrowth", "pyfim_default", baskets, min_count_for(min(settings["min_supports"]), n))
    del baskets
    rules = make_rules(frequent, n, settings["max_items"])
    print(f"{len(rules):,} rules from {n:,} orders")

    valid = load_baskets(cache / "product_valid.pkl")
    size = min(settings["valid_orders"], len(valid))
    tuning = tune(random.Random(settings["seed"]).sample(valid, size), rules, popular, settings)
    save(out / "tuning.csv", tuning)
    best = next(row for row in tuning if row["chosen"])
    print(f"chosen on {size:,} valid orders: min_support {best['min_support']}, score {best['score']}")

    index = build_index([r for r in rules if r.support >= best["min_support"]])
    rows = evaluate(load_baskets(cache / "product_test.pkl"), index, best["score"], popular, settings["ks"])
    save(out / "evaluation.csv", rows)
    sections = [tuning_section(tuning, settings["tune_k"]), evaluation_section(rows)]
    (out / "evaluation.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return sections


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare rule based recommendations with best sellers.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run(args.cache, args.output, tomllib.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
