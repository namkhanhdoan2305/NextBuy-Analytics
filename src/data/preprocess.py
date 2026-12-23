"""Turn the raw Instacart CSVs into transaction lists for Apriori, FP-Growth and Eclat.

Usage (from the repository root):
    python -m src.data.preprocess
    python -m src.data.preprocess --input <raw csv dir> --output <cache dir>

Splits, by time within each customer:
    mine   all `prior` orders except each customer's last one -> learn rules
    valid  each customer's last `prior` order                 -> choose thresholds and K
    test   `train` orders                                     -> final evaluation, once

Every basket file is a pickled list[list[int]]:
    product baskets keep add-to-cart order, so RQ3 can split a basket into X (first) and Y (rest)
    aisle baskets hold each aisle at most once, sorted by id

Row i of product_<name>.pkl and aisle_<name>.pkl is the same order. Orders that have no
usable aisle are dropped from both levels, so both share one N as the support denominator.

`valid` and `test` keep only orders with at least two products. Such an order can still have a
single aisle, so an aisle-level evaluation must skip aisle baskets of length 1.
stats.json accounts for every removed order under "order_counts"; the basket statistics
describe the orders that were kept.
"""

import argparse
import json
import pickle
import random
import tomllib
from pathlib import Path

import polars as pl

from src.data.cache import KAGGLE_OUTPUT, REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "data.toml"
KAGGLE_INPUT = Path("/kaggle/input")
RAW_FILES = (
    "aisles.csv",
    "orders.csv",
    "products.csv",
    "order_products__prior.csv",
    "order_products__train.csv",
)


def find_raw_dir(root: Path) -> Path:
    """Return the directory under `root` that holds all raw files (Kaggle mount paths vary)."""
    for marker in sorted(root.rglob("orders.csv")):
        if all((marker.parent / name).is_file() for name in RAW_FILES):
            return marker.parent
    raise FileNotFoundError(f"No directory under {root} contains all of: {', '.join(RAW_FILES)}")


def load_products(raw: Path, excluded_aisles: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (products, aisles); aisles has a `usable` flag."""
    aisles = pl.read_csv(raw / "aisles.csv").with_columns(
        usable=~pl.col("aisle").str.strip_chars().is_in(excluded_aisles)
    )
    unknown = set(excluded_aisles) - set(aisles["aisle"].str.strip_chars())
    if unknown:
        raise ValueError(f"excluded_aisles not found in aisles.csv: {sorted(unknown)}")
    products = pl.read_csv(
        raw / "products.csv", columns=["product_id", "product_name", "aisle_id"]
    )
    if products["product_id"].is_duplicated().any():
        raise ValueError("products.csv has duplicate product_id values")
    return products, aisles


def assign_splits(raw: Path) -> pl.DataFrame:
    """Return (order_id, split) for every order whose contents are published."""
    orders = pl.read_csv(
        raw / "orders.csv", columns=["order_id", "user_id", "eval_set", "order_number"]
    ).filter(pl.col("eval_set") != "test")  # Kaggle never released the contents of these
    is_prior = pl.col("eval_set") == "prior"
    is_last_prior = pl.col("order_number") == (
        pl.col("order_number").filter(is_prior).max().over("user_id")
    )
    return orders.select(
        "order_id",
        split=pl.when(~is_prior)
        .then(pl.lit("test"))
        .when(is_last_prior)
        .then(pl.lit("valid"))
        .otherwise(pl.lit("mine")),
    )


def build_baskets(
    raw: Path, filename: str, products: pl.DataFrame, aisles: pl.DataFrame
) -> pl.DataFrame:
    """Return (order_id, products, aisles); aisles is null for orders with no usable aisle."""
    lines = pl.read_csv(
        raw / filename,
        columns=["order_id", "product_id", "add_to_cart_order"],
        schema_overrides={
            "order_id": pl.Int32,
            "product_id": pl.Int32,
            "add_to_cart_order": pl.Int32,
        },
    )
    if lines.select(pl.struct("order_id", "product_id").n_unique()).item() != lines.height:
        raise ValueError(f"{filename} lists the same product twice in one order")
    missing = lines.select("product_id").unique().join(
        products.select(pl.col("product_id").cast(pl.Int32)), on="product_id", how="anti"
    )
    if missing.height:
        raise ValueError(f"{filename} has {missing.height} product ids not in products.csv")

    usable = products.join(aisles.filter("usable"), on="aisle_id", how="semi").select(
        pl.col("product_id").cast(pl.Int32), pl.col("aisle_id").cast(pl.Int32)
    )
    aisle_baskets = (
        lines.select("order_id", "product_id")
        .join(usable, on="product_id")
        .select("order_id", "aisle_id")
        .unique()  # one aisle counts once per order, however many products came from it
        .sort("order_id", "aisle_id")
        .group_by("order_id", maintain_order=True)
        .agg(aisles="aisle_id")
    )
    product_baskets = (
        lines.sort("order_id", "add_to_cart_order", "product_id")
        .group_by("order_id", maintain_order=True)
        .agg(products="product_id")
    )
    return product_baskets.join(aisle_baskets, on="order_id", how="left")


def describe(baskets: pl.DataFrame) -> dict:
    """Basket statistics for the report's data section."""
    out: dict = {"orders": baskets.height}
    for level in ("products", "aisles"):
        size = baskets[level].list.len()
        n_items = baskets[level].explode().n_unique() if baskets.height else 0
        out[level] = {
            "distinct_items": n_items,
            "mean_basket": size.mean(),
            "median_basket": size.median(),
            "max_basket": size.max(),
            "single_item_share": (size == 1).mean(),
            # Share of filled cells in the order x item matrix.
            "density": size.mean() / n_items if n_items else None,
        }
    return out


def save_pickle(obj: object, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def run(raw: Path, out: Path, config: dict) -> dict:
    """Build every cache file in `out` and return the statistics written to stats.json."""
    out.mkdir(parents=True, exist_ok=True)
    # Samples of sizes no longer in the config must not sit beside the new ones.
    for level in ("product", "aisle"):
        for stale in out.glob(f"{level}_bench_*.pkl"):
            stale.unlink()
    products, aisles = load_products(raw, config["excluded_aisles"])
    splits = assign_splits(raw).with_columns(pl.col("order_id").cast(pl.Int32))
    stats: dict = {"polars_version": pl.__version__, "config": config, "order_counts": {}}

    def write(name: str, baskets: pl.DataFrame) -> None:
        save_pickle(baskets["products"].to_list(), out / f"product_{name}.pkl")
        save_pickle(baskets["aisles"].to_list(), out / f"aisle_{name}.pkl")
        stats[name] = describe(baskets)
        print(f"{name}: {baskets.height:,} orders")

    for source, names in (("prior", ("mine", "valid")), ("train", ("test",))):
        baskets = build_baskets(raw, f"order_products__{source}.csv", products, aisles)
        labelled = baskets.join(splits, on="order_id", how="left")
        unexpected = labelled.filter(~pl.col("split").is_in(names).fill_null(False)).height
        if unexpected:
            raise ValueError(f"{unexpected} orders in {source} do not match orders.csv")
        for name in names:
            in_split = labelled.filter(pl.col("split") == name).drop("split")
            usable = in_split.drop_nulls("aisles").sort("order_id")
            # Offline evaluation needs at least one product to show and one to hide.
            part = usable if name == "mine" else usable.filter(pl.col("products").list.len() >= 2)
            listed = splits.filter(pl.col("split") == name).height
            stats["order_counts"][name] = {
                "in_orders_csv": listed,
                "removed_no_product_rows": listed - in_split.height,
                "removed_no_usable_aisle": in_split.height - usable.height,
                "removed_single_product": usable.height - part.height,
                "kept": part.height,
            }
            write(name, part)
            if name == "mine":
                # Sorted ids plus the stdlib shuffle: the seed alone decides the samples, whatever
                # the CSV row order or polars version.
                samples = [(config["seed"], size, "") for size in sorted(config["sample_sizes"])]
                samples += [
                    (seed, config["replicate_size"], f"_seed{seed}")
                    for seed in config.get("replicate_seeds", [])
                ]
                shuffled: dict[int, list[int]] = {}
                for seed, size, suffix in samples:
                    if size > part.height:
                        print(f"skip sample {size:,}{suffix}: only {part.height:,} orders")
                        continue
                    if seed not in shuffled:
                        shuffled[seed] = part["order_id"].to_list()
                        random.Random(seed).shuffle(shuffled[seed])
                    ids = pl.DataFrame(
                        {"order_id": shuffled[seed][:size]}, schema={"order_id": pl.Int32}
                    )
                    sample = part.join(ids, on="order_id", how="semi").sort("order_id")
                    write(f"bench_{size}{suffix}", sample)

    names = {
        "product": dict(products.select("product_id", "product_name").iter_rows()),
        "aisle": dict(aisles.select("aisle_id", "aisle").iter_rows()),
        "product_to_aisle": dict(products.select("product_id", "aisle_id").iter_rows()),
    }
    save_pickle(names, out / "names.pkl")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Instacart into transaction lists.")
    parser.add_argument("--input", type=Path, default=KAGGLE_INPUT, help="searched recursively")
    parser.add_argument("--output", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    raw = find_raw_dir(args.input)
    print(f"raw data: {raw}")
    run(raw, args.output, config)
    print(f"cache written to {args.output}")


if __name__ == "__main__":
    main()
