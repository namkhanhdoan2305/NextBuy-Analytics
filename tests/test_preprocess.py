import json
import random

import pytest

from src.data.cache import load_baskets
from src.data.preprocess import find_raw_dir, run

CONFIG = {"seed": 42, "sample_sizes": [2, 4], "excluded_aisles": ["missing", "other"]}
HEADER = "order_id,product_id,add_to_cart_order,reordered\n"


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "input" / "nested"
    d.mkdir(parents=True)
    (d / "aisles.csv").write_text("aisle_id,aisle\n1,fresh fruits\n2,milk\n6,other\n100,missing\n")
    (d / "products.csv").write_text(
        "product_id,product_name,aisle_id,department_id\n"
        '10,Banana,1,1\n11,"Apple, ""Gala""",1,1\n20,Milk,2,1\n60,Odd,6,1\n99,Unknown,100,1\n'
    )
    # User 1: orders 5, 3, 8 prior then 9 train. User 2: 1, 2, 4, 6 prior then 7 unpublished.
    (d / "orders.csv").write_text(
        "order_id,user_id,eval_set,order_number,order_dow,order_hour_of_day,days_since_prior_order\n"
        "5,1,prior,1,0,8,\n3,1,prior,2,0,8,1.0\n8,1,prior,3,0,8,1.0\n9,1,train,4,0,8,1.0\n"
        "1,2,prior,1,0,8,\n2,2,prior,2,0,8,1.0\n4,2,prior,3,0,8,1.0\n6,2,prior,4,0,8,1.0\n"
        "7,2,test,5,0,8,1.0\n"
    )
    (d / "order_products__prior.csv").write_text(
        HEADER
        + "5,20,2,0\n5,11,3,0\n5,10,1,0\n"  # rows out of cart order, two fruits
        + "3,10,1,0\n3,99,2,0\n"  # one missing-aisle product
        + "1,99,1,0\n1,60,2,0\n"  # no usable aisle: dropped
        + "2,20,1,0\n4,11,1,0\n"
        + "8,20,1,0\n8,10,2,0\n"  # last prior order of user 1
        + "6,10,1,0\n"  # last prior order of user 2, single item
    )
    (d / "order_products__train.csv").write_text(HEADER + "9,20,1,1\n9,11,2,0\n")
    return d


def counts(listed, no_rows=0, no_aisle=0, single=0):
    return {
        "in_orders_csv": listed,
        "removed_no_product_rows": no_rows,
        "removed_no_usable_aisle": no_aisle,
        "removed_single_product": single,
        "kept": listed - no_rows - no_aisle - single,
    }


def test_splits_and_baskets(raw, tmp_path):
    out = tmp_path / "cache"
    stats = run(raw, out, CONFIG)
    # Rows are ordered by order_id: 2, 3, 4, 5.
    assert load_baskets(out / "product_mine.pkl") == [[20], [10, 99], [11], [10, 20, 11]]
    assert load_baskets(out / "aisle_mine.pkl") == [[2], [1], [1], [1, 2]]
    assert load_baskets(out / "product_valid.pkl") == [[20, 10]]
    assert load_baskets(out / "product_test.pkl") == [[20, 11]]
    assert stats["order_counts"] == {
        "mine": counts(5, no_aisle=1),
        "valid": counts(2, single=1),
        "test": counts(1),
    }
    assert stats["mine"]["products"]["single_item_share"] == 0.5
    assert json.loads((out / "stats.json").read_text())["mine"]["orders"] == 4
    assert load_baskets(out / "names.pkl")["product"][11] == 'Apple, "Gala"'


def test_samples_do_not_depend_on_row_order(raw, tmp_path):
    run(raw, tmp_path / "a", CONFIG)
    for name in ("orders.csv", "order_products__prior.csv"):
        header, *rows = (raw / name).read_text().splitlines()
        random.Random(0).shuffle(rows)
        (raw / name).write_text("\n".join([header, *rows]) + "\n")
    run(raw, tmp_path / "b", CONFIG)
    for name in ("product_bench_2", "aisle_bench_2", "product_mine"):
        assert load_baskets(tmp_path / f"a/{name}.pkl") == load_baskets(tmp_path / f"b/{name}.pkl")


def test_samples_are_nested_and_follow_the_seed(raw, tmp_path):
    # 200 one-order-per-row baskets, each with its own product, so baskets identify orders.
    n = 200
    (raw / "products.csv").write_text(
        "product_id,product_name,aisle_id,department_id\n"
        + "".join(f"{i},p{i},1,1\n" for i in range(1, n + 2))
    )
    (raw / "orders.csv").write_text(
        "order_id,user_id,eval_set,order_number\n"
        + "".join(f"{i},1,prior,{i}\n" for i in range(1, n + 2))
    )
    (raw / "order_products__prior.csv").write_text(
        HEADER + "".join(f"{i},{i},1,0\n" for i in range(1, n + 2))
    )
    (raw / "order_products__train.csv").write_text(HEADER)

    def sample(seed, sizes):
        out = tmp_path / "cache"
        run(raw, out, {**CONFIG, "seed": seed, "sample_sizes": sizes})
        assert len(list(out.glob("product_bench_*.pkl"))) == len([s for s in sizes if s <= n])
        return [{b[0] for b in load_baskets(out / f"product_bench_{s}.pkl")} for s in sizes if s <= n]

    small, medium, large = sample(1, [20, 50, 100])
    assert (len(small), len(medium), len(large)) == (20, 50, 100)
    assert small < medium < large
    assert sample(1, [50, 1000]) == [medium]  # other sizes do not matter; too-large ones are skipped
    assert sample(2, [50]) != [medium]


def test_replicate_samples_use_their_own_seed(raw, tmp_path):
    config = {**CONFIG, "sample_sizes": [2], "replicate_size": 2, "replicate_seeds": [42, 7]}
    run(raw, tmp_path / "cache", config)
    main = load_baskets(tmp_path / "cache/product_bench_2.pkl")
    # The same seed gives the main sample again; aisle and product files hold the same orders.
    assert load_baskets(tmp_path / "cache/product_bench_2_seed42.pkl") == main
    assert len(load_baskets(tmp_path / "cache/aisle_bench_2_seed7.pkl")) == 2


def test_rejects_bad_input(raw, tmp_path):
    with pytest.raises(ValueError, match="excluded_aisles not found"):
        run(raw, tmp_path / "cache", {**CONFIG, "excluded_aisles": ["mising"]})
    prior = raw / "order_products__prior.csv"
    good = prior.read_text()
    prior.write_text(good + "5,10,4,0\n")
    with pytest.raises(ValueError, match="same product twice"):
        run(raw, tmp_path / "cache", CONFIG)
    prior.write_text(good + "9,10,1,0\n")  # order 9 is a train order
    with pytest.raises(ValueError, match="do not match orders.csv"):
        run(raw, tmp_path / "cache", CONFIG)


def test_find_raw_dir(raw, tmp_path):
    assert find_raw_dir(tmp_path / "input") == raw
    (raw / "products.csv").unlink()
    with pytest.raises(FileNotFoundError):
        find_raw_dir(tmp_path / "input")


def test_rejects_unknown_product(raw, tmp_path):
    with (raw / "order_products__prior.csv").open("a") as f:
        f.write("6,12345,2,0\n")
    with pytest.raises(ValueError, match="not in products.csv"):
        run(raw, tmp_path / "cache", CONFIG)


def test_algorithms_agree_on_output(raw, tmp_path):
    fim = pytest.importorskip("fim")
    run(raw, tmp_path / "cache", CONFIG)
    baskets = load_baskets(tmp_path / "cache" / "product_mine.pkl")
    # A negative supp is an absolute count in pyfim.
    results = [
        {(frozenset(items), count) for items, count in algorithm(baskets, supp=-1, report="a")}
        for algorithm in (fim.apriori, fim.fpgrowth, fim.eclat)
    ]
    assert results[0] == results[1] == results[2]
    assert (frozenset({10, 20}), 1) in results[0]
