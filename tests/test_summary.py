import csv

import pytest

from src.experiments.benchmark import FIELDS
from src.experiments.summary import (
    condensed_table,
    engine_table,
    main_table,
    run,
    summarise,
    support_table,
    to_markdown,
    work_table,
)


def row(**changes):
    base = dict.fromkeys(FIELDS, "")
    base.update(
        suite="support", level="product", dataset="bench_100000", size="100000", min_support="0.1",
        min_count="10", algorithm="eclat", engine="pyfim_basic", target="all", repeat="0",
        status="ok", seconds="1.0", read_seconds="0.1", extra_mb="5.0", peak_reset="True",
        itemsets="110",
    )  # fmt: skip
    return {**base, **changes}


def column(table, name):
    return {(line["Mức"], line["Thuật toán"]): line[name] for line in table}


def test_summarise_takes_the_median_of_the_finished_repeats():
    rows = [row(repeat=str(i), seconds=s) for i, s in enumerate(["1.0", "9.0", "2.0"])]
    (cell,) = summarise(rows).values()
    assert (cell["status"], cell["seconds"], cell["itemsets"]) == ("ok", 2.0, 110)


def test_one_timeout_marks_the_cell_but_a_used_up_budget_does_not():
    ok = [row(repeat="0"), row(repeat="1", seconds="3.0")]
    (cell,) = summarise([*ok, row(repeat="2", status="timeout", seconds="")]).values()
    assert cell["status"] == "timeout"
    (cell,) = summarise([*ok, row(repeat="2", status="skipped", seconds="")]).values()
    assert (cell["status"], cell["seconds"]) == ("ok", 2.0)
    (cell,) = summarise([row(status="skipped", seconds="")]).values()
    assert cell["status"] == "skipped"


def results():
    rows = []
    for algorithm, seconds in (("apriori", "4.0"), ("fpgrowth", "0.5"), ("eclat", "1.25")):
        rows.append(row(algorithm=algorithm, seconds=seconds))
        rows.append(row(algorithm=algorithm, seconds=seconds, engine="pyfim_default"))
        rows.append(row(algorithm=algorithm, seconds="12.5", min_support="0.01", itemsets="9000",
                        extra_mb="42.4"))
        rows.append(row(suite="scale", algorithm=algorithm, dataset="bench_20000", size="20000",
                        seconds=seconds))
    # Apriori did not finish the hard support.
    rows[2].update(status="timeout", seconds="", extra_mb="", itemsets="", peak_reset="")
    rows.append(row(suite="python", engine="python", algorithm="apriori", candidates="1234567",
                    scans="3", read_seconds="", dataset="bench_20000", size="20000"))
    rows.append(row(suite="python", engine="python", algorithm="eclat", list_entries="50",
                    read_seconds="", dataset="bench_20000", size="20000"))
    for target, itemsets in (("all", "110"), ("closed", "100"), ("maximal", "40")):
        rows.append(row(suite="condensed", algorithm="fpgrowth", engine="pyfim_default",
                        target=target, itemsets=itemsets))
    return rows


def test_main_table_puts_each_support_under_its_number_of_itemsets():
    table = main_table(results())
    assert [(line["Mức"], line["Thuật toán"]) for line in table] == [
        ("Sản phẩm", "Apriori"), ("Sản phẩm", "FP-Growth"), ("Sản phẩm", "Eclat"),
    ]  # fmt: skip
    easy = column(table, "~100 tập (giây)")
    assert easy["Sản phẩm", "FP-Growth"] == "**0,500**"  # the fastest one stands out
    assert easy["Sản phẩm", "Eclat"] == "1,25"
    hard = column(table, "~10.000 tập (giây)")
    assert hard["Sản phẩm", "Apriori"] == "quá giờ"
    assert "~1.000 tập (giây)" not in table[0]  # no support reached it, so no empty column
    assert column(table, "20.000 đơn (giây)")["Sản phẩm", "Apriori"] == "4,00"


def test_main_table_shows_memory_only_when_it_was_measured_properly():
    rows = results()
    assert column(main_table(rows), "Bộ nhớ (MB)")["Sản phẩm", "Eclat"] == "42,4"
    for r in rows:
        r["peak_reset"] = "False"
    assert column(main_table(rows), "Bộ nhớ (MB)")["Sản phẩm", "Eclat"] == "không đo được"


def test_support_table_lists_what_each_column_means():
    first, second = support_table(results())
    assert (first["min_support"], first["Số tập phổ biến"], first["Cột"]) == ("10%", "110", "~100 tập")
    assert (second["min_support"], second["Số tập phổ biến"]) == ("1%", "9.000")


def test_work_table_shows_each_algorithm_in_its_own_unit():
    table = column(work_table(results()), "Khối lượng việc")
    assert table["Sản phẩm", "Apriori"] == "1.234.567 ứng viên, 3 lần quét"
    assert table["Sản phẩm", "Eclat"] == "50 mã đơn đã lưu"


def test_engine_table_names_the_fastest_algorithm_of_each_engine():
    table = {(r["Bản cài đặt"], r["min_support"]): r["Nhanh nhất"] for r in engine_table(results())}
    assert table["pyfim_basic", "10%"] == "FP-Growth (0,500 giây)"
    assert table["pyfim_default", "10%"] == "FP-Growth (0,500 giây)"


def test_condensed_table():
    (line,) = condensed_table(results())
    assert (line["Tất cả"], line["Tập đóng"], line["Tập tối đại"]) == ("110", "100", "40")


def test_to_markdown():
    assert to_markdown([{"a": "1", "b": "x"}]) == "| a | b |\n|---|---|\n| 1 | x |"
    assert to_markdown([]) == "_Chưa có số liệu._"


def write(path, rows):
    with (path / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_run_saves_every_table(tmp_path):
    write(tmp_path, results())
    sections = run(tmp_path)
    text = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert len(sections) == 5
    assert all(section in text for section in sections)
    assert "quá giờ" in text


def test_run_explains_missing_results(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.experiments.benchmark"):
        run(tmp_path)
