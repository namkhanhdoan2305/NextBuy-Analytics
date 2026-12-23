"""Turn benchmark.csv into the comparison tables of the report.

Usage (from the repository root, after src.experiments.benchmark):
    python -m src.experiments.summary

Prints the tables and saves them as comparison.md. Every number is the median of the finished
repeats. A cell with a timeout or a crash shows that instead of a number.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

from src.data.cache import REPO_ROOT

DEFAULT_RESULTS = REPO_ROOT / "results" / "benchmark"
LEVELS = {"product": "Sản phẩm", "aisle": "Nhóm hàng"}
ALGORITHMS = {"apriori": "Apriori", "fpgrowth": "FP-Growth", "eclat": "Eclat", "declat": "dEclat"}
STATUS = {"timeout": "quá giờ", "failed": "lỗi", "skipped": "bỏ qua"}
TARGETS = (100, 1_000, 10_000, 100_000)
CELL = ("suite", "level", "dataset", "size", "min_support", "algorithm", "engine", "target")
NUMBERS = ("seconds", "read_seconds", "extra_mb", "itemsets", "candidates", "scans",
           "list_entries", "tree_nodes", "trees")  # fmt: skip


# --- Numbers ----------------------------------------------------------------------------------


def number(value: float, decimals: int = 0) -> str:
    """Write a number the Vietnamese way: 1.234,5."""
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def seconds_text(value: float) -> str:
    return number(value, 3 if value < 1 else 2 if value < 100 else 0)


def percent(support: float) -> str:
    return f"{support * 100:.4g}%".replace(".", ",")


def summarise(rows: list[dict]) -> dict[tuple, dict]:
    """Return {cell: status and medians}, joining the repeats of each cell."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[name] for name in CELL), []).append(row)
    cells = {}
    for key, repeats in groups.items():
        statuses = {row["status"] for row in repeats}
        status = next(s for s in ("timeout", "failed", "ok", "skipped") if s in statuses)
        cell = {**dict(zip(CELL, key)), "status": status}
        cell["size"], cell["min_support"] = int(cell["size"]), float(cell["min_support"])
        finished = [row for row in repeats if row["status"] == "ok"]
        for name in NUMBERS:
            values = [float(row[name]) for row in finished if row[name] != ""]
            cell[name] = median(values) if values else None
        cell["peak_reset"] = bool(finished) and all(r["peak_reset"] == "True" for r in finished)
        cells[key] = cell
    return cells


def pick(rows: list[dict], **wanted) -> list[dict]:
    """Return the cells with these values, in reading order."""
    order = (list(LEVELS), list(ALGORITHMS))
    found = [c for c in summarise(rows).values() if all(c[k] == v for k, v in wanted.items())]
    return sorted(found, key=lambda c: (order[0].index(c["level"]), -c["min_support"], c["size"],
                                        order[1].index(c["algorithm"])))


def itemset_counts(rows: list[dict]) -> dict[tuple[str, float], int]:
    """Return {(level, min_support): frequent itemsets} for the `support` suite."""
    cells = pick(rows, suite="support")
    return {(c["level"], c["min_support"]): int(c["itemsets"]) for c in cells if c["itemsets"]}


def target_name(itemsets: int) -> str:
    nearest = min(TARGETS, key=lambda target: abs(math.log(max(itemsets, 1) / target)))
    return f"~{number(nearest)} tập"


# --- Tables -----------------------------------------------------------------------------------


def time_columns(rows: list[dict], engine: str) -> dict[str, dict[tuple, dict]]:
    """Return {column title: {(level, algorithm): cell}}, easiest first."""
    counts = itemset_counts(rows)
    columns: dict[str, dict] = {f"~{number(t)} tập (giây)": {} for t in TARGETS}
    for cell in pick(rows, suite="support", engine=engine):
        itemsets = counts.get((cell["level"], cell["min_support"]))
        if itemsets:  # else no algorithm finished, so the column is unknown
            name = f"{target_name(itemsets)} (giây)"
            columns[name][cell["level"], cell["algorithm"]] = cell
    for cell in sorted(pick(rows, suite="scale", engine=engine), key=lambda c: c["size"]):
        name = f"{number(cell['size'])} đơn (giây)"
        columns.setdefault(name, {})[cell["level"], cell["algorithm"]] = cell
    return {name: cells for name, cells in columns.items() if cells}


def memory_text(cell: dict) -> str:
    if cell["status"] != "ok":
        return STATUS[cell["status"]]
    return number(cell["extra_mb"], 1) if cell["peak_reset"] else "không đo được"


def main_table(rows: list[dict], engine: str = "pyfim_basic") -> list[dict]:
    """Time and memory of every algorithm, one line each. The fastest of a column is bold."""
    columns = time_columns(rows, engine)
    support = pick(rows, suite="support", engine=engine)
    # Sorted by falling support, so the last cell of an algorithm is its hardest one.
    hardest = {(c["level"], c["algorithm"]): c for c in support}
    present = {key for cells in columns.values() for key in cells}
    table = []
    for level, level_name in LEVELS.items():
        for algorithm, algorithm_name in ALGORITHMS.items():
            if (level, algorithm) not in present:
                continue
            line = {"Mức": level_name, "Thuật toán": algorithm_name}
            for name, cells in columns.items():
                cell = cells.get((level, algorithm))
                times = [c["seconds"] for (lv, _), c in cells.items() if lv == level and c["status"] == "ok"]
                if cell is None:
                    line[name] = "–"
                elif cell["status"] != "ok":
                    line[name] = STATUS[cell["status"]]
                else:
                    text = seconds_text(cell["seconds"])
                    line[name] = f"**{text}**" if cell["seconds"] == min(times) else text
            if (level, algorithm) in hardest:
                line["Bộ nhớ (MB)"] = memory_text(hardest[level, algorithm])
            table.append(line)
    return table


def support_table(rows: list[dict]) -> list[dict]:
    """Which min_support stands behind each `~n tập` column."""
    reading: dict[tuple, list[float]] = {}
    for cell in pick(rows, suite="support", engine="pyfim_basic"):
        if cell["read_seconds"] is not None:
            reading.setdefault((cell["level"], cell["min_support"]), []).append(cell["read_seconds"])
    return [
        {
            "Mức": LEVELS[level], "Cột": target_name(itemsets), "min_support": percent(support),
            "Số tập phổ biến": number(itemsets),
            "Chép dữ liệu vào pyfim (giây)": seconds_text(median(reading[level, support]))
            if (level, support) in reading else "–",
        }
        for (level, support), itemsets in itemset_counts(rows).items()
    ]  # fmt: skip


def work_text(cell: dict) -> str:
    if cell["status"] != "ok":
        return STATUS[cell["status"]]
    if cell["algorithm"] == "apriori":
        return f"{number(cell['candidates'])} ứng viên, {number(cell['scans'])} lần quét"
    if cell["algorithm"] == "fpgrowth":
        return f"{number(cell['tree_nodes'])} nút trong {number(cell['trees'])} cây"
    return f"{number(cell['list_entries'])} mã đơn đã lưu"


def work_table(rows: list[dict]) -> list[dict]:
    """Work counted by our own Python versions."""
    return [
        {
            "Mức": LEVELS[c["level"]], "min_support": percent(c["min_support"]),
            "Thuật toán": ALGORITHMS[c["algorithm"]], "Khối lượng việc": work_text(c),
            "Thời gian (giây)": seconds_text(c["seconds"]) if c["status"] == "ok" else STATUS[c["status"]],
        }
        for c in pick(rows, suite="python")
    ]  # fmt: skip


def engine_table(rows: list[dict]) -> list[dict]:
    """The fastest algorithm of each engine and sample: does the winner stay the same?"""
    groups: dict[tuple, list[dict]] = {}
    for suite in ("support", "seeds", "python"):
        for c in pick(rows, suite=suite):
            groups.setdefault((c["level"], c["min_support"], c["engine"], c["dataset"]), []).append(c)
    table = []
    for (level, support, engine, dataset), cells in groups.items():
        finished = [c for c in cells if c["status"] == "ok"]
        best = min(finished, key=lambda c: c["seconds"], default=None)
        table.append({
            "Mức": LEVELS[level], "min_support": percent(support), "Bản cài đặt": engine,
            "Mẫu": dataset,
            "Nhanh nhất": f"{ALGORITHMS[best['algorithm']]} ({seconds_text(best['seconds'])} giây)"
            if best else "không có",
        })  # fmt: skip
    return table


def condensed_table(rows: list[dict]) -> list[dict]:
    lines: dict[tuple, dict] = {}
    names = {"all": "Tất cả", "closed": "Tập đóng", "maximal": "Tập tối đại"}
    for c in pick(rows, suite="condensed"):
        line = lines.setdefault((c["level"], c["min_support"]), {
            "Mức": LEVELS[c["level"]], "min_support": percent(c["min_support"]),
            **dict.fromkeys(names.values(), "–"),
        })  # fmt: skip
        line[names[c["target"]]] = number(c["itemsets"]) if c["status"] == "ok" else STATUS[c["status"]]
    return list(lines.values())


def to_markdown(table: list[dict]) -> str:
    if not table:
        return "_Chưa có số liệu._"
    names = list(table[0])
    lines = [names, *([line.get(name, "–") for name in names] for line in table)]
    text = [f"| {' | '.join(line)} |" for line in lines]
    return "\n".join([text[0], "|" + "---|" * len(names), *text[1:]])


def run(results: Path) -> list[str]:
    """Return one Markdown section per table and save them all as comparison.md."""
    path = results / "benchmark.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run src.experiments.benchmark first")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sections = [
        f"### {title}\n\n{note}\n\n{to_markdown(table)}"
        for title, note, table in (
            ("Bảng 1. So sánh thời gian và bộ nhớ",
             "Bản `pyfim_basic`. Số in đậm là nhanh nhất trong cùng mức. Bộ nhớ đo ở `min_support` thấp nhất. "
             "Các cột \"tập\" đo trên cùng một mẫu, các cột \"đơn\" giữ nguyên `min_support` và tăng số đơn.",
             main_table(rows)),
            ("Bảng 2. Mỗi cột \"tập\" ứng với ngưỡng nào",
             "Cột cuối là thời gian chép dữ liệu, đã nằm trong thời gian ở bảng 1.", support_table(rows)),
            ("Bảng 3. Khối lượng việc", "Do bản Python tự viết đếm lại.", work_table(rows)),
            ("Bảng 4. Đổi bản cài đặt hoặc đổi mẫu thì ai nhanh nhất",
             "Nếu tên thuật toán thay đổi, kết luận ở bảng 1 phụ thuộc vào cách cài đặt hoặc vào mẫu.",
             engine_table(rows)),
            ("Bảng 5. Số tập phổ biến, tập đóng, tập tối đại", "Tìm bằng FP-Growth.", condensed_table(rows)),
        )
    ]  # fmt: skip
    (results / "comparison.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return sections


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the comparison tables.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    print("\n\n".join(run(parser.parse_args().results)))


if __name__ == "__main__":
    main()
