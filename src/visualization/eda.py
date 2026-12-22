"""Draw the data figures for the report from the preprocessing cache.

Usage (from the repository root, after src.data.preprocess):
    python -m src.visualization.eda
    python -m src.visualization.eda --cache <cache dir> --output <figure dir>

Each figure is saved as a PNG with a CSV of the plotted numbers beside it.
    01 orders per split, before and after filtering
    02 aisle basket size, before and after removing duplicate and excluded aisles
    03 aisle support, before and after removing duplicate aisles
    04 phi correlation between the most common aisles
    05 item frequency by rank (long tail)
    06 what drives the cost of each algorithm as min_support falls

"Before" in 02 and 03 is one aisle entry per product, with no aisle excluded, on the same
orders as "after". Figure 01 shows the orders that were removed.
"""

import argparse
import csv
import json
from itertools import chain
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.data.preprocess import KAGGLE_OUTPUT, REPO_ROOT, load_baskets

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BEFORE, AFTER = "#9c9c9c", "#257de0"
LEVELS = {"product": ("Sản phẩm", "#f47230"), "aisle": ("Aisle", "#00b894")}
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])

SUPPORTS = (0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005)
TOP_SUPPORT_AISLES = 15
TOP_CORRELATION_AISLES = 20
MAX_SIZE_SHOWN = 30
BENCH_SIZE = 100_000


# --- Calculations -----------------------------------------------------------------------------


def flatten(baskets: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Return (items, sizes): all items end to end, and the length of each basket."""
    sizes = np.fromiter(map(len, baskets), dtype=np.int32, count=len(baskets))
    items = np.fromiter(chain.from_iterable(baskets), dtype=np.int32, count=int(sizes.sum()))
    return items, sizes


def phi_matrix(items: np.ndarray, sizes: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Phi coefficient (Pearson correlation of presence/absence) between the chosen items."""
    column = np.full(int(items.max()) + 1, -1)
    column[chosen] = np.arange(len(chosen))
    col = column[items]
    keep = col >= 0
    present = np.zeros((len(sizes), len(chosen)), dtype=np.float32)
    present[np.repeat(np.arange(len(sizes)), sizes)[keep], col[keep]] = 1
    p = present.mean(axis=0, dtype=np.float64)
    joint = np.zeros((len(chosen), len(chosen)))
    for block in np.array_split(present, max(1, len(sizes) // 500_000)):
        joint += block.T @ block  # blocks keep float32 counts exact
    sd = np.sqrt(p * (1 - p))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (joint / len(sizes) - np.outer(p, p)) / np.outer(sd, sd)


def neighbour_order(corr: np.ndarray) -> list[int]:
    """Order rows so that each one follows its most correlated unused neighbour."""
    order, left = [0], set(range(1, len(corr)))
    while left:
        order.append(max(left, key=lambda j: (np.nan_to_num(corr[order[-1], j], nan=-2), -j)))
        left.remove(order[-1])
    return order


def fp_tree_nodes(baskets: list[list[int]], rank: dict[int, int]) -> int:
    """Count FP-tree nodes (root excluded) for baskets reduced to the items in `rank`."""
    paths = sorted(sorted(rank[i] for i in basket if i in rank) for basket in baskets)
    nodes, previous = 0, []
    for path in paths:
        shared = 0
        for a, b in zip(previous, path):
            if a != b:
                break
            shared += 1
        nodes += len(path) - shared
        previous = path
    return nodes


def cost_drivers(baskets: list[list[int]], supports=SUPPORTS) -> list[dict]:
    """For each min_support, measure the quantity that drives each algorithm's cost."""
    items, _ = flatten(baskets)
    counts = np.bincount(items)
    by_frequency = sorted(np.flatnonzero(counts), key=lambda i: (-counts[i], i))
    rows = []
    for support in supports:
        # The tolerance stops 0.07 * 100 = 7.000000000000001 from excluding a count of 7.
        frequent = [int(i) for i in by_frequency if counts[i] >= support * len(baskets) - 1e-9]
        entries = int(counts[frequent].sum()) if frequent else 0
        nodes = fp_tree_nodes(baskets, {item: r for r, item in enumerate(frequent)})
        rows.append(
            {
                "min_support": support,
                "frequent_items": len(frequent),
                "apriori_candidate_pairs": len(frequent) * (len(frequent) - 1) // 2,
                "fp_tree_nodes": nodes,
                "fp_tree_nodes_share": nodes / entries if entries else float("nan"),
                "tid_list_entries": entries,
            }
        )
    return rows


# --- Drawing ----------------------------------------------------------------------------------


def compact(value: float, _pos=None) -> str:
    for unit, name in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= unit:
            return f"{value / unit:.3g}{name}"
    return f"{value:.3g}"


def style(ax, title: str, xlabel: str = "", ylabel: str = "", grid: str = "y") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0, which="both")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)


def save(fig, out: Path, name: str, rows: list[dict]) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}.png")


def draw_order_counts(stats: dict, out: Path) -> None:
    names = {"mine": "mine\n(học luật)", "valid": "valid\n(chọn ngưỡng)", "test": "test\n(đánh giá)"}
    rows = [{"split": s, **stats["order_counts"][s]} for s in names]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(rows))
    for key, offset, color, label in (
        ("in_orders_csv", -0.18, BEFORE, "Trước xử lý"),
        ("kept", 0.18, AFTER, "Sau xử lý"),
    ):
        values = [r[key] for r in rows]
        ax.barh(y + offset, values, height=0.32, color=color, label=label)
        for yi, v in zip(y + offset, values):
            ax.annotate(f"{v:,}", (v, yi), (4, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK)
    ax.set_yticks(y, [names[r["split"]] for r in rows])
    ax.invert_yaxis()
    ax.margins(x=0.14)
    ax.xaxis.set_major_formatter(FuncFormatter(compact))
    style(ax, "Số đơn hàng trước và sau xử lý", "Số đơn hàng", grid="x")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    save(fig, out, "01_order_counts", rows)


def draw_basket_size(before: np.ndarray, after: np.ndarray, excluded: list[str], out: Path) -> None:
    def shares(sizes: np.ndarray) -> np.ndarray:
        """Share of orders at each size; the last value is every size above the axis."""
        clipped = np.minimum(sizes, MAX_SIZE_SHOWN + 1)
        return np.bincount(clipped, minlength=MAX_SIZE_SHOWN + 2)[1:] / len(sizes)

    x = np.arange(1, MAX_SIZE_SHOWN + 1)
    b, a = shares(before), shares(after)
    fig, ax = plt.subplots(figsize=(8, 4))
    # The pooled tail goes in the legend: as a point on the line it would look like a peak.
    for y, sizes, color, label in ((b, before, BEFORE, "Trước"), (a, after, AFTER, "Sau")):
        ax.plot(x, y[:-1], color=color, linewidth=2,
                label=f"{label}: trung bình {sizes.mean():.1f}, {y[-1]:.1%} đơn trên {MAX_SIZE_SHOWN}")
    ax.set_xticks([1, 5, 10, 15, 20, 25, MAX_SIZE_SHOWN])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    removed = f"\nvà loại aisle không có nghĩa ({', '.join(excluded)})" if excluded else ""
    style(ax, f"Kích thước giỏ mức aisle, trước và sau khi khử trùng lặp{removed}",
          "Số aisle ghi nhận trong một đơn", "Tỷ lệ đơn hàng")
    ax.legend(frameon=False, labelcolor=INK)
    save(fig, out, "02_basket_size", [
        {"entries_per_order": size, "share_before": sb, "share_after": sa}
        for size, sb, sa in zip([*x, f">{MAX_SIZE_SHOWN}"], b, a)
    ])


def draw_aisle_support(before: np.ndarray, after: np.ndarray, n: int, names: dict, out: Path) -> None:
    top = np.argsort(-after, kind="stable")[:TOP_SUPPORT_AISLES]
    top = top[after[top] > 0]
    b, a = before[top] / n, after[top] / n
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(top) + 1.6))
    ax.hlines(y, a, b, color=GRID, linewidth=3, zorder=1)
    for values, color, label in ((b, BEFORE, "Trước: đếm mỗi sản phẩm một lần"),
                                 (a, AFTER, "Sau: đếm mỗi đơn một lần (support đúng)")):
        ax.scatter(values, y, s=70, color=color, edgecolor="white", linewidth=1.5, label=label, zorder=3)
    ax.set_yticks(y, [names[int(i)] for i in top])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    style(ax, f"Support của {len(top)} aisle phổ biến nhất, trước và sau khi khử trùng lặp",
          "Số lần ghi nhận / số đơn hàng", grid="x")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    save(fig, out, "03_aisle_support", [
        {"aisle": names[int(i)], "before": sb, "support": sa} for i, sb, sa in zip(top, b, a)
    ])


def draw_correlation(items, sizes, support_counts, names: dict, out: Path) -> None:
    chosen = np.argsort(-support_counts, kind="stable")[:TOP_CORRELATION_AISLES]
    chosen = chosen[support_counts[chosen] > 0]
    corr = phi_matrix(items, sizes, chosen)
    order = neighbour_order(corr)
    corr, labels = corr[np.ix_(order, order)], [names[int(chosen[i])] for i in order]
    rows = [{"aisle": label, **dict(zip(labels, row))} for label, row in zip(labels, corr.tolist())]
    shown = corr.copy()
    np.fill_diagonal(shown, np.nan)  # always 1; it would flatten every other colour
    limit = float(np.nanmax(np.abs(shown))) if np.isfinite(shown).any() else 1.0
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    image = ax.imshow(shown, cmap=DIVERGING, vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    for i, j in np.argwhere(np.isfinite(shown)):  # values, because the colour scale fits the data
        ax.text(j, i, f"{shown[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
    style(ax, f"Tương quan phi giữa {len(labels)} aisle phổ biến nhất\n"
              "Lưu ý: đơn lớn chứa nhiều aisle hơn, nên phi có thể dương dù hai aisle không liên quan riêng",
          grid="")
    ax.grid(which="minor", color="white", linewidth=1.5)
    bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    bar.set_label("Hệ số phi (dương: mua cùng nhiều hơn mức kỳ vọng nếu độc lập, âm: ít hơn)", color=MUTED)
    save(fig, out, "04_aisle_correlation", rows)


def draw_long_tail(counts: dict[str, np.ndarray], n: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rows = []
    for level, (label, color) in LEVELS.items():
        support = np.sort(counts[level][counts[level] > 0])[::-1] / n
        rank = np.arange(1, len(support) + 1)
        ax.plot(rank, support, color=color, linewidth=2, label=f"{label} ({len(support):,} mục)")
        rows += [{"level": level, "rank": r, "support": s} for r, s in zip(rank.tolist(), support.tolist())]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(compact))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.10g}%"))
    style(ax, "Phân phối đuôi dài: support theo thứ hạng", "Thứ hạng (thang log)", "Support (thang log)")
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    save(fig, out, "05_long_tail", rows)


def draw_cost_drivers(baskets: dict[str, list[list[int]]], source: str, out: Path) -> None:
    n = len(baskets["product"])
    data = {level: cost_drivers(baskets[level]) for level in LEVELS}
    panels = (
        ("apriori_candidate_pairs", "Apriori: số cặp ứng viên (bước k = 2)", True),
        ("fp_tree_nodes_share", "FP-Growth: số nút FP-tree / tổng lượt\nxuất hiện của mục phổ biến (thấp = nén tốt)", False),
        ("tid_list_entries", "Eclat: tổng độ dài TID-list\ncủa các mục đơn phổ biến", False),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax, (key, title, log) in zip(axes, panels):
        for level, (label, color) in LEVELS.items():
            y = [r[key] if r[key] or not log else float("nan") for r in data[level]]
            ax.plot(SUPPORTS, y, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", label=label)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(SUPPORTS[::2], [f"{s * 100:g}%" for s in SUPPORTS[::2]])
        ax.set_xticks([], minor=True)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1) if "share" in key else FuncFormatter(compact))
        style(ax, title, "min_support (giảm dần)")
    axes[0].legend(frameon=False, labelcolor=INK)
    fig.suptitle(f"Yếu tố ảnh hưởng đến chi phí của từng thuật toán ({source}, {n:,} đơn)", x=0.01, ha="left",
                 color=INK, fontsize=13)
    save(fig, out, "06_cost_drivers", [{"level": lv, **r} for lv in LEVELS for r in data[lv]])


def run(cache: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((cache / "stats.json").read_text(encoding="utf-8"))
    names = load_baskets(cache / "names.pkl")
    draw_order_counts(stats, out)

    products, product_sizes = flatten(load_baskets(cache / "product_mine.pkl"))
    aisles, aisle_sizes = flatten(load_baskets(cache / "aisle_mine.pkl"))
    n = len(aisle_sizes)
    aisle_of = np.zeros(max(names["product_to_aisle"]) + 1, dtype=np.int32)
    aisle_of[list(names["product_to_aisle"])] = list(names["product_to_aisle"].values())
    width = max(names["aisle"]) + 1
    aisle_after = np.bincount(aisles, minlength=width)
    draw_basket_size(product_sizes, aisle_sizes, stats["config"]["excluded_aisles"], out)
    draw_aisle_support(np.bincount(aisle_of[products], minlength=width), aisle_after, n, names["aisle"], out)
    draw_correlation(aisles, aisle_sizes, aisle_after, names["aisle"], out)
    draw_long_tail({"product": np.bincount(products), "aisle": aisle_after}, n, out)

    sizes = [s for s in stats["config"]["sample_sizes"] if (cache / f"product_bench_{s}.pkl").is_file()]
    name = f"bench_{min(sizes, key=lambda s: abs(s - BENCH_SIZE))}" if sizes else "mine"
    source = "mẫu ngẫu nhiên từ mine" if sizes else "toàn bộ mine"
    draw_cost_drivers({level: load_baskets(cache / f"{level}_{name}.pkl") for level in LEVELS}, source, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the data figures from the cache.")
    parser.add_argument("--cache", type=Path, default=KAGGLE_OUTPUT)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "figures")
    args = parser.parse_args()
    run(args.cache, args.output)
    print(f"figures written to {args.output}")


if __name__ == "__main__":
    main()
