"""Draw benchmark charts and turn FP-Growth rules into shelf-layout zones & promo combos.

Usage (from the repository root, after src.experiments.benchmark and src.experiments.rules):
    python -m src.visualization.insights
    python -m src.visualization.insights --only benchmark
    python -m src.visualization.insights --only rules

Outputs:
    results/figures/07_benchmark_runtime.png (+ .csv)  Runtime vs min_support (pyfim_basic)
    results/figures/08_benchmark_scale.png   (+ .csv)  Runtime vs sample size (pyfim_basic)
    results/figures/09_aisle_network.png     (+ .csv)  Aisle co-occurrence network & shelf zones
    results/figures/10_combo_landscape.png   (+ .csv)  Support vs Lift of cross-aisle product combos
    results/rules/insights.md                          Actionable shelf-layout & combo recommendations
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.ticker import FuncFormatter

from src.data.cache import REPO_ROOT
from src.experiments.summary import ALGORITHMS, LEVELS, number, percent, pick, to_markdown
from src.visualization.eda import GRID, INK, MUTED, compact, save, style

DEFAULT_BENCHMARK = REPO_ROOT / "results" / "benchmark"
DEFAULT_RULES = REPO_ROOT / "results" / "rules"
DEFAULT_FIGURES = REPO_ROOT / "results" / "figures"

ALGO_COLORS = {
    "apriori": "#d62728",
    "fpgrowth": "#00b894",
    "eclat": "#257de0",
    "declat": "#8e44ad",
}
ALGO_MARKERS = {"apriori": "s", "fpgrowth": "o", "eclat": "^", "declat": "D"}
ZONE_PALETTE = ("#257de0", "#00b894", "#f47230", "#8e44ad", "#e84393", "#00cec9", "#fdcb6e", "#636e72")

MAX_NETWORK_EDGES = 45
TOP_COMBOS_SHOWN = 10
HIGH_VOLUME_MIN_LIFT = 1.5
HIGH_LIFT_MIN_LIFT = 2.0
MAX_PER_CONSEQUENT = 2


# --- Data loading & business logic ------------------------------------------------------------


def load_rules_csv(path: Path) -> list[dict]:
    """Read aisle_rules.csv or product_rules.csv (written with utf-8-sig)."""
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("X") or not row.get("Y"):
                continue
            rows.append(
                {
                    "X": row["X"],
                    "Y": row["Y"],
                    "count": int(row["count"]),
                    "support": float(row["support"]),
                    "confidence": float(row["confidence"]),
                    "lift": float(row["lift"]),
                    "zhang": float(row["zhang"]),
                    "same_aisle": (row.get("same_aisle") or "False").strip().lower() == "true",
                }
            )
    return rows


def build_aisle_graph(aisle_rules: list[dict], max_edges: int = MAX_NETWORK_EDGES) -> nx.Graph:
    """Build an undirected weighted graph of strongly associated aisle pairs.

    Edges are ranked by (zhang, lift, support) and weighted by Zhang's metric (normalized in (0, 1])
    so community detection is not distorted by the >= 1.0 baseline of raw lift.
    """
    pair_rules = [
        r for r in aisle_rules if " + " not in r["X"] and r["lift"] > 1.0 and r["zhang"] > 0.0
    ]
    pair_rules.sort(key=lambda r: (-r["zhang"], -r["lift"], -r["support"], r["X"], r["Y"]))
    graph = nx.Graph()
    for r in pair_rules:
        if graph.number_of_edges() >= max_edges:
            break
        u, v = r["X"], r["Y"]
        if u == v or graph.has_edge(u, v):
            continue
        graph.add_edge(
            u,
            v,
            weight=r["zhang"],
            lift=r["lift"],
            support=r["support"],
            confidence=r["confidence"],
            zhang=r["zhang"],
            count=r["count"],
        )
    return graph


def detect_shelf_zones(graph: nx.Graph) -> list[dict]:
    """Cluster the aisle network into supermarket zones via greedy modularity maximization."""
    if graph.number_of_nodes() == 0:
        return []
    if graph.number_of_edges() == 0:
        communities = [{node} for node in sorted(graph.nodes())]
    else:
        communities = list(nx.algorithms.community.greedy_modularity_communities(graph, weight="weight"))

    weighted_deg = dict(graph.degree(weight="weight"))
    # Deterministic ordering: largest zone first, then alphabetically by top aisle.
    ordered_communities = sorted(
        communities,
        key=lambda c: (-len(c), sorted(c, key=lambda n: (-weighted_deg[n], n))),
    )
    zones = []
    for idx, comm in enumerate(ordered_communities, 1):
        aisles = sorted(comm, key=lambda n: (-weighted_deg[n], n))
        internal = [
            (u, v, d["lift"], d["zhang"], d["support"])
            for u, v, d in graph.edges(comm, data=True)
            if u in comm and v in comm
        ]
        internal.sort(key=lambda e: (-e[2], -e[3], -e[4], e[0], e[1]))
        top_pair = f"{internal[0][0]} ↔ {internal[0][1]} (lift {number(internal[0][2], 2)})" if internal else "–"
        mean_lift = float(np.mean([e[2] for e in internal])) if internal else 0.0
        zones.append(
            {
                "zone_id": idx,
                "aisles": aisles,
                "size": len(aisles),
                "mean_lift": mean_lift,
                "top_pair": top_pair,
            }
        )
    return zones


def _take_diverse(candidates: list[dict], top_n: int, max_per_product: int) -> list[dict]:
    """Pick up to `top_n` rules while capping how many times any product appears in X or Y."""
    picked, seen = [], Counter()
    for r in candidates:
        products = (*r["X"].split(" + "), r["Y"])
        if any(seen[p] >= max_per_product for p in products):
            continue
        picked.append(r)
        seen.update(products)
        if len(picked) == top_n:
            break
    return picked


def segment_combos(
    product_rules: list[dict],
    top_n: int = TOP_COMBOS_SHOWN,
    high_volume_min_lift: float = HIGH_VOLUME_MIN_LIFT,
    high_lift_min_lift: float = HIGH_LIFT_MIN_LIFT,
    max_per_consequent: int = MAX_PER_CONSEQUENT,
) -> tuple[list[dict], list[dict]]:
    """Split cross-aisle product rules into two distinct, actionable promo tiers.

    Tier 1 (high_volume): highest order count/support with lift >= high_volume_min_lift.
    Tier 2 (high_lift):   strongest complementary pairs (lift >= high_lift_min_lift),
                          excluding Tier 1 to avoid duplicates and capping repeated products across X and Y.
    """
    cross_aisle = [r for r in product_rules if not r["same_aisle"]]
    eligible_volume = sorted(
        (r for r in cross_aisle if r["lift"] >= high_volume_min_lift),
        key=lambda r: (-r["count"], -r["lift"], r["X"], r["Y"]),
    )
    high_volume = _take_diverse(eligible_volume, top_n, max_per_consequent)
    seen_keys = {(r["X"], r["Y"]) for r in high_volume}
    eligible_lift = sorted(
        (r for r in cross_aisle if r["lift"] >= high_lift_min_lift and (r["X"], r["Y"]) not in seen_keys),
        key=lambda r: (-r["lift"], -r["count"], r["X"], r["Y"]),
    )
    high_lift = _take_diverse(eligible_lift, top_n, max_per_consequent)
    return high_volume, high_lift


def _combo_table(rules: list[dict]) -> list[dict]:
    return [
        {
            "Sản phẩm mua (X)": r["X"].replace("|", "/"),
            "Gợi ý ghép combo (Y)": r["Y"].replace("|", "/"),
            "Số đơn": number(r["count"]),
            "Support": percent(r["support"]),
            "Confidence": f"{number(r['confidence'] * 100, 1)}%",
            "Lift": number(r["lift"], 2),
            "Zhang": number(r["zhang"], 2),
        }
        for r in rules
    ]


def build_insights_markdown(
    zones: list[dict],
    aisle_rules: list[dict],
    high_volume: list[dict],
    high_lift: list[dict],
    max_edges: int = MAX_NETWORK_EDGES,
    high_volume_min_lift: float = HIGH_VOLUME_MIN_LIFT,
    high_lift_min_lift: float = HIGH_LIFT_MIN_LIFT,
) -> str:
    """Build actionable Vietnamese Markdown recommendations for shelf layout & promo combos."""
    sections = []

    # 1. Shelf layout zones
    total_aisles = sum(z["size"] for z in zones)
    zone_rows = [
        {
            "Khu vực (Zone)": f"Zone {z['zone_id']}",
            "Số kệ": str(z["size"]),
            "Lift TB nội khu": number(z["mean_lift"], 2) if z["mean_lift"] else "–",
            "Các nhóm hàng (aisle) nên bố trí liền kề": ", ".join(z["aisles"]),
            "Liên kết mạnh nhất": z["top_pair"],
        }
        for z in zones
    ]
    top_support_pairs = sorted(
        [r for r in aisle_rules if " + " not in r["X"]],
        key=lambda r: (-r["support"], -r["lift"]),
    )[:5]
    anchor_note = (
        ", ".join(f"**{r['X']} – {r['Y']}** ({percent(r['support'])})" for r in top_support_pairs)
        if top_support_pairs
        else "chưa có dữ liệu"
    )
    sections.append(
        "### 1. Đề xuất sắp xếp kệ hàng theo khu vực (từ luật mức `aisle`)\n\n"
        f"Từ tối đa **{max_edges} cặp nhóm hàng liên kết chặt nhất** (xếp theo `Zhang`, trọng số đồ thị = `Zhang`), "
        f"thuật toán phân cụm Greedy Modularity gom **{total_aisles} nhóm hàng** thành **{len(zones)} Khu vực (Zone)** sau:\n\n"
        f"{to_markdown(zone_rows)}\n\n"
        "**Gợi ý vận hành siêu thị (cân bằng giữa tiện lợi và lưu lượng):**\n"
        "- **Đặt liền kề (Cross-merchandising):** Các nhóm hàng bổ trợ trong cùng một Zone (đặc biệt là cặp có `Lift` cao nhất mỗi Zone) nên đặt cùng lối đi hoặc kệ đối diện để kích thích mua kèm.\n"
        f"- **Đánh đổi giãn cách tạo lưu lượng (Traffic-flow trade-off):** Với các nhóm thiết yếu có độ phủ rất lớn ({anchor_note}), nếu chúng thuộc **hai ngành hàng khác nhau** (ví dụ: đồ tươi sống vs. sữa/bánh mì) và không bị ràng buộc chung chuỗi lạnh, siêu thị vật lý có thể cân nhắc đặt giãn cách để kéo dài hành trình khách đi qua các kệ biên lợi nhuận cao hơn (trong khi vẫn giữ các nhóm cùng chuỗi lạnh như rau – trái cây cạnh nhau)."
    )

    # 2. Actionable promo combos
    sections.append(
        "### 2. Đề xuất chiến lược Combo khuyến mãi (từ luật mức `product`, khác nhóm hàng)\n\n"
        "Các combo khác nhóm hàng được tách thành **2 nhóm chiến dịch** tách biệt (có giới hạn tối đa "
        f"{MAX_PER_CONSEQUENT} luật chung cùng một sản phẩm gợi ý `Y` để đảm bảo đa dạng danh mục):\n\n"
        f"#### 2.1. Combo lưu lượng cao (`Lift ≥ {number(high_volume_min_lift, 1)}`, ưu tiên số đơn hàng)\n\n"
        "Phù hợp làm **khuyến mãi đại trà / banner trang chủ / kệ đầu dãy (end-cap)** nhờ độ phủ khách hàng lớn:\n\n"
        f"{to_markdown(_combo_table(high_volume))}\n\n"
        f"#### 2.2. Combo bổ trợ mạnh (`Lift ≥ {number(high_lift_min_lift, 1)}`, ưu tiên độ gắn kết, không trùng nhóm trên)\n\n"
        "Phù hợp **bán chéo theo ngữ cảnh (cross-selling trong giỏ hàng)** hoặc **ghép hàng ngách đi kèm món chính**:\n\n"
        f"{to_markdown(_combo_table(high_lift))}"
    )

    # 3. Threats to Validity
    sections.append(
        "### 3. Giới hạn áp dụng thực tế (Threats to Validity)\n\n"
        "- **Ngoại suy từ app online sang siêu thị vật lý:** Instacart là nền tảng đặt hàng trực tuyến; `aisle` là danh mục hiển thị trên ứng dụng chứ không phải vị trí kệ vật lý thực tế. Khi áp dụng cho siêu thị truyền thống cần xét thêm ràng buộc hạ tầng (tủ mát, tủ đông, thực phẩm tươi sống vs. hóa phẩm).\n"
        "- **Tương quan không đồng nghĩa nhân quả (Margin Cannibalization):** Các luật tìm được phản ánh hành vi mua chung trong lịch sử, chưa chứng minh tác động tăng doanh số khi giảm giá. Giảm giá combo cho những cặp khách vốn đã tự mua chung có thể làm giảm biên lợi nhuận; khi triển khai thực tế cần kiểm chứng bằng **A/B testing** (online) hoặc thử nghiệm thí điểm tại một số cửa hàng.\n"
        "- **Thiên lệch theo nhóm khách mua thường xuyên (Heavy-user bias):** FP-Growth tính trọng số đều theo từng đơn hàng trong khi số đơn của mỗi khách trên Instacart dao động mạnh (từ 3 đến 99 đơn `prior`), nên tập luật nghiêng nhiều hơn về thói quen của nhóm khách hàng trung thành.\n"
        "- **Thiếu thông tin giá bán và biên lợi nhuận:** Luật kết hợp cổ điển coi mọi sản phẩm bình đẳng theo tần suất. Để tối ưu trực tiếp doanh thu/lợi nhuận, hướng phát triển tiếp theo là **High-Utility Itemset Mining (HUIM)**.\n"
        "- **Chưa xét thứ tự mua giữa các lần đi siêu thị:** Bài toán hiện tại phân tích đồng xuất hiện trong cùng một giỏ hàng; hành vi mua lặp lại theo chu kỳ có thể mở rộng bằng **Sequential Pattern Mining**."
    )

    return "\n\n".join(sections) + "\n"


# --- Plotting ---------------------------------------------------------------------------------


def _shared_legend(fig, axes) -> None:
    """Attach one merged legend covering every algorithm plotted across both panels."""
    merged = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            merged.setdefault(label, handle)
    if merged:
        fig.legend(
            merged.values(),
            merged.keys(),
            frameon=False,
            loc="upper right",
            ncol=len(merged),
            labelcolor=INK,
        )


def draw_benchmark_runtime(bench_rows: list[dict], out: Path, engine: str = "pyfim_basic") -> bool:
    """Plot runtime (log scale) vs falling min_support for both levels."""
    cells = pick(bench_rows, suite="support", engine=engine)
    if not cells:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    csv_rows = []
    plotted_any = False
    for ax, (level, level_name) in zip(axes, LEVELS.items()):
        level_cells = [c for c in cells if c["level"] == level]
        supports = sorted({c["min_support"] for c in level_cells}, reverse=True)
        axis_has_points = False
        for algo, algo_name in ALGORITHMS.items():
            algo_cells = [c for c in level_cells if c["algorithm"] == algo]
            ok = [
                c
                for c in algo_cells
                if c["status"] == "ok" and c["seconds"] is not None and c["seconds"] > 0
            ]
            if ok:
                plotted_any = True
                axis_has_points = True
                ax.plot(
                    [c["min_support"] for c in ok],
                    [c["seconds"] for c in ok],
                    color=ALGO_COLORS[algo],
                    marker=ALGO_MARKERS[algo],
                    linewidth=2,
                    markersize=7,
                    markeredgecolor="white",
                    label=algo_name,
                )
            for c in algo_cells:
                csv_rows.append(
                    {
                        "level": level,
                        "algorithm": algo,
                        "min_support": c["min_support"],
                        "status": c["status"],
                        "seconds": c["seconds"] if c["seconds"] is not None else "",
                        "extra_mb": c["extra_mb"] if c["extra_mb"] is not None else "",
                    }
                )
        if supports:
            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.set_xticks(supports, [f"{s * 100:.3g}%" for s in supports])
            ax.set_xticks([], minor=True)
        if axis_has_points:
            ax.set_yscale("log")
        style(ax, f"Mức {level_name} ({engine})", "min_support (giảm dần)", "Thời gian chạy (giây, thang log)")
    if not plotted_any:
        plt.close(fig)
        return False
    _shared_legend(fig, axes)
    fig.suptitle("Thời gian thực thi các thuật toán khi giảm ngưỡng min_support", x=0.01, ha="left", color=INK, fontsize=12)
    save(fig, out, "07_benchmark_runtime", csv_rows)
    return True


def draw_benchmark_scale(bench_rows: list[dict], out: Path, engine: str = "pyfim_basic") -> bool:
    """Plot runtime vs number of orders (20k -> 200k) for both levels."""
    cells = pick(bench_rows, suite="scale", engine=engine)
    if not cells:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    csv_rows = []
    plotted_any = False
    for ax, (level, level_name) in zip(axes, LEVELS.items()):
        level_cells = sorted((c for c in cells if c["level"] == level), key=lambda c: c["size"])
        sizes = sorted({c["size"] for c in level_cells})
        for algo, algo_name in ALGORITHMS.items():
            algo_cells = [c for c in level_cells if c["algorithm"] == algo]
            ok = [c for c in algo_cells if c["status"] == "ok" and c["seconds"] is not None]
            if ok:
                plotted_any = True
                ax.plot(
                    [c["size"] for c in ok],
                    [c["seconds"] for c in ok],
                    color=ALGO_COLORS[algo],
                    marker=ALGO_MARKERS[algo],
                    linewidth=2,
                    markersize=7,
                    markeredgecolor="white",
                    label=algo_name,
                )
            for c in algo_cells:
                csv_rows.append(
                    {
                        "level": level,
                        "algorithm": algo,
                        "size": c["size"],
                        "min_support": c["min_support"],
                        "status": c["status"],
                        "seconds": c["seconds"] if c["seconds"] is not None else "",
                    }
                )
        if sizes:
            ax.set_xticks(sizes, [compact(s) for s in sizes])
        ax.set_ylim(bottom=0)
        style(ax, f"Mức {level_name} ({engine})", "Số đơn hàng", "Thời gian chạy (giây)")
    if not plotted_any:
        plt.close(fig)
        return False
    _shared_legend(fig, axes)
    fig.suptitle("Khả năng mở rộng của các thuật toán theo quy mô dữ liệu", x=0.01, ha="left", color=INK, fontsize=12)
    save(fig, out, "08_benchmark_scale", csv_rows)
    return True


def draw_aisle_network(graph: nx.Graph, zones: list[dict], out: Path) -> bool:
    """Draw the aisle co-occurrence network colored by detected shelf zones."""
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0 or not zones:
        return False
    node_to_zone = {aisle: z["zone_id"] for z in zones for aisle in z["aisles"]}
    weighted_deg = dict(graph.degree(weight="weight"))
    pos = nx.spring_layout(graph, seed=42, weight="weight", k=1.15 / np.sqrt(max(graph.number_of_nodes(), 1)))

    fig, ax = plt.subplots(figsize=(11, 8))
    lifts = [d["lift"] for _, _, d in graph.edges(data=True)]
    min_lift, max_lift = min(lifts), max(lifts)
    widths = [
        1.0 + 3.5 * ((d["lift"] - min_lift) / (max_lift - min_lift) if max_lift > min_lift else 0.5)
        for _, _, d in graph.edges(data=True)
    ]
    nx.draw_networkx_edges(graph, pos, ax=ax, width=widths, alpha=0.45, edge_color="#888888")

    for z in zones:
        color = ZONE_PALETTE[(z["zone_id"] - 1) % len(ZONE_PALETTE)]
        nodes = z["aisles"]
        sizes = [220 + 280 * weighted_deg[n] for n in nodes]
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=nodes,
            node_size=sizes,
            node_color=color,
            edgecolors="white",
            linewidths=1.5,
            alpha=0.92,
            label=f"Zone {z['zone_id']} ({z['size']} kệ)",
            ax=ax,
        )

    nx.draw_networkx_labels(
        graph,
        pos,
        ax=ax,
        font_size=7.5,
        font_color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.2},
    )
    ax.set_title(
        f"Mạng lưới liên kết nhóm hàng (aisle) và phân cụm {len(zones)} khu vực kệ hàng\n"
        "Phân cụm theo trọng số Zhang; độ dày cạnh tỷ lệ với Lift",
        loc="left",
        fontsize=11,
        color=INK,
        pad=10,
    )
    ax.axis("off")
    ax.legend(frameon=False, loc="lower left", ncol=min(len(zones), 4), fontsize=8.5, labelcolor=INK)

    csv_rows = [
        {
            "aisle_u": u,
            "aisle_v": v,
            "zone_u": node_to_zone[u],
            "zone_v": node_to_zone[v],
            "lift": d["lift"],
            "support": d["support"],
            "confidence": d["confidence"],
            "zhang": d["zhang"],
        }
        for u, v, d in sorted(graph.edges(data=True), key=lambda e: (-e[2]["lift"], e[0], e[1]))
    ]
    save(fig, out, "09_aisle_network", csv_rows)
    return True


def draw_combo_landscape(
    product_rules: list[dict], high_volume: list[dict], high_lift: list[dict], out: Path
) -> bool:
    """Scatter plot of Support vs Lift for cross-aisle combos, annotating representative picks."""
    cross = [r for r in product_rules if not r["same_aisle"] and r["support"] > 0 and r["lift"] > 0]
    if not cross:
        return False
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    x = np.array([r["support"] * 100 for r in cross])
    y = np.array([r["lift"] for r in cross])
    c = np.array([r["confidence"] * 100 for r in cross])

    sc = ax.scatter(x, y, c=c, cmap="viridis", s=42, alpha=0.72, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(x=0.14, y=0.14)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}%"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}x"))
    style(
        ax,
        "Toàn cảnh các combo sản phẩm khác nhóm hàng: Độ phủ (Support) vs Độ gắn kết (Lift)",
        "Support (% số đơn hàng, thang log)",
        "Lift (thang log)",
        grid="both",
    )
    bar = fig.colorbar(sc, ax=ax, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    bar.set_label("Confidence (%)", color=MUTED)

    # Annotate top 3 high-volume (right side -> offset left) and top 3 high-lift (left side -> offset right).
    highlights = []
    seen = set()
    for tag, pool, dx in (("Phổ biến", high_volume[:3], -12), ("Lift cao", high_lift[:3], 12)):
        for i, r in enumerate(pool):
            key = (r["X"], r["Y"])
            if key not in seen and r["support"] > 0 and r["lift"] > 0:
                seen.add(key)
                dy = (10, -14, 24)[i]
                ha = "right" if dx < 0 else "left"
                highlights.append((tag, r, (dx, dy), ha))

    for tag, r, offset, ha in highlights:
        short_x = r["X"][:20] + ("…" if len(r["X"]) > 20 else "")
        short_y = r["Y"][:20] + ("…" if len(r["Y"]) > 20 else "")
        ax.scatter(
            [r["support"] * 100],
            [r["lift"]],
            s=85,
            facecolors="none",
            edgecolors="#d62728",
            linewidth=1.6,
            zorder=4,
        )
        ax.annotate(
            f"[{tag}] {short_x} → {short_y}",
            xy=(r["support"] * 100, r["lift"]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=7.5,
            color=INK,
            bbox={"facecolor": "white", "edgecolor": GRID, "alpha": 0.88, "pad": 2},
            arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8},
        )

    csv_rows = [
        {
            "X": r["X"],
            "Y": r["Y"],
            "count": r["count"],
            "support": r["support"],
            "confidence": r["confidence"],
            "lift": r["lift"],
            "zhang": r["zhang"],
        }
        for r in cross
    ]
    save(fig, out, "10_combo_landscape", csv_rows)
    return True


def run(benchmark_dir: Path, rules_dir: Path, figures_dir: Path, only: str = "all") -> str:
    """Generate benchmark charts and/or aisle zone network, combo landscape, and insights.md."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    rules_dir.mkdir(parents=True, exist_ok=True)

    if only in ("all", "benchmark"):
        bench_csv = benchmark_dir / "benchmark.csv"
        if bench_csv.is_file():
            with bench_csv.open(encoding="utf-8", newline="") as f:
                bench_rows = list(csv.DictReader(f))
            draw_benchmark_runtime(bench_rows, figures_dir)
            draw_benchmark_scale(bench_rows, figures_dir)

    if only not in ("all", "rules"):
        return ""

    aisle_rules = load_rules_csv(rules_dir / "aisle_rules.csv")
    product_rules = load_rules_csv(rules_dir / "product_rules.csv")

    graph = build_aisle_graph(aisle_rules, max_edges=MAX_NETWORK_EDGES)
    zones = detect_shelf_zones(graph)
    draw_aisle_network(graph, zones, figures_dir)

    high_volume, high_lift = segment_combos(
        product_rules,
        top_n=TOP_COMBOS_SHOWN,
        high_volume_min_lift=HIGH_VOLUME_MIN_LIFT,
        high_lift_min_lift=HIGH_LIFT_MIN_LIFT,
    )
    draw_combo_landscape(product_rules, high_volume, high_lift, figures_dir)

    markdown = build_insights_markdown(
        zones,
        aisle_rules,
        high_volume,
        high_lift,
        max_edges=MAX_NETWORK_EDGES,
        high_volume_min_lift=HIGH_VOLUME_MIN_LIFT,
        high_lift_min_lift=HIGH_LIFT_MIN_LIFT,
    )
    (rules_dir / "insights.md").write_text(markdown, encoding="utf-8")
    return markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw benchmark & business insight figures.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--only", choices=("all", "benchmark", "rules"), default="all")
    args = parser.parse_args()
    run(args.benchmark, args.rules, args.figures, only=args.only)
    print(f"insights ({args.only}) written to {args.figures}")


if __name__ == "__main__":
    main()
