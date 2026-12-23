"""FP-Growth (Han, Pei & Yin, 2000): compress the baskets into an FP-tree and mine the tree.

The paper's shortcut for trees with a single path is left out: results are the same, but on dense
data it would build fewer conditional trees.
"""

from collections import Counter
from collections.abc import Iterable

from src.algorithms.common import frequent_items


class Node:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item: int | None, parent: "Node | None") -> None:
        self.item = item
        self.count = 0
        self.parent = parent
        self.children: dict[int, Node] = {}


def build_tree(paths: Iterable[tuple[list[int], int]], work: Counter) -> dict[int, list[Node]]:
    """Insert (ordered items, weight) paths; return the header table {item: its nodes}."""
    root, header = Node(None, None), {}
    for items, weight in paths:
        node = root
        for item in items:
            child = node.children.get(item)
            if child is None:
                child = node.children[item] = Node(item, node)
                header.setdefault(item, []).append(child)
                work["tree_nodes"] += 1
            child.count += weight
            node = child
    work["trees"] += 1
    # Mining only follows parent links. Dropping the child links breaks the reference cycles, so a
    # finished tree is freed at once, without waiting for the garbage collector.
    root.children.clear()
    for nodes in header.values():
        for node in nodes:
            node.children.clear()
    return header


def pattern_base(nodes: list[Node]) -> list[tuple[list[int], int]]:
    """Return the conditional pattern base: the path above each node, with the node's count."""
    base = []
    for node in nodes:
        path, above = [], node.parent
        while above.item is not None:
            path.append(above.item)
            above = above.parent
        if path:
            base.append((path[::-1], node.count))
    return base


def mine(baskets: list[list[int]], min_count: int, work: Counter | None = None) -> dict:
    """Return {itemset: count}. `work` receives the number of trees and of nodes in all of them."""
    work = Counter() if work is None else work
    result = {}

    def grow(header: dict[int, list[Node]], suffix: frozenset) -> None:
        for item, nodes in header.items():
            itemset = suffix | {item}
            result[itemset] = sum(node.count for node in nodes)
            base = pattern_base(nodes)
            counts: Counter = Counter()
            for path, weight in base:
                for other in path:
                    counts[other] += weight
            keep = {other for other, count in counts.items() if count >= min_count}
            if keep:
                paths = (([i for i in path if i in keep], weight) for path, weight in base)
                grow(build_tree(paths, work), itemset)

    frequent = frequent_items(baskets, min_count)
    if frequent:
        ranked = sorted(frequent, key=lambda item: (-frequent[item], item))
        rank = {item: r for r, item in enumerate(ranked)}
        ordered = (
            (sorted({i for i in basket if i in rank}, key=rank.__getitem__), 1) for basket in baskets
        )
        grow(build_tree(ordered, work), frozenset())
    return result
