"""从实际训练出的决策树生成结构示意（文本 + SVG）。

不手绘：直接调用 data.load_dataset / tree.build_tree，用与 run.py 相同的
参数（max_depth=4, min_leaf=8）重新训练，再把真实节点写成
python-lab/tree-structure.txt 与 python-lab/tree-diagram.svg。
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import data as data_mod
import tree as tree_mod

LABEL_NAMES = {
    "urti": "上呼吸道感染",
    "bron": "支气管炎",
    "pneu": "肺炎",
    "flu": "流感",
    "sinu": "过敏性鼻窦炎",
}


def label_of(node):
    lab = node.get("label")
    return LABEL_NAMES.get(lab, lab)


def is_leaf(node):
    return not node.get("children")


def as_text(node, indent=0, prefix=""):
    """缩进文本树；叶子写出类别、样本数与多数类比例。"""
    pad = "  " * indent
    if is_leaf(node):
        return "%s%sLEAF label=%s n=%d p_majority=%.3f\n" % (
            pad, prefix, node["label"], node["n"],
            node["counts"][node["label"]] / node["n"] if node["n"] else 0.0)
    lines = ["%s%sSPLIT %s gain=%.6f n=%d\n" % (
        pad, prefix, node["feature"], node["gain"], node["n"])]
    for value, child in sorted(node["children"].items(), key=lambda kv: str(kv[0])):
        lines.append(as_text(child, indent + 1, "%s=%s -> " % (node["feature"], value)))
    return "".join(lines)


def layout(root):
    """给每个节点分配 (x, y)：叶子按顺序占槽位，内部节点取子节点中点。"""
    leaves = []

    def collect(node, depth):
        if is_leaf(node):
            leaves.append(node)
        else:
            for child in node["children"].values():
                collect(child, depth + 1)

    collect(root, 0)
    slot = {id(leaf): i for i, leaf in enumerate(leaves)}

    def place(node, depth):
        if is_leaf(node):
            return float(slot[id(node)]), depth
        xs = []
        for child in node["children"].values():
            x, d = place(child, depth + 1)
            xs.append(x)
        return sum(xs) / len(xs), depth

    place(root, 0)
    # 居中槽位
    total = max(len(leaves) - 1, 1)
    for leaf in leaves:
        pass
    return leaves, slot, place, total


def svg(root, leaves):
    width, height = 1040, 520
    margin_x, top, level_h = 40, 70, 95
    n_leaves = max(len(leaves), 1)
    usable = width - 2 * margin_x
    step = usable / max(n_leaves - 1, 1) if n_leaves > 1 else 0.0

    def x_of(index):
        return margin_x + index * step

    nodes = {}
    order = []

    def build(node, depth):
        if is_leaf(node):
            x = x_of(slot_map[id(node)])
        else:
            kids = [build(c, depth + 1) for c in node["children"].values()]
            x = sum(k[0] for k in kids) / len(kids)
        idx = len(order)
        order.append((idx, node, depth, x))
        return (x, depth)

    slot_map = {id(leaf): i for i, leaf in enumerate(leaves)}
    build(root, 0)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" '
        'font-family="Microsoft YaHei, Segoe UI, Arial, sans-serif">'
        % (width, height, width, height),
        '<rect x="0" y="0" width="%d" height="%d" fill="#f7f8fa"/>' % (width, height),
    ]
    # 先画边（在节点下面）
    for idx, node, depth, x in order:
        if is_leaf(node):
            continue
        y = top + depth * level_h
        for value, child in sorted(node["children"].items(), key=lambda kv: str(kv[0])):
            cidx = next(i for i, n, d, xx in order if n is child)
            cx = [xx for i, n, d, xx in order if n is child][0]
            cy = top + (depth + 1) * level_h
            parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#9aa5b1" stroke-width="1.2"/>'
                         % (x, y + 13, cx, cy - 13))
            parts.append('<text x="%.1f" y="%.1f" font-size="11" fill="#667eea" text-anchor="middle">'
                         '=%s</text>' % ((x + cx) / 2, (y + cy) / 2 - 2, value))
    # 再画节点
    for idx, node, depth, x in order:
        y = top + depth * level_h
        if is_leaf(node):
            label = label_of(node)
            p = node["counts"][node["label"]] / node["n"] if node["n"] else 0.0
            parts.append('<rect x="%.1f" y="%d" width="118" height="40" rx="8" fill="#e8f5ee" stroke="#1f7a4d"/>'
                         % (x - 59, y - 20))
            parts.append('<text x="%.1f" y="%d" font-size="12" fill="#1f4d33" text-anchor="middle">%s</text>'
                         % (x, y - 4, label))
            parts.append('<text x="%.1f" y="%d" font-size="10.5" fill="#3d6b55" text-anchor="middle">n=%d  %.0f%%</text>'
                         % (x, y + 12, node["n"], p * 100))
        else:
            gain = node.get("gain") or 0.0
            parts.append('<rect x="%.1f" y="%d" width="120" height="38" rx="8" fill="#eef2ff" stroke="#4c51bf"/>'
                         % (x - 60, y - 19))
            parts.append('<text x="%.1f" y="%d" font-size="12" fill="#2a2f45" text-anchor="middle">%s</text>'
                         % (x, y - 3, node["feature"]))
            parts.append('<text x="%.1f" y="%d" font-size="10" fill="#5a6180" text-anchor="middle">Gain=%.4f n=%d</text>'
                         % (x, y + 11, gain, node["n"]))
    parts.append('<text x="24" y="30" font-size="14" fill="#2a2f45">决策树实际结构（max_depth=4, min_leaf=8）：17 节点 / 9 叶 / 深度 4</text>')
    parts.append('<text x="24" y="508" font-size="11" fill="#7b8794">由 gen_tree_diagram.py 从 data.py + tree.py 重新训练生成；叶节点 p 为叶内多数类比例</text>')
    parts.append('</svg>')
    return "".join(parts)


def main():
    d = data_mod.load_dataset()
    trained = tree_mod.build_tree(d["train"], d["dt_features"], max_depth=4, min_leaf=8)
    root = trained
    print("root:", root["feature"], "gain:", root["gain"], "size:", tree_mod.size(trained))
    txt = as_text(root)
    with open(os.path.join(HERE, "tree-structure.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    leaves, _, _, _ = layout(root)
    # layout 的占位：叶子顺序即树中 DFS 顺序
    with open(os.path.join(HERE, "tree-diagram.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write(svg(root, leaves))
    print("written tree-structure.txt / tree-diagram.svg; leaves:", len(leaves))


if __name__ == "__main__":
    main()
