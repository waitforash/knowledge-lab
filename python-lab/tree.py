"""STEP 5–7 决策树：熵、信息增益、ID3 预剪枝、预测、规则与规模。

参数固定为 max_depth=4, min_leaf=8（注意：教程 core.js 的 buildTree
默认 minLeaf=4，两者不同，对照时必须先确认基线参数）。
"""

from __future__ import annotations

import math
from collections import Counter

DEFAULT_MAX_DEPTH = 4
DEFAULT_MIN_LEAF = 8


def _counts(rows):
    return Counter(r["y"] for r in rows)


def _majority(counts):
    """多数类；同票按标签字典序（与 core.js 的 localeCompare 行为一致）。"""
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


# --------------------------------------------------------------------------
# STEP 5 信息熵与候选分裂
# --------------------------------------------------------------------------
def entropy(rows):
    """H(S) = -sum p_i log2 p_i；空集熵记为 0。"""
    if not rows:
        return 0.0
    total = len(rows)
    h = 0.0
    for n in _counts(rows).values():
        p = n / total
        h -= p * math.log2(p)
    return h


def score_split(rows, feature):
    """按某特征分组，返回 {feature, groups, gain}。

    易错点③：分组键是 `row["x"][feature]`（该特征的取值），
    不是 `row["x"]`（整行字典）。写成后者会因不可哈希直接 TypeError，
    或者把每个不同病例都当成一个分支。
    """
    groups = {}
    for row in rows:
        value = row["x"][feature]
        groups.setdefault(value, []).append(row)

    total = len(rows)
    weighted = sum(len(g) / total * entropy(g) for g in groups.values())
    return {"feature": feature, "groups": groups, "gain": entropy(rows) - weighted}


# --------------------------------------------------------------------------
# STEP 6 ID3 与预剪枝
# --------------------------------------------------------------------------
def build_tree(rows, features, max_depth=DEFAULT_MAX_DEPTH, min_leaf=DEFAULT_MIN_LEAF,
               min_gain=1e-9, depth=0):
    """递归建树。所有分支都满足 min_leaf 才接受这次分裂。

    停止条件：纯节点 / 到最大深度 / 样本数不足 2*min_leaf / 没有可用特征 /
               最优增益不大于 min_gain。
    """
    if not rows:
        raise ValueError("不能从空训练集建树")

    counts = _counts(rows)
    node = {
        "label": _majority(counts),
        "counts": dict(counts),
        "n": len(rows),
        "depth": depth,
        "feature": None,
        "gain": None,
        "children": None,
    }

    limit = float("inf") if max_depth is None else max_depth
    if len(counts) == 1 or depth >= limit or len(rows) < 2 * min_leaf or not features:
        return node

    candidates = []
    for feature in features:
        split = score_split(rows, feature)
        if len(split["groups"]) > 1 and all(len(g) >= min_leaf for g in split["groups"].values()):
            candidates.append(split)

    # 稳定排序：增益相同就看特征在 features 里的原始顺序
    best = sorted(candidates, key=lambda s: s["gain"], reverse=True)[0] if candidates else None
    if best is None or best["gain"] <= min_gain:
        return node

    node["feature"] = best["feature"]
    node["gain"] = best["gain"]
    node["children"] = {}
    remaining = [f for f in features if f != best["feature"]]
    for value, subset in best["groups"].items():
        node["children"][value] = build_tree(
            subset, remaining, max_depth=max_depth, min_leaf=min_leaf,
            min_gain=min_gain, depth=depth + 1,
        )
    return node


def predict(tree, x):
    """沿判定路径走到叶节点。

    缺失值处理：x 里没有该特征（或该取值在训练中没出现过）时，
    停在当前节点，用当前节点的多数类，并记 fallback=True。
    """
    path = []
    node = tree
    fallback = False
    while node["children"]:
        value = x.get(node["feature"])
        child = node["children"].get(value)
        path.append({
            "feature": node["feature"],
            "value": "未知" if value is None else value,
            "fallback": child is None,
        })
        if child is None:
            fallback = True
            break
        node = child

    return {
        "label": node["label"],
        "path": path,
        "node": node,
        "fallback": fallback,
        "confidence": node["counts"][node["label"]] / node["n"],
    }


# --------------------------------------------------------------------------
# STEP 7 规则、规模与评估
# --------------------------------------------------------------------------
def rules(tree, path=None):
    """把树展开成 IF–THEN 规则表。"""
    path = path or []
    if not tree["children"]:
        return [{
            "if": list(path),
            "then": tree["label"],
            "n": tree["n"],
            "confidence": tree["counts"][tree["label"]] / tree["n"],
            "distribution": dict(tree["counts"]),
        }]

    result = []
    for value, child in tree["children"].items():
        result.extend(rules(child, path + [{"feature": tree["feature"], "value": value}]))
    return result


def size(tree):
    """返回 {nodes, leaves, depth}。"""
    if not tree["children"]:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [size(child) for child in tree["children"].values()]
    return {
        "nodes": 1 + sum(c["nodes"] for c in children),
        "leaves": sum(c["leaves"] for c in children),
        "depth": 1 + max(c["depth"] for c in children),
    }


def rule_text(rule, feature_names=None, label_names=None):
    """把一条规则渲染成可读文本。"""
    feature_names = feature_names or {}
    label_names = label_names or {}
    conditions = []
    for cond in rule["if"]:
        name = feature_names.get(cond["feature"], cond["feature"])
        conditions.append("%s = %s" % (name, cond["value"]))
    left = " AND ".join(conditions) if conditions else "TRUE"
    return "IF %s THEN %s" % (left, label_names.get(rule["then"], rule["then"]))


if __name__ == "__main__":
    import data as data_module

    d = data_module.load_dataset()
    model_tree = build_tree(d["train"], d["dt_features"], max_depth=4, min_leaf=8)
    print("root feature =", model_tree["feature"], "| gain =", model_tree["gain"])
    print("size =", size(model_tree), "| rules =", len(rules(model_tree)))

    result = predict(model_tree, d["test"][156]["x"])
    print("case 156 ->", result["label"], "| fallback =", result["fallback"],
          "| confidence =", result["confidence"])
    for step in result["path"]:
        print("  ", step)
