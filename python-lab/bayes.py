"""STEP 2–4 贝叶斯网络：CPT 估计、因子运算、变量消元精确推理。

结构是教程里的“星形”网络（17 节点）：
    Disease（5 类先验）
      └── 16 个证据特征（每个只依赖 Disease，二值 0/1）

因子统一表示为二元组 `(scope, table)`：
    scope : tuple[str, ...]        该因子涉及的变量名
    table : dict[tuple, float]     键是按 scope 顺序排列的取值元组

注意：这里没有把 core.js 翻成 Python，而是按同一数学定义重写；
变量消元的三处易错点在代码里用「易错点」标出。
"""

from __future__ import annotations

import math
from collections import Counter

BN_NODE_COUNT = 17  # Disease + 16 个证据特征


# --------------------------------------------------------------------------
# STEP 2 知识建模：极大似然 + 拉普拉斯平滑（alpha=1.0）
# --------------------------------------------------------------------------
def estimate_network(rows, features, labels, alpha=1.0):
    """只用训练集估计 CPT，返回 17 节点模型。

    根节点 Disease 的先验：
        P(y) = (count(y) + alpha) / (N + alpha * |labels|)
    证据节点（二值）：
        P(f=1 | y) = (count(y, f=1) + alpha) / (count(y) + 2 * alpha)
        P(f=0 | y) = 1 - P(f=1 | y)
    """
    if not rows:
        raise ValueError("训练集不能为空")
    if alpha <= 0:
        raise ValueError("平滑系数 alpha 须大于 0")

    evidence_features = [f for f in features if f["k"] not in ("age", "sex")]
    counts_y = Counter(r["y"] for r in rows)
    n = len(rows)

    disease_cpt = []
    for y in labels:
        p = (counts_y.get(y, 0) + alpha) / (n + alpha * len(labels))
        disease_cpt.append({"when": {}, "value": y, "p": p})

    nodes = [{
        "id": "Disease",
        "name": "疾病类别",
        "type": "disease",
        "parents": [],
        "domain": list(labels),
        "cpt": disease_cpt,
    }]

    for feature in evidence_features:
        key = feature["k"]
        cpt = []
        for y in labels:
            positives = sum(1 for r in rows if r["y"] == y and r["x"][key] == 1)
            p1 = (positives + alpha) / (counts_y.get(y, 0) + 2 * alpha)
            for value in (0, 1):
                cpt.append({
                    "when": {"Disease": y},
                    "value": value,
                    "p": p1 if value == 1 else 1.0 - p1,
                })
        nodes.append({
            "id": key,
            "name": feature["n"],
            "type": feature["type"],
            "parents": ["Disease"],
            "domain": [0, 1],
            "cpt": cpt,
        })

    model = {
        "name": "%d 节点教学贝叶斯网络" % len(nodes),
        "alpha": alpha,
        "training_rows": n,
        "nodes": nodes,
    }
    assert len(model["nodes"]) == BN_NODE_COUNT, "节点数应为 17，得到 %d" % len(model["nodes"])
    return model


def validate(model):
    """检查 CPT：节点唯一、拓扑有序、每个父值下概率和为 1。

    返回 {"max_deviation": 最大偏差, "rows": 检查的父值组合数}。
    不符合时抛 ValueError（带节点名与具体行）。
    """
    by_id = {node["id"]: node for node in model["nodes"]}
    if len(by_id) != len(model["nodes"]):
        raise ValueError("节点 ID 重复")

    done = set()
    checked = 0
    max_deviation = 0.0
    for node in model["nodes"]:
        for parent_id in node["parents"]:
            if parent_id not in done:
                raise ValueError("节点 %s 的父节点 %s 未先定义（需拓扑序）" % (node["id"], parent_id))

        assignments = [()]
        for parent_id in node["parents"]:
            assignments = [a + (v,) for a in assignments for v in by_id[parent_id]["domain"]]

        for assignment in assignments:
            wanted = dict(zip(node["parents"], assignment))
            rows = [
                row for row in node["cpt"]
                if row["when"] == wanted
            ]
            if len(rows) != len(node["domain"]):
                raise ValueError("CPT 行数不对：%s / %r，得到 %d 行" % (node["id"], wanted, len(rows)))
            seen = [row["value"] for row in rows]
            if sorted(map(str, seen)) != sorted(map(str, node["domain"])):
                raise ValueError("CPT 取值域不完整：%s / %r" % (node["id"], wanted))
            total = 0.0
            for row in rows:
                p = row["p"]
                if not math.isfinite(p) or p < 0 or p > 1:
                    raise ValueError("概率非法：%s / %r / %r" % (node["id"], wanted, p))
                total += p
            max_deviation = max(max_deviation, abs(total - 1.0))
            if abs(total - 1.0) > 1e-9:
                raise ValueError("CPT 未归一化：%s / %r，和为 %.12f" % (node["id"], wanted, total))
            checked += 1
        done.add(node["id"])

    return {"max_deviation": max_deviation, "rows": checked}


# --------------------------------------------------------------------------
# STEP 3 通用因子运算
# --------------------------------------------------------------------------
def factor_from_node(node):
    """把节点 CPT 转成 (scope, table)。scope = parents + [自己]。"""
    scope = tuple(node["parents"]) + (node["id"],)
    table = {}
    for row in node["cpt"]:
        key = tuple(row["when"][p] for p in node["parents"]) + (row["value"],)
        table[key] = row["p"]
    return scope, table


def restrict(factor, evidence):
    """证据限制：固定已观测变量，把它们从 scope 中删掉并筛掉不一致的行。"""
    scope, table = factor
    if not evidence:
        return scope, table
    keep = [i for i, var in enumerate(scope) if var not in evidence]
    new_scope = tuple(scope[i] for i in keep)
    new_table = {}
    for key, p in table.items():
        if all(key[i] == evidence[var] for i, var in enumerate(scope) if var in evidence):
            new_table[tuple(key[i] for i in keep)] = p
    return new_scope, new_table


def multiply(f, g):
    """因子相乘：只在公共变量取值一致时合并。

    易错点①：extra 必须用 `var not in scope_a` 过滤 scope_b 的新变量。
    写成 `not in scope_a` 的取反（即只保留公共变量）会丢掉 scope_b 的私有变量，
    结果 scope 变短、后续 sum_out 找不到变量。
    """
    scope_a, table_a = f
    scope_b, table_b = g

    shared = [var for var in scope_a if var in scope_b]
    extra = [var for var in scope_b if var not in scope_a]
    scope = tuple(scope_a) + tuple(extra)

    table = {}
    for key_a, prob_a in table_a.items():
        index_a = dict(zip(scope_a, key_a))
        for key_b, prob_b in table_b.items():
            index_b = dict(zip(scope_b, key_b))
            if all(index_a[var] == index_b[var] for var in shared):
                key = tuple(index_a[var] for var in scope_a) + tuple(index_b[var] for var in extra)
                assert len(key) == len(scope)
                table[key] = prob_a * prob_b
    return scope, table


def sum_out(factor, variable):
    """对某变量求和消元：按剩余变量分组累加。"""
    scope, table = factor
    if variable not in scope:
        raise ValueError("因子中不存在变量：%s" % variable)
    keep = [i for i, var in enumerate(scope) if var != variable]
    new_scope = tuple(scope[i] for i in keep)
    new_table = {}
    for key, p in table.items():
        new_key = tuple(key[i] for i in keep)
        new_table[new_key] = new_table.get(new_key, 0.0) + p
    return new_scope, new_table


# --------------------------------------------------------------------------
# STEP 4 精确推理：限制证据 -> 因子相乘 -> 求和消元 -> 归一化
# --------------------------------------------------------------------------
def infer(model, query, evidence=None, order=None):
    """变量消元，返回 (posterior, z, trace)。

    posterior : [{"value": 类别, "p": 条件概率}, ...]，按 p 降序
    z         : P(evidence) 的未归一化质量（证据的联合概率）
    trace     : 每一步消元的输入 scope、乘积 scope/行数、结果行数
    """
    evidence = dict(evidence or {})
    nodes = model["nodes"]
    by_id = {node["id"]: node for node in nodes}

    if query not in by_id:
        raise ValueError("查询变量不存在：%s" % query)
    for key, value in evidence.items():
        if key not in by_id:
            raise ValueError("证据变量不存在：%s" % key)
        if value not in by_id[key]["domain"]:
            raise ValueError("证据取值非法：%s=%r" % (key, value))
    if query in evidence:
        raise ValueError("查询变量已被观测，请先移除该证据")

    hidden = [node["id"] for node in nodes if node["id"] != query and node["id"] not in evidence]
    if order is None:
        order = hidden
    else:
        order = list(order)
        if len(order) != len(hidden) or len(set(order)) != len(hidden) or any(v not in hidden for v in order):
            raise ValueError("消元顺序必须恰好包含全部隐藏变量")

    factors = [restrict(factor_from_node(node), evidence) for node in nodes]
    trace = []

    for variable in order:
        bucket = [f for f in factors if variable in f[0]]
        if not bucket:
            raise ValueError("没有包含变量 %s 的因子" % variable)

        product_scope, product_table = (), {(): 1.0}
        for f in bucket:
            product_scope, product_table = multiply((product_scope, product_table), f)

        result = sum_out((product_scope, product_table), variable)
        factors = [f for f in factors if variable not in f[0]]
        # 易错点②：结果必须整体作为元组放回因子集合。
        # 若写成 factors.append(scope, table) 会直接 TypeError；
        # 若把 table 单独 append，后续 f[0] 取到的是字典键，消元会静默出错。
        factors.append((result[0], result[1]))

        trace.append({
            "variable": variable,
            "input_scopes": [list(f[0]) for f in bucket],
            "product_scope": list(product_scope),
            "product_rows": len(product_table),
            "result_scope": list(result[0]),
            "result_rows": len(result[1]),
        })

    final_scope, final_table = (), {(): 1.0}
    for f in factors:
        final_scope, final_table = multiply((final_scope, final_table), f)

    z = sum(final_table.values())
    if z <= 0:
        raise ValueError("证据联合概率为零，无法计算条件概率")

    domain = by_id[query]["domain"]
    scores = {value: 0.0 for value in domain}
    for key, p in final_table.items():
        index = dict(zip(final_scope, key))
        scores[index[query]] += p

    posterior = [{"value": value, "p": scores[value] / z} for value in domain]
    posterior.sort(key=lambda row: row["p"], reverse=True)  # 稳定排序，同分保持类别顺序
    return posterior, z, trace


def posterior_map(posterior):
    """转成 {类别: 概率}，方便做差值与写 JSON。"""
    return {row["value"]: row["p"] for row in posterior}


if __name__ == "__main__":
    import data as data_module

    d = data_module.load_dataset()
    m = estimate_network(d["train"], d["features"], d["labels"], alpha=1.0)
    stats = validate(m)
    print("nodes =", len(m["nodes"]), "| CPT rows =", stats["rows"],
          "| max deviation =", stats["max_deviation"])

    posterior, z, trace = infer(m, "Disease", {"E_201": 1, "E_123": 0})
    print("posterior sum =", sum(row["p"] for row in posterior))
    print("z =", z, "| trace len =", len(trace))
    for row in posterior[:3]:
        print("  %-5s %.6f" % (row["value"], row["p"]))
