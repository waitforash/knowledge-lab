"""STEP 11 贝叶斯网络改进（主）：树增强朴素贝叶斯（TAN）。

回应第 5 节局限一：16 项证据全观测时后验饱和到 1e-16，原因是条件独立假设
把相关证据（鼻塞/咽痛、咳嗽/咳痰……）当独立证据重复计数。

`bn_corr.py` 先试了“对相关簇内部降权”，但验证集上 γ* 退回 0（任何降权都掉点）——
降权只是把似然人为压小，并没有**建模**证据间的相关结构。本文件换个做法：

**TAN（Tree-Augmented Naive Bayes，Chow–Liu 1968）**
  1. 用条件互信息 I(Xi; Xj | Y) 给 16 条证据建一棵最大生成树（Chow–Liu 树）；
  2. 每条证据除 Disease 外多一个“证据父节点”，CPT 变成 P(Xi | Y, parent(Xi))；
  3. 推理时按类固定 Y，证据之间是一棵树 → 用树上的和积（message passing）
     精确边缘化，不需要近似，也不需要对证据做独立性假设。

与降权法的区别（也是它更能回应局限的原因）：
  - 降权法：结构不变，只是把 log 似然乘一个系数——信息仍然被重复计入，只是被压小；
  - TAN：把“两条证据同时出现”这件事本身写进 CPT，重复计数被模型吸收。

代价：参数从 16×5 变成 16×5×2，样本少的分支要靠拉普拉斯平滑。
"""

from __future__ import annotations

import math

from bn_corr import stratified_split


# --------------------------------------------------------------------------
# 条件互信息与 Chow–Liu 树
# --------------------------------------------------------------------------
def conditional_mi(rows, y_key, a, b):
    """I(A; B | Y) = Σ_y P(y) Σ_{a,b} P(a,b|y) log[P(a,b|y)/(P(a|y)P(b|y))]。"""
    counts = {}
    totals = {}
    for row in rows:
        y = row["y"]
        va = row["x"][a]
        vb = row["x"][b]
        counts[(y, va, vb)] = counts.get((y, va, vb), 0) + 1
        totals[y] = totals.get(y, 0) + 1
    n = len(rows)
    mi = 0.0
    for y, ny in totals.items():
        py = ny / n
        pa1 = (counts.get((y, 1, 0), 0) + counts.get((y, 1, 1), 0)) / ny
        pb1 = (counts.get((y, 0, 1), 0) + counts.get((y, 1, 1), 0)) / ny
        for va in (0, 1):
            for vb in (0, 1):
                pab = counts.get((y, va, vb), 0) / ny
                if pab <= 0:
                    continue
                pa = pa1 if va == 1 else 1 - pa1
                pb = pb1 if vb == 1 else 1 - pb1
                if pa <= 0 or pb <= 0:
                    continue
                mi += py * pab * math.log(pab / (pa * pb))
    return mi


def chow_liu_tree(keys, rows, y_key="Disease"):
    """对 |V|-1 条边做最大生成树（Prim），返回邻接表 {node: [neighbors]}。"""
    weights = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            weights[(a, b)] = weights[(b, a)] = conditional_mi(rows, y_key, a, b)

    start = keys[0]
    in_tree = {start}
    adj = {k: [] for k in keys}
    edges = []
    while len(in_tree) < len(keys):
        best = None
        for a in in_tree:
            for b in keys:
                if b in in_tree:
                    continue
                w = weights[(a, b)]
                if best is None or w > best[0]:
                    best = (w, a, b)
        w, a, b = best
        in_tree.add(b)
        adj[a].append(b)
        adj[b].append(a)
        edges.append({"child": b, "parent": a, "mi": w})
    return adj, edges


# --------------------------------------------------------------------------
# CPT 估计与树推理
# --------------------------------------------------------------------------
def estimate_tan(rows, keys, labels, adj, alpha=1.0):
    """估计每个证据节点的 CPT：P(X | Y, parent(X))，根节点为 P(X | Y)。"""
    root = keys[0]
    parents = {}
    for key in keys:
        if key == root:
            parents[key] = None
            continue
        for neighbour in adj[key]:
            parents[key] = neighbour
            break

    prior_counts = {y: 0 for y in labels}
    for row in rows:
        prior_counts[row["y"]] += 1
    n = len(rows)
    prior = {y: (prior_counts[y] + alpha) / (n + alpha * len(labels)) for y in labels}

    cpt = {}
    for key in keys:
        parent = parents[key]
        table = {}
        for y in labels:
            if parent is None:
                n1 = sum(1 for row in rows if row["y"] == y and row["x"][key] == 1)
                ny = prior_counts[y]
                p1 = (n1 + alpha) / (ny + 2 * alpha)
                table[y] = [1 - p1, p1]
            else:
                both = {}
                for xv in (0, 1):
                    for xp in (0, 1):
                        both[(xv, xp)] = 0
                for row in rows:
                    if row["y"] != y:
                        continue
                    both[(row["x"][key], row["x"][parent])] += 1
                ny = prior_counts[y]
                pair = {}
                for xp in (0, 1):
                    denom = both[(0, xp)] + both[(1, xp)] + 2 * alpha
                    pair[xp] = [(both[(0, xp)] + alpha) / denom,
                                (both[(1, xp)] + alpha) / denom]
                table[y] = pair
        cpt[key] = {"parent": parent, "table": table}
    return {"prior": prior, "cpt": cpt, "root": root, "adj": adj, "parents": parents,
            "labels": list(labels), "alpha": alpha}


def evidence_mass(model, y, observed):
    """给定 y 时观测证据的边缘似然（树上和积，精确）。"""
    adj = model["adj"]
    cpt = model["cpt"]
    root = model["root"]

    def walk(v, parent):
        weights = {0: 1.0, 1: 1.0}
        for u in adj[v]:
            if u == parent:
                continue
            child = walk(u, v)
            mixture = {}
            for xv in (0, 1):
                acc = 0.0
                for xu in (0, 1):
                    # P(x_u | y, x_v)
                    p = cpt[u]["table"][y][xv][xu]
                    acc += p * child[xu]
                mixture[xv] = acc
            for xv in (0, 1):
                weights[xv] *= mixture[xv]
        value = observed.get(v)
        if value is not None:
            return {0: weights[0] if value == 0 else 0.0,
                    1: weights[1] if value == 1 else 0.0}
        return weights

    weights = walk(root, None)
    root_p1 = cpt[root]["table"][y][1]
    return weights[0] * (1 - root_p1) + weights[1] * root_p1


def posterior(model, observed):
    """返回 (posterior 降序, z)。observed 是 {feature: 0/1}。"""
    scores = {}
    for y in model["prior"]:
        scores[y] = model["prior"][y] * evidence_mass(model, y, observed)
    z = sum(scores.values())
    posterior_rows = sorted(
        ({"value": y, "p": scores[y] / z} for y in scores),
        key=lambda row: (-row["p"], row["value"]),
    )
    return posterior_rows, z


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def accuracy(model, rows, keys):
    hit = 0
    for row in rows:
        observed = {k: row["x"][k] for k in keys}
        rows_out, _ = posterior(model, observed)
        if rows_out[0]["value"] == row["y"]:
            hit += 1
    return hit / len(rows) if rows else 0.0


def saturation(model, rows, keys):
    tops = []
    for row in rows:
        observed = {k: row["x"][k] for k in keys}
        rows_out, _ = posterior(model, observed)
        tops.append(rows_out[0]["p"])
    return {
        "mean_top_posterior": sum(tops) / len(tops),
        "cases_above_0.999": sum(1 for p in tops if p > 0.999),
        "cases_above_0.99": sum(1 for p in tops if p > 0.99),
        "total": len(tops),
    }


def run_tan(train_rows, test_rows, keys, labels, case_row=None, alpha=1.0,
            val_ratio=0.2, seed=20260903):
    """建树 → 估计 CPT → 测试集评估 → 与 NB 基线对比（基线数字由调用方传入）。"""
    adj, edges = chow_liu_tree(keys, train_rows)
    model = estimate_tan(train_rows, keys, labels, adj, alpha=alpha)

    fit, val = stratified_split(train_rows, val_ratio=val_ratio, seed=seed)
    val_model = estimate_tan(fit, keys, labels, adj, alpha=alpha)
    val_acc = accuracy(val_model, val, keys)

    result = {
        "tree_edges": edges,
        "edge_count": len(edges),
        "alpha": alpha,
        "split": {"val_ratio": val_ratio, "seed": seed,
                  "fit_rows": len(fit), "val_rows": len(val)},
        "val_accuracy": val_acc,
        "test_accuracy": accuracy(model, test_rows, keys),
        "saturation": saturation(model, test_rows, keys),
        "labels": list(labels),
    }

    if case_row is not None:
        observed = {k: case_row["x"][k] for k in keys}
        rows_out, z = posterior(model, observed)
        result["case156"] = {
            "posterior": rows_out,
            "z": z,
            "max": rows_out[0]["p"],
            "top1": rows_out[0]["value"],
        }
    return result, model


def _demo():
    import data as data_module
    import bayes

    d = data_module.load_dataset()
    keys = d["feature_keys"]
    result, _ = run_tan(d["train"], d["test"], keys, d["labels"], case_row=d["test"][156])
    print("Chow–Liu 边（%d 条）:" % result["edge_count"])
    for edge in result["tree_edges"]:
        print("  %-6s -> %-6s  MI=%.5f" % (edge["parent"], edge["child"], edge["mi"]))
    print("val acc = %.4f | test acc = %.4f" % (result["val_accuracy"], result["test_accuracy"]))
    print("饱和:", result["saturation"])
    print("case156:", result["case156"]["top1"], "max=%.6g" % result["case156"]["max"],
          "z=%.6g" % result["case156"]["z"])


if __name__ == "__main__":
    _demo()
