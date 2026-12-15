"""STEP 9 决策树改进：代价复杂度后剪枝（CCP）。

回应第 5 节局限二（预剪枝过狠：17 节点 85.8%；不剪枝 334 节点 96.5%）。

做法与 `tree.py` 完全解耦：从完整树（max_depth=None, min_leaf=1）出发，
按"误分类数 + α·叶数"的代价做 weakest-link 剪枝，得到子树序列；
选择只在训练集的 80/20 分层留出上做，**测试集一次都不参与选择**，
选定后回到完整 4000 行重建树、重放同样步数，最后在测试集上汇报一次。

为什么记录"步数 k"而不是只记 α：
  完整树里大量子树的 g(t) = 0（剪掉不影响训练误分类），若只记 α = 0，
  在完整数据上重放会把**所有**零代价子树一次性剪掉，跳过序列中间那些
  “剪一点、验证集更好”的点。记步数才能精确复现被选中的那个位置。

术语：
  R(t)   —— 把节点 t 当叶子时的误分类数 = n_t - max(counts)
  R(T_t) —— 以 t 为根的子树的误分类数（各叶之和）
  L(T_t) —— 子树 T_t 的叶数
  g(t)   = (R(t) - R(T_t)) / (L(T_t) - 1)  —— 每减少一个叶的代价
"""

from __future__ import annotations

import copy
import random

from tree import size as tree_size


# --------------------------------------------------------------------------
# 代价与 weak link
# --------------------------------------------------------------------------
def misclassified(node):
    """把 node 当叶子时的误分类数。"""
    return node["n"] - node["counts"][node["label"]]


def subtree_cost(node):
    """子树误分类数：各叶误分类数之和。"""
    if not node["children"]:
        return misclassified(node)
    return sum(subtree_cost(child) for child in node["children"].values())


def leaf_count(node):
    if not node["children"]:
        return 1
    return sum(leaf_count(child) for child in node["children"].values())


def weakest_link(node, path=()):
    """列出所有可剪内部节点的 (g, path)。path 是分支取值序列，用于定位。"""
    out = []
    if node["children"]:
        leaves = leaf_count(node)
        if leaves > 1:
            g = (misclassified(node) - subtree_cost(node)) / (leaves - 1)
            out.append((g, path))
        for value, child in node["children"].items():
            out.extend(weakest_link(child, path + (value,)))
    return out


def prune_path(node, path):
    """把 path 指向的节点剪成叶子（原地修改）。"""
    target = node
    for value in path[:-1]:
        target = target["children"][value]
    target["children"] = None
    target["feature"] = None
    target["gain"] = None


# --------------------------------------------------------------------------
# 序列生成与重放
# --------------------------------------------------------------------------
def subtree_sequence(tree, max_steps=None):
    """生成 weakest-link 剪枝序列（由大变小的子树）。

    返回列表，元素按剪枝先后排列：
      {"step", "alpha", "nodes", "leaves", "depth", "tree"}
    """
    current = copy.deepcopy(tree)
    sequence = []
    while max_steps is None or len(sequence) < max_steps:
        candidates = weakest_link(current)
        if not candidates:
            break
        alpha, path = min(candidates, key=lambda item: item[0])
        prune_path(current, path)
        stats = tree_size(current)
        sequence.append({
            "step": len(sequence) + 1,
            "alpha": alpha,
            "nodes": stats["nodes"],
            "leaves": stats["leaves"],
            "depth": stats["depth"],
            "tree": copy.deepcopy(current),
        })
    return sequence


def replay_steps(tree, steps):
    """在另一棵树上重放 k 次 weakest-link 剪枝，返回 (新树, 实际步数)。"""
    current = copy.deepcopy(tree)
    done = 0
    for _ in range(steps):
        candidates = weakest_link(current)
        if not candidates:
            break
        _, path = min(candidates, key=lambda item: item[0])
        prune_path(current, path)
        done += 1
    return current, done


# --------------------------------------------------------------------------
# 分层留出与选择
# --------------------------------------------------------------------------
def stratified_split(rows, val_ratio=0.2, seed=20260902):
    """按标签分层抽样，返回 (fit, val)。"""
    rnd = random.Random(seed)
    by_label = {}
    for row in rows:
        by_label.setdefault(row["y"], []).append(row)
    fit, val = [], []
    for label in sorted(by_label):
        bucket = by_label[label][:]
        rnd.shuffle(bucket)
        cut = max(1, int(round(len(bucket) * val_ratio)))
        cut = min(cut, len(bucket) - 1)
        val.extend(bucket[:cut])
        fit.extend(bucket[cut:])
    rnd.shuffle(fit)
    rnd.shuffle(val)
    return fit, val


def accuracy(tree, rows, predict):
    if not rows:
        return 0.0
    hit = sum(1 for row in rows if predict(tree, row["x"])["label"] == row["y"])
    return hit / len(rows)


def confusion(tree, rows, labels, predict):
    index_of = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    correct = 0
    for row in rows:
        pred = predict(tree, row["x"])["label"]
        matrix[index_of[row["y"]]][index_of[pred]] += 1
        if pred == row["y"]:
            correct += 1
    return correct, matrix


def choose_step(sequence, val_rows, predict):
    """选验证准确率最高的那一步；并列时取剪得更狠（节点更少）的。

    返回 ((entry, acc), curve)。
    """
    curve = []
    best = None
    for entry in sequence:
        acc = accuracy(entry["tree"], val_rows, predict)
        curve.append({"step": entry["step"], "alpha": entry["alpha"],
                      "nodes": entry["nodes"], "leaves": entry["leaves"],
                      "val_accuracy": acc})
        if best is None or acc > best[1] + 1e-12:
            best = (entry, acc)
        elif abs(acc - best[1]) <= 1e-12 and entry["nodes"] < best[0]["nodes"]:
            best = (entry, acc)
    return best, curve


def compact_curve(curve, max_points=40):
    """点太多时等距抽样，保留首尾与所有验证准确率变化点。"""
    if len(curve) <= max_points:
        return curve
    keep = [0]
    for i in range(1, len(curve)):
        if curve[i]["val_accuracy"] != curve[i - 1]["val_accuracy"]:
            keep.append(i)
    if keep[-1] != len(curve) - 1:
        keep.append(len(curve) - 1)
    step = max(1, len(keep) // max_points)
    picked = keep[::step]
    if picked[-1] != len(curve) - 1:
        picked.append(len(curve) - 1)
    return [curve[i] for i in picked]


def run_ccp(train_rows, test_rows, features, labels, predict, build,
            val_ratio=0.2, seed=20260902, curve_points=8):
    """留出 → 序列 → 选步数 → 全量重建并重放 → 测试集一次性评估。"""
    fit, val = stratified_split(train_rows, val_ratio=val_ratio, seed=seed)

    fit_tree = build(fit, features)
    sequence = subtree_sequence(fit_tree)
    (best, best_val_acc), curve = choose_step(sequence, val, predict)

    full_tree = build(train_rows, features)
    pruned, done = replay_steps(full_tree, best["step"])

    correct, matrix = confusion(pruned, test_rows, labels, predict)

    # “准确率 vs 节点数”扫描：仅用于报告配图，**不参与任何选择**；
    # 选中的模型始终是上面按验证集定下的那一步。
    stride = max(1, len(sequence) // curve_points)
    sweep = [sequence[i] for i in range(0, len(sequence), stride)]
    if sequence and sweep[-1]["step"] != sequence[-1]["step"]:
        sweep.append(sequence[-1])
    test_curve = []
    for entry in sweep:
        tree_k, _ = replay_steps(full_tree, entry["step"])
        stats = tree_size(tree_k)
        test_curve.append({
            "step": entry["step"],
            "nodes": stats["nodes"],
            "leaves": stats["leaves"],
            "depth": stats["depth"],
            "accuracy": accuracy(tree_k, test_rows, predict),
            "selected": entry["step"] == best["step"],
        })

    return {
        "split": {"val_ratio": val_ratio, "seed": seed, "stratified": True,
                  "fit_rows": len(fit), "val_rows": len(val)},
        "fit_tree": tree_size(fit_tree),
        "sequence_steps": len(sequence),
        "selected_step": best["step"],
        "selected_alpha": best["alpha"],
        "selected_val_accuracy": best_val_acc,
        "val_nodes_at_selection": best["nodes"],
        "replayed_steps": done,
        "full_tree": tree_size(full_tree),
        "pruned_tree": tree_size(pruned),
        "accuracy": correct / len(test_rows),
        "correct": correct,
        "matrix": matrix,
        "val_curve": compact_curve(curve),
        "test_curve": test_curve,
    }, pruned


def _demo():
    import data as data_module
    import tree as tree_module

    d = data_module.load_dataset()
    build = lambda rows, feats: tree_module.build_tree(rows, feats, max_depth=None, min_leaf=1)
    result, _ = run_ccp(d["train"], d["test"], d["dt_features"], d["labels"],
                        tree_module.predict, build)
    print("val split:", result["split"])
    print("序列步数: %d | 选中第 %d 步 (alpha=%s) | 重放 %d 步"
          % (result["sequence_steps"], result["selected_step"],
             result["selected_alpha"], result["replayed_steps"]))
    print("完整树:", result["full_tree"])
    print("CCP 树:", result["pruned_tree"], "| test acc = %.4f" % result["accuracy"])


if __name__ == "__main__":
    _demo()
