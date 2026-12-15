"""STEP 10 贝叶斯网络改进：相关证据的降权聚合。

回应第 5 节局限一：16 项证据全观测时后验饱和到 1e-16。

**局限的本质不是“无关证据多”，而是“相关证据被当成独立证据重复计数”。**
朴素贝叶斯假设给定疾病后各症状条件独立；一旦两条证据高度相关（例如鼻塞与咽痛、
咳嗽与咳痰），同一份信息就会在连乘里被计入两次，似然比被放大，后验被推向 0/1。

改进（correlation-aware evidence pooling）：
  1. 在训练集上算 16 个证据两两的 φ 相关（同时给出卡方与 p 值，作为诊断）；
  2. |φ| ≥ 阈值的证据用并查集聚成簇（相关性强的证据归为一组）；
  3. 推理时不再把所有证据的 log 似然直接相加，而是**按簇内部降权**：

         log P(y) + Σ_簇 ( 1 / |簇|^γ ) · Σ_{i∈簇} log P(e_i | y)

     γ = 0 退化为原来的朴素贝叶斯；γ > 0 时，一个簇内的证据越多，
     每条证据的权重被压得越低——直接对冲“同一信息被重复计入”。

γ 只在训练集的 80/20 分层留出上选，测试集不参与。改进**没有删掉任何证据**
（16 条全保留），因此它针对的是“相关证据重复计数”，不是“无关证据”。
"""

from __future__ import annotations

import math
from collections import Counter

# 相关簇的阈值：|φ| ≥ 0.30 视为“明显相关”（φ 是 2×2 的皮尔逊相关，范围 [-1, 1]）
PHI_THRESHOLD = 0.30

# γ 网格：0 = 原始朴素贝叶斯，1 = 簇内完全平均
GAMMA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

# 选 γ 时的容差：验证集准确率相差不超过 0.002 视为并列，取更大幅度的降权
TIE_TOL = 0.002


# --------------------------------------------------------------------------
# 相关性与卡方诊断
# --------------------------------------------------------------------------
def phi_table(rows, keys):
    """返回 {(i, j): φ}，i < j。φ = (ad - bc) / sqrt((a+b)(c+d)(a+c)(b+d))。"""
    table = {}
    n = len(rows)
    for a_i in range(len(keys)):
        for b_i in range(a_i + 1, len(keys)):
            ka, kb = keys[a_i], keys[b_i]
            n11 = n10 = n01 = n00 = 0
            for row in rows:
                xa, xb = row["x"][ka], row["x"][kb]
                if xa == 1 and xb == 1:
                    n11 += 1
                elif xa == 1:
                    n10 += 1
                elif xb == 1:
                    n01 += 1
                else:
                    n00 += 1
            denom = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
            table[(ka, kb)] = 0.0 if denom == 0 else (n11 * n00 - n10 * n01) / math.sqrt(denom)
    return table


def chi2_p(phi, n):
    """2×2 表的卡方（df = 1）：χ² = n·φ²；p = erfc(sqrt(χ²/2))，只用标准库。"""
    chi2 = n * phi * phi
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p


def cluster_evidences(keys, phi, threshold=PHI_THRESHOLD):
    """并查集：|φ| ≥ threshold 的证据连成一簇。返回簇列表（按首个成员顺序）。"""
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for (ka, kb), value in phi.items():
        if abs(value) >= threshold:
            union(ka, kb)

    groups = {}
    for key in keys:
        groups.setdefault(find(key), []).append(key)
    return [groups[root] for root in groups]


# --------------------------------------------------------------------------
# 参数提取与降权推理
# --------------------------------------------------------------------------
def parameters(model, labels):
    """从 BN 模型里取出先验与似然表，避免重复扫训练集。"""
    prior = {}
    for row in model["nodes"][0]["cpt"]:
        prior[row["value"]] = row["p"]

    lik = {}
    for node in model["nodes"][1:]:
        for row in node["cpt"]:
            lik[(node["id"], row["when"]["Disease"], row["value"])] = row["p"]
    return prior, lik


def log_score(prior, lik, evidence, clusters, gamma):
    """每个疾病的未归一化对数得分。"""
    scores = {}
    for y in prior:
        total = math.log(prior[y])
        for cluster in clusters:
            size = len(cluster)
            weight = size ** gamma
            subtotal = 0.0
            for feature in cluster:
                value = evidence.get(feature)
                if value is None:
                    continue  # 缺失证据不参与（与 BN 求和消元等价）
                subtotal += math.log(lik[(feature, y, value)])
            total += subtotal / weight
        scores[y] = total
    return scores


def posterior_of(prior, lik, evidence, clusters, gamma, labels):
    """返回 (posterior 降序列表, z)。z 是未归一化的证据质量（logsumexp 还原）。"""
    scores = log_score(prior, lik, evidence, clusters, gamma)
    peak = max(scores.values())
    weights = {y: math.exp(scores[y] - peak) for y in scores}
    mass = sum(weights.values())
    z = math.exp(peak) * mass
    posterior = sorted(
        ({"value": y, "p": weights[y] / mass} for y in scores),
        key=lambda row: (-row["p"], row["value"]),
    )
    return posterior, z


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def stratified_split(rows, val_ratio=0.2, seed=20260903):
    import random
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
    return fit, val


def accuracy(prior, lik, rows, clusters, gamma, keys, labels):
    hit = 0
    for row in rows:
        evidence = {k: row["x"][k] for k in keys}
        posterior, _ = posterior_of(prior, lik, evidence, clusters, gamma, labels)
        if posterior[0]["value"] == row["y"]:
            hit += 1
    return hit / len(rows) if rows else 0.0


def saturation(model, lik, prior, rows, clusters, gamma, keys, labels):
    """饱和程度：最大后验的均值、以及 > 0.999 的病例数。"""
    tops = []
    for row in rows:
        evidence = {k: row["x"][k] for k in keys}
        posterior, _ = posterior_of(prior, lik, evidence, clusters, gamma, labels)
        tops.append(posterior[0]["p"])
    return {
        "mean_top_posterior": sum(tops) / len(tops),
        "cases_above_0.999": sum(1 for p in tops if p > 0.999),
        "cases_above_0.99": sum(1 for p in tops if p > 0.99),
        "total": len(tops),
    }


def run_bn_corr(train_rows, test_rows, features, labels, model, predict_evidence=None,
                threshold=PHI_THRESHOLD, gamma_grid=GAMMA_GRID, val_ratio=0.2,
                seed=20260903, case_index=156, case_row=None):
    keys = features
    phi = phi_table(train_rows, keys)
    clusters = cluster_evidences(keys, phi, threshold)

    prior, lik = parameters(model, labels)

    fit, val = stratified_split(train_rows, val_ratio=val_ratio, seed=seed)

    grid = []
    for gamma in gamma_grid:
        acc = accuracy(prior, lik, val, clusters, gamma, keys, labels)
        grid.append({"gamma": gamma, "val_accuracy": acc})

    best = max(grid, key=lambda row: (row["val_accuracy"], row["gamma"]))
    # 并列时取更大的 γ（更大幅度的降权），但不超过容差
    best = max((row for row in grid
                if row["val_accuracy"] >= best["val_accuracy"] - TIE_TOL),
               key=lambda row: row["gamma"])
    gamma_star = best["gamma"]

    result = {
        "phi_threshold": threshold,
        "clusters": [{"members": cluster, "size": len(cluster)} for cluster in clusters],
        "cluster_count": len(clusters),
        "gamma_grid": grid,
        "gamma_selected": gamma_star,
        "val_accuracy_selected": best["val_accuracy"],
        "split": {"val_ratio": val_ratio, "seed": seed, "fit_rows": len(fit),
                  "val_rows": len(val)},
        "evidence_count": len(keys),
        "note": "γ=0 等价于原始朴素贝叶斯；改进不删除任何证据，只对相关簇内部降权。",
    }

    # 强相关证据对（|φ| 最大的 6 对），供报告解释
    pairs = sorted(phi.items(), key=lambda item: -abs(item[1]))[:6]
    result["top_pairs"] = [
        {"a": a, "b": b, "phi": value,
         "chi2": chi2_p(value, len(train_rows))[0],
         "p_value": chi2_p(value, len(train_rows))[1]}
        for (a, b), value in pairs
    ]

    # 卡方诊断（只作为对照，不作为改进手段）
    phi_lookup = {frozenset(pair): value for pair, value in phi.items()}
    weak = []
    for feature in keys:
        best_phi = max(abs(phi_lookup[frozenset((feature, other))])
                       for other in keys if other != feature)
        _, p = chi2_p(best_phi, len(train_rows))
        weak.append({"feature": feature, "max_abs_phi": best_phi, "min_p_value": p})
    result["chi2_diagnostic"] = {
        "note": "每条证据与其他证据的最大 |φ| 及对应 p 值；仅作诊断，不用于筛特征。",
        "weakest": sorted(weak, key=lambda row: -row["min_p_value"])[:5],
    }

    # 测试集准确率：改进前（γ=0）与改进后（γ*）
    base_acc = accuracy(prior, lik, test_rows, clusters, 0.0, keys, labels)
    new_acc = accuracy(prior, lik, test_rows, clusters, gamma_star, keys, labels)
    result["test_accuracy_before"] = base_acc
    result["test_accuracy_after"] = new_acc
    result["test_accuracy_delta"] = new_acc - base_acc

    # 饱和程度对比（测试集 1000 例，全证据输入）
    result["saturation_before"] = saturation(model, lik, prior, test_rows, clusters, 0.0,
                                             keys, labels)
    result["saturation_after"] = saturation(model, lik, prior, test_rows, clusters, gamma_star,
                                            keys, labels)

    # test-156 的逐类后验变化
    if case_row is not None:
        evidence = {k: case_row["x"][k] for k in keys}
        before, z_before = posterior_of(prior, lik, evidence, clusters, 0.0, labels)
        after, z_after = posterior_of(prior, lik, evidence, clusters, gamma_star, labels)
        result["case156"] = {
            "before": before,
            "after": after,
            "z_before": z_before,
            "z_after": z_after,
            "max_before": before[0]["p"],
            "max_after": after[0]["p"],
            "top1_changed": before[0]["value"] != after[0]["value"],
        }
    return result


def _demo():
    import data as data_module
    import bayes

    d = data_module.load_dataset()
    model = bayes.estimate_network(d["train"], d["features"], d["labels"], alpha=1.0)
    result = run_bn_corr(d["train"], d["test"], d["feature_keys"], d["labels"], model,
                         case_row=d["test"][156])
    print("簇数:", result["cluster_count"])
    for cluster in result["clusters"]:
        print("  ", cluster["size"], cluster["members"])
    print("γ 网格:", [(row["gamma"], round(row["val_accuracy"], 4)) for row in result["gamma_grid"]])
    print("选中 γ:", result["gamma_selected"])
    print("测试准确率 before/after: %.4f / %.4f" % (result["test_accuracy_before"],
                                                   result["test_accuracy_after"]))
    print("饱和 before:", result["saturation_before"])
    print("饱和 after: ", result["saturation_after"])
    c = result["case156"]
    print("case156 max before/after: %.6g / %.6g | z: %.6g / %.6g | top1 changed: %s"
          % (c["max_before"], c["max_after"], c["z_before"], c["z_after"], c["top1_changed"]))


if __name__ == "__main__":
    _demo()
