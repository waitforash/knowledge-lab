"""STEP 13 贝叶斯网络改进（正面结果）：基于后验的选择性预测（拒答 / 转人工）。

第 12 步的可靠度分析给出一个关键事实（测试集 1000 例）：

| 最大后验区间 | 病例数 | 该区间准确率 |
|---|---|---|
| < 0.90        | 65  | 76.9% |
| 0.90 – 0.99   | 30  | 76.7% |
| 0.99 – 0.999  | 279 | 100% |
| > 0.999       | 626 | 100% |

也就是说：**22 个错误全部落在低置信区**，而“饱和到 0.9999”的病例没有一个判错。
这解释了为什么前三种“改进”（降权、TAN、温度校准）都动不了准确率——
模型的问题不在排序，而在“它必须对所有病例都给一个答案”。

于是改进落在决策层：设一个置信阈值 τ，最大后验 < τ 的病例**不自动判定**，
转人工复核。τ 只用训练集留出选，测试集只汇报覆盖率与覆盖内准确率。
"""

from __future__ import annotations

from bn_corr import parameters, stratified_split

TAU_GRID = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
MIN_GUARANTEE = 0.99  # 覆盖内准确率的目标下限


def posterior_rows(prior, lik, row, keys, labels):
    """返回 (best_label, best_p, correct)。"""
    import math

    scores = {}
    for y in labels:
        total = math.log(prior[y])
        for feature in keys:
            total += math.log(lik[(feature, y, row["x"][feature])])
        scores[y] = total
    peak = max(scores.values())
    weights = {y: math.exp(value - peak) for y, value in scores.items()}
    mass = sum(weights.values())
    best = max(weights, key=lambda y: weights[y])
    return best, weights[best] / mass, best == row["y"]


def risk_coverage(prior, lik, rows, keys, labels, tau):
    covered = correct = 0
    for row in rows:
        best, p, ok = posterior_rows(prior, lik, row, keys, labels)
        if p >= tau:
            covered += 1
            correct += 1 if ok else 0
    n = len(rows)
    return {
        "tau": tau,
        "covered": covered,
        "coverage": covered / n,
        "covered_correct": correct,
        "accuracy_covered": correct / covered if covered else 0.0,
        "accuracy_all": sum(1 for row in rows if posterior_rows(prior, lik, row, keys, labels)[2]) / n,
    }


def choose_tau(prior, lik, val_rows, keys, labels, grid=TAU_GRID, guarantee=MIN_GUARANTEE):
    """在验证集上选 τ：在覆盖内准确率 ≥ guarantee 的前提下，覆盖越多越好。"""
    curve = [risk_coverage(prior, lik, val_rows, keys, labels, tau) for tau in grid]
    feasible = [row for row in curve if row["accuracy_covered"] >= guarantee]
    if feasible:
        best = max(feasible, key=lambda row: (row["coverage"], row["accuracy_covered"]))
    else:
        best = max(curve, key=lambda row: (row["accuracy_covered"], row["coverage"]))
    return best, curve


def run_selective(train_rows, test_rows, keys, labels, model, val_ratio=0.2,
                  seed=20260905, grid=TAU_GRID):
    prior, lik = parameters(model, labels)
    fit, val = stratified_split(train_rows, val_ratio=val_ratio, seed=seed)
    best, val_curve = choose_tau(prior, lik, val, keys, labels, grid=grid)
    tau = best["tau"]

    test_curve = [risk_coverage(prior, lik, test_rows, keys, labels, t) for t in grid]
    at_tau = next(row for row in test_curve if row["tau"] == tau)

    return {
        "tau_grid": list(grid),
        "tau_selected": tau,
        "guarantee": MIN_GUARANTEE,
        "val_curve": val_curve,
        "test_curve": test_curve,
        "selected_test": at_tau,
        "split": {"val_ratio": val_ratio, "seed": seed,
                  "fit_rows": len(fit), "val_rows": len(val)},
        "note": "τ 在训练集留出上选，测试集只汇报；被拒答的病例转人工，不计入自动判定准确率。",
    }


def _demo():
    import bayes
    import data as data_module

    d = data_module.load_dataset()
    model = bayes.estimate_network(d["train"], d["features"], d["labels"], alpha=1.0)
    result = run_selective(d["train"], d["test"], d["feature_keys"], d["labels"], model)
    print("选中 τ =", result["tau_selected"])
    print("测试集：覆盖 %.1f%%（%d 例），覆盖内准确率 %.4f，全量准确率 %.4f"
          % (100 * result["selected_test"]["coverage"], result["selected_test"]["covered"],
             result["selected_test"]["accuracy_covered"], result["selected_test"]["accuracy_all"]))


if __name__ == "__main__":
    _demo()
