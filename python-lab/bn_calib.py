"""STEP 12 贝叶斯网络改进（补充）：后验温度校准。

前两个尝试都没有解决“后验饱和”：
  - `bn_corr.py`：对相关证据簇降权 → 验证集上 γ* 退回 0，等于没改；
  - `bn_tan.py`：用 Chow–Liu 树建模证据相关（MI 最大只有 0.0107）→ 准确率打平，
    饱和反而略增。

这提示一件事：饱和的主要来源不是“重复计数”，而是 16 条证据的似然比本身就在连乘。
既然排序（Top-1）是对的、只是数值不可信，那就该做**校准**而不是继续改结构：

    P_T(y | e) ∝ P(y | e) ^ (1/T)，T ≥ 1

T 只在训练集留出上按对数损失（NLL）选；测试集只汇报。
校准是单调变换，**Top-1 不变**——它解决的是“概率不可解释”，不是“分类错了”。
"""

from __future__ import annotations

import math

from bn_corr import parameters, stratified_split

T_GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 40.0)


def log_joint(prior, lik, evidence, labels):
    """朴素贝叶斯的对数联合：log P(y) + Σ log P(e_i|y)。"""
    scores = {}
    for y in labels:
        total = math.log(prior[y])
        for feature, value in evidence.items():
            total += math.log(lik[(feature, y, value)])
        scores[y] = total
    return scores


def calibrated_posterior(log_joint_scores, temperature):
    """P_T ∝ exp(score / T)。"""
    scaled = {y: value / temperature for y, value in log_joint_scores.items()}
    peak = max(scaled.values())
    weights = {y: math.exp(value - peak) for y, value in scaled.items()}
    mass = sum(weights.values())
    return {y: weights[y] / mass for y in weights}


def nll(log_joint_scores, temperature, truth):
    """单个病例在温度 T 下的对数损失。"""
    posterior = calibrated_posterior(log_joint_scores, temperature)
    return -math.log(max(posterior[truth], 1e-300))


def evaluate(prior, lik, rows, keys, labels, temperature):
    correct = 0
    nll_sum = 0.0
    tops = []
    for row in rows:
        evidence = {k: row["x"][k] for k in keys}
        scores = log_joint(prior, lik, evidence, labels)
        posterior = calibrated_posterior(scores, temperature)
        best = max(posterior, key=lambda y: posterior[y])
        if best == row["y"]:
            correct += 1
        nll_sum += -math.log(max(posterior[row["y"]], 1e-300))
        tops.append(posterior[best])
    n = len(rows)
    return {
        "accuracy": correct / n,
        "correct": correct,
        "mean_nll": nll_sum / n,
        "mean_top_posterior": sum(tops) / n,
        "cases_above_0.999": sum(1 for p in tops if p > 0.999),
        "cases_above_0.99": sum(1 for p in tops if p > 0.99),
        "total": n,
    }


def run_calibration(train_rows, test_rows, keys, labels, model, case_row=None,
                    val_ratio=0.2, seed=20260904, grid=T_GRID):
    prior, lik = parameters(model, labels)
    fit, val = stratified_split(train_rows, val_ratio=val_ratio, seed=seed)

    curve = []
    for temperature in grid:
        stats = evaluate(prior, lik, val, keys, labels, temperature)
        curve.append({"temperature": temperature, "val_mean_nll": stats["mean_nll"],
                      "val_accuracy": stats["accuracy"]})
    best = min(curve, key=lambda row: (row["val_mean_nll"], row["temperature"]))
    t_star = best["temperature"]

    before = evaluate(prior, lik, test_rows, keys, labels, 1.0)
    after = evaluate(prior, lik, test_rows, keys, labels, t_star)

    result = {
        "temperature_grid": curve,
        "temperature_selected": t_star,
        "val_nll_selected": best["val_mean_nll"],
        "split": {"val_ratio": val_ratio, "seed": seed,
                  "fit_rows": len(fit), "val_rows": len(val)},
        "before": before,
        "after": after,
        "note": "单调变换：Top-1 排名不变，只改概率数值；解决‘概率不可解释’，不解决分类错误。",
    }

    if case_row is not None:
        evidence = {k: case_row["x"][k] for k in keys}
        scores = log_joint(prior, lik, evidence, labels)
        raw = calibrated_posterior(scores, 1.0)
        cal = calibrated_posterior(scores, t_star)
        result["case156"] = {
            "posterior_before": sorted(({"value": y, "p": p} for y, p in raw.items()),
                                       key=lambda row: -row["p"]),
            "posterior_after": sorted(({"value": y, "p": p} for y, p in cal.items()),
                                      key=lambda row: -row["p"]),
        }
    return result


def _demo():
    import bayes
    import data as data_module

    d = data_module.load_dataset()
    model = bayes.estimate_network(d["train"], d["features"], d["labels"], alpha=1.0)
    result = run_calibration(d["train"], d["test"], d["feature_keys"], d["labels"], model,
                             case_row=d["test"][156])
    print("选中 T =", result["temperature_selected"], "| val NLL = %.4f" % result["val_nll_selected"])
    print("before:", {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in result["before"].items()})
    print("after: ", {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in result["after"].items()})
    print("case156 top1 before/after:", result["case156"]["posterior_before"][0],
          result["case156"]["posterior_after"][0])


if __name__ == "__main__":
    _demo()
