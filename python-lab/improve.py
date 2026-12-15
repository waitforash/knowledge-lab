"""STEP 6 实验：两条改进的前后对比，结果写入 results.json。

跑法（在 python-lab 下）：

    py -3 improve.py            # 全部改进
    py -3 improve.py --dt       # 只跑决策树 CCP
    py -3 improve.py --bn       # 只跑贝叶斯网络相关实验

写入的块：
  results["dt_ccp"]        代价复杂度后剪枝
  results["bn_pool"]       相关证据降权（负结果，作为对照）
  results["bn_tan"]        树增强朴素贝叶斯（Chow–Liu）
  results["bn_calib"]      温度校准（按 NLL 选 T，退化为 T=1）
  results["bn_selective"]  选择性预测（拒答/转人工，正面结果）

不改动 S1–S4 的任何逻辑：只 import data / bayes / tree，以及新增的 ccp / bn_* 模块。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
from pathlib import Path

import bayes
import bn_calib
import bn_corr
import bn_selective
import bn_tan
import ccp
import data
import tree as tree_module

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"


def load_results(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def build_full_tree(rows, features):
    return tree_module.build_tree(rows, features, max_depth=None, min_leaf=1)


def baseline_numbers(results):
    """从旧块里取对照数字，保证报告里的“改进前”与 results.json 同源。"""
    evaluation = results.get("evaluation", {})
    return {
        "bn_accuracy": evaluation.get("bn", {}).get("accuracy"),
        "pruned_tree": {
            "accuracy": evaluation.get("dt", {}).get("accuracy"),
            "size": evaluation.get("pruned_size"),
        },
        "unpruned_tree": {
            "accuracy": evaluation.get("unpruned", {}).get("accuracy"),
            "size": evaluation.get("unpruned", {}).get("size"),
        },
    }


def run_dt(d, results):
    result, pruned = ccp.run_ccp(
        d["train"], d["test"], d["dt_features"], d["labels"],
        tree_module.predict, build_full_tree,
    )
    before = baseline_numbers(results)
    result["baseline"] = {
        "prepruned": before["pruned_tree"],
        "unpruned": before["unpruned_tree"],
    }
    result["delta_vs_unpruned"] = {
        "nodes": result["pruned_tree"]["nodes"] - (before["unpruned_tree"] or {}).get("nodes", 0),
        "leaves": result["pruned_tree"]["leaves"] - (before["unpruned_tree"] or {}).get("leaves", 0),
        "depth": result["pruned_tree"]["depth"] - (before["unpruned_tree"] or {}).get("depth", 0),
        "accuracy": (result["accuracy"] - (before["unpruned_tree"] or {}).get("accuracy", 0)),
    }
    return result


def run_bn(d, model, results):
    keys = d["feature_keys"]
    labels = d["labels"]
    case = d["test"][156]

    pool = bn_corr.run_bn_corr(d["train"], d["test"], keys, labels, model, case_row=case)
    tan, _ = bn_tan.run_tan(d["train"], d["test"], keys, labels, case_row=case)
    calib = bn_calib.run_calibration(d["train"], d["test"], keys, labels, model, case_row=case)
    selective = bn_selective.run_selective(d["train"], d["test"], keys, labels, model)

    before = baseline_numbers(results)
    for block in (pool, tan, calib, selective):
        block["baseline_accuracy"] = before["bn_accuracy"]
    tan["delta_accuracy"] = (tan["test_accuracy"] - (before["bn_accuracy"] or 0))
    return {"bn_pool": pool, "bn_tan": tan, "bn_calib": calib, "bn_selective": selective}


def print_summary(results):
    evaluation = results.get("evaluation", {})
    dt_ccp = results.get("dt_ccp", {})
    print("\n=== 决策树：预剪枝 / 未剪枝 / CCP ===")
    if evaluation:
        print("预剪枝 (max_depth=4, min_leaf=8): %s, acc=%.4f"
              % (evaluation.get("pruned_size"), evaluation.get("dt", {}).get("accuracy", 0)))
        print("未剪枝 (None, 1)             : %s, acc=%.4f"
              % (evaluation.get("unpruned", {}).get("size"),
                 evaluation.get("unpruned", {}).get("accuracy", 0)))
    if dt_ccp:
        print("CCP  (step=%d, alpha=%s)      : %s, acc=%.4f"
              % (dt_ccp["selected_step"], dt_ccp["selected_alpha"],
                 dt_ccp["pruned_tree"], dt_ccp["accuracy"]))

    pool = results.get("bn_pool", {})
    tan = results.get("bn_tan", {})
    calib = results.get("bn_calib", {})
    selective = results.get("bn_selective", {})
    print("\n=== 贝叶斯网络 ===")
    if pool:
        print("降权试验: γ*=%s（0 表示验证集选择了“不降权”）| test acc %.4f"
              % (pool.get("gamma_selected"), pool.get("test_accuracy_after", 0)))
    if tan:
        print("TAN     : %d 条证据依赖, test acc %.4f（NB 基线 %.4f）"
              % (tan.get("edge_count", 0), tan.get("test_accuracy", 0),
                 tan.get("baseline_accuracy", 0)))
    if calib:
        print("温度校准: T*=%s | before>0.999: %d, after>0.999: %d"
              % (calib.get("temperature_selected"),
                 calib.get("before", {}).get("cases_above_0.999", 0),
                 calib.get("after", {}).get("cases_above_0.999", 0)))
    if selective:
        row = selective.get("selected_test", {})
        print("选择性预测: τ=%s | 覆盖 %.1f%% | 覆盖内准确率 %.4f（全量 %.4f）"
              % (selective.get("tau_selected"), 100 * row.get("coverage", 0),
                 row.get("accuracy_covered", 0), row.get("accuracy_all", 0)))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="两条改进的前后对比")
    parser.add_argument("--results", default=str(RESULTS_PATH))
    parser.add_argument("--dt", action="store_true", help="只跑决策树")
    parser.add_argument("--bn", action="store_true", help="只跑贝叶斯网络")
    args = parser.parse_args(argv)

    only = args.dt or args.bn
    run_dt_flag = args.dt or not only
    run_bn_flag = args.bn or not only

    d = data.load_dataset()
    results = load_results(Path(args.results))
    results.setdefault("runs", [])
    results["runs"].append({
        "script": "improve.py",
        "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "dt": bool(run_dt_flag),
        "bn": bool(run_bn_flag),
    })

    if run_dt_flag:
        results["dt_ccp"] = run_dt(d, results)
    if run_bn_flag:
        model = bayes.estimate_network(d["train"], d["features"], d["labels"], alpha=1.0)
        results.update(run_bn(d, model, results))

    results["improvement_meta"] = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dt_parameters": {
            "prepruned": {"max_depth": 4, "min_leaf": 8},
            "unpruned": {"max_depth": None, "min_leaf": 1},
            "ccp": {"base": "max_depth=None, min_leaf=1",
                    "selection": "training 80/20 stratified holdout",
                    "criterion": "weakest-link cost-complexity, step chosen by val accuracy"},
        },
        "bn_parameters": {"alpha": 1.0, "clusters_phi_threshold": bn_corr.PHI_THRESHOLD,
                          "tan": "Chow–Liu tree over 16 evidences, Laplace alpha=1.0"},
        "no_test_leakage": "所有选择（α/步数、γ、T、τ）都只在训练集留出上做；测试集只汇报。",
    }

    Path(args.results).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print_summary(results)
    print("\n结果已写入 %s" % args.results)


if __name__ == "__main__":
    main()
