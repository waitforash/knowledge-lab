"""STEP 8 对照检查：results.json 复现 + 可选 baseline 逐字段比对。

两类检查：

1. **自洽性回归（默认）**——用当前代码重算所有关键量，逐条比对
   `results.json` 里记录的数值。它主要防的是“代码改了、数字没重跑”
   以及“手工改过 results.json”，不证明算法正确。
2. **baseline 对照（可选）**——若存在 `reference/baseline.json`
   （或 `--baseline PATH` 指定的文件），再逐字段比对。缺失时明确跳过，
   绝不为了对齐基线去改代码或改数字。

用法：
    py -3 compare_check.py                 # 只做自洽性回归
    py -3 compare_check.py --evaluate      # 额外复现 1000 例评估（约数秒）
    py -3 compare_check.py --baseline ../reference/baseline.json

退出码：0 全部通过；1 有 FAIL。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bayes
import ccp
import data as data_module
import tree as tree_module

LAB_DIR = Path(__file__).resolve().parent
RESULTS_PATH = LAB_DIR / "results.json"
DATA_PATH = data_module.DEFAULT_DATA_PATH

# 浮点比较：绝对值 1e-9 内视为相同（概率、增益都用这个量级）
TOL = 1e-9


# --------------------------------------------------------------------------
# 检查结果收集
# --------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.rows = []
        self.failed = 0
        self.skipped = 0

    def check(self, section, name, expected, actual, tol=None):
        ok = equal(expected, actual, tol)
        if not ok:
            self.failed += 1
        self.rows.append((ok, section, name, expected, actual))

    def skip(self, section, name, reason):
        self.skipped += 1
        self.rows.append((None, section, name, reason, ""))

    def summary(self):
        passed = sum(1 for r in self.rows if r[0] is True)
        return passed, self.failed, self.skipped


def equal(expected, actual, tol=None):
    """容错的相等判断：数字用容差，列表逐项递归，字典按键递归。"""
    if tol is not None and is_number(expected) and is_number(actual):
        return abs(float(expected) - float(actual)) <= tol
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            equal(e, a, tol) for e, a in zip(expected, actual))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected) != set(actual):
            return False
        return all(equal(expected[k], actual[k], tol) for k in expected)
    if is_number(expected) and is_number(actual):
        return abs(float(expected) - float(actual)) <= TOL
    return expected == actual


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fmt(value, limit=64):
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def print_rows(report):
    width = max([len(r[1]) for r in report.rows] + [7])
    name_width = max([len(r[2]) for r in report.rows] + [10])
    for ok, section, name, expected, actual in report.rows:
        tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        line = "[%-4s] %-*s %-*s  expected=%-40s actual=%s" % (
            tag, width, section, name_width, name,
            fmt(expected, 40), fmt(actual))
        print(line)


# --------------------------------------------------------------------------
# 复现：用当前代码重算关键量
# --------------------------------------------------------------------------
def recompute(d):
    """重算 results.json 里记录的每一项。"""
    model = bayes.estimate_network(d["train"], d["features"], d["labels"], alpha=1.0)
    stats = bayes.validate(model)
    tree = tree_module.build_tree(
        d["train"], d["dt_features"],
        max_depth=tree_module.DEFAULT_MAX_DEPTH,
        min_leaf=tree_module.DEFAULT_MIN_LEAF,
    )

    # BN 检查点（S2）：E_201=1, E_123=0
    evidence = {"E_201": 1, "E_123": 0}
    posterior, z, trace = bayes.infer(model, "Disease", evidence)

    # 病例 156 全证据
    row = d["test"][156]
    full_evidence = {k: row["x"][k] for k in d["feature_keys"]}
    case_post, case_z, case_trace = bayes.infer(model, "Disease", full_evidence)
    case_dt = tree_module.predict(tree, row["x"])

    # 缺失值样本：把树的根特征当作未知
    root_feature = tree["feature"]
    hidden_x = {k: v for k, v in row["x"].items() if k != root_feature}
    hidden_evidence = {k: v for k, v in full_evidence.items() if k != root_feature}
    hidden_post, _, hidden_trace = bayes.infer(model, "Disease", hidden_evidence)
    hidden_dt = tree_module.predict(tree, hidden_x)

    return {
        "model": model,
        "stats": stats,
        "tree": tree,
        "checkpoint": {
            "z": z,
            "trace_len": len(trace),
            "posterior_sum": sum(r["p"] for r in posterior),
            "posterior": [{"value": r["value"], "p": r["p"]} for r in posterior],
        },
        "case": {
            "bn": {
                "z": case_z,
                "trace_len": len(case_trace),
                "posterior": [{"value": r["value"], "p": r["p"]} for r in case_post],
            },
            "dt": {
                "label": case_dt["label"],
                "confidence": case_dt["confidence"],
                "fallback": case_dt["fallback"],
                "path": [step["feature"] for step in case_dt["path"]],
            },
        },
        "fallback": {
            "hidden": root_feature,
            "fallback": hidden_dt["fallback"],
            "fallback_depth": next((i for i, s in enumerate(hidden_dt["path"]) if s["fallback"]), None),
            "dt_label": hidden_dt["label"],
            "dt_confidence": hidden_dt["confidence"],
            "dt_node_n": hidden_dt["node"]["n"],
            "bn_top1_value": hidden_post[0]["value"],
        },
    }


def check_against_results(report, d, fresh, results):
    """逐块比对 results.json。缺块时记 SKIP，不静默通过。"""
    # 数据文件本身
    ds = results.get("dataset", {})
    if "md5" in ds:
        report.check("data", "file.md5", ds["md5"], data_md5())
        report.check("data", "file.bytes", ds["bytes"], DATA_PATH.stat().st_size)
    else:
        report.skip("data", "file.md5", "results.json 无 dataset.md5")

    # S1 形状断言
    shape = results.get("shape_assertions")
    if shape:
        report.check("shape", "all_passed", True, shape["all_passed"])
        for item in shape["checks"]:
            report.check("shape", item["name"], item["expected"], item["actual"])
    else:
        report.skip("shape", "shape_assertions", "results.json 无该块，请先跑 run.py")

    # S2 BN
    bn = results.get("bayes", {})
    if bn:
        report.check("bn", "node_count", bn["node_count"], len(fresh["model"]["nodes"]))
        report.check("bn", "cpt_parent_assignments", bn["cpt_parent_assignments"],
                     fresh["stats"]["rows"])
        report.check("bn", "cpt_max_deviation", bn["cpt_max_deviation"],
                     fresh["stats"]["max_deviation"], tol=TOL)
        cp = bn["checkpoint"]
        report.check("bn", "checkpoint.z", cp["z"], fresh["checkpoint"]["z"], tol=TOL)
        report.check("bn", "checkpoint.trace_len", cp["trace_len"],
                     fresh["checkpoint"]["trace_len"])
        report.check("bn", "checkpoint.posterior_sum", cp["posterior_sum"],
                     fresh["checkpoint"]["posterior_sum"], tol=TOL)
        for want, got in zip(cp["posterior"], fresh["checkpoint"]["posterior"]):
            report.check("bn", "posterior[%s]" % want["value"], want["p"], got["p"], tol=TOL)
    else:
        report.skip("bn", "bayes", "results.json 无该块")

    # S3 DT
    tr = results.get("tree", {})
    if tr:
        report.check("tree", "root.feature", tr["root"]["feature"], fresh["tree"]["feature"])
        report.check("tree", "root.gain", tr["root"]["gain"], fresh["tree"]["gain"], tol=TOL)
        report.check("tree", "size", tr["size"], tree_module.size(fresh["tree"]))
        report.check("tree", "rule_count", tr["rule_count"],
                     len(tree_module.rules(fresh["tree"])))
    else:
        report.skip("tree", "tree", "results.json 无该块")

    # 病例 156
    case = results.get("case", {})
    if case:
        report.check("case", "bn.trace_len", case["bn"]["trace_len"],
                     fresh["case"]["bn"]["trace_len"])
        report.check("case", "bn.top1", case["bn"]["posterior"][0]["value"],
                     fresh["case"]["bn"]["posterior"][0]["value"])
        report.check("case", "bn.top1_p", case["bn"]["posterior"][0]["p"],
                     fresh["case"]["bn"]["posterior"][0]["p"], tol=TOL)
        report.check("case", "dt.label", case["dt"]["label"], fresh["case"]["dt"]["label"])
        report.check("case", "dt.fallback", case["dt"]["fallback"],
                     fresh["case"]["dt"]["fallback"])
        report.check("case", "dt.confidence", case["dt"]["confidence"],
                     fresh["case"]["dt"]["confidence"], tol=TOL)
        report.check("case", "dt.path",
                     [step["feature"] for step in case["dt"]["path"]],
                     fresh["case"]["dt"]["path"])
    else:
        report.skip("case", "case", "results.json 无该块")

    # 缺失值样本
    fb = results.get("fallback_case")
    if fb:
        report.check("fallback", "hidden", fb["hidden"][0], fresh["fallback"]["hidden"])
        report.check("fallback", "dt.fallback", fb["fallback"],
                     fresh["fallback"]["fallback"])
        report.check("fallback", "dt.fallback_depth", fb["fallback_depth"],
                     fresh["fallback"]["fallback_depth"])
        report.check("fallback", "dt.label", fb["dt_label"], fresh["fallback"]["dt_label"])
        report.check("fallback", "dt.confidence", fb["dt_confidence"],
                     fresh["fallback"]["dt_confidence"], tol=TOL)
        report.check("fallback", "bn.top1", fb["bn_top1_after"]["value"],
                     fresh["fallback"]["bn_top1_value"])
    else:
        report.skip("fallback", "fallback_case", "results.json 无该块")


def data_md5():
    import hashlib
    digest = hashlib.md5()
    with open(DATA_PATH, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_evaluation(report, d, fresh, results):
    """复现 1000 例评估（可选，几秒钟）。"""
    labels = d["labels"]
    index_of = {label: i for i, label in enumerate(labels)}
    total = len(d["test"])
    bn_matrix = [[0] * len(labels) for _ in labels]
    dt_matrix = [[0] * len(labels) for _ in labels]
    bn_correct = dt_correct = 0

    for row in d["test"]:
        evidence = {k: row["x"][k] for k in d["feature_keys"]}
        posterior, _, _ = bayes.infer(fresh["model"], "Disease", evidence)
        pred_bn = posterior[0]["value"]
        pred_dt = tree_module.predict(fresh["tree"], row["x"])["label"]
        bn_correct += pred_bn == row["y"]
        dt_correct += pred_dt == row["y"]
        bn_matrix[index_of[row["y"]]][index_of[pred_bn]] += 1
        dt_matrix[index_of[row["y"]]][index_of[pred_dt]] += 1

    unpruned = tree_module.build_tree(d["train"], d["dt_features"], max_depth=None, min_leaf=1)
    unpruned_matrix = [[0] * len(labels) for _ in labels]
    unpruned_correct = 0
    for row in d["test"]:
        pred = tree_module.predict(unpruned, row["x"])["label"]
        if pred == row["y"]:
            unpruned_correct += 1
        unpruned_matrix[index_of[row["y"]]][index_of[pred]] += 1

    fresh_eval = {
        "bn_accuracy": bn_correct / total,
        "dt_accuracy": dt_correct / total,
        "unpruned_accuracy": unpruned_correct / total,
        "bn_matrix": bn_matrix,
        "dt_matrix": dt_matrix,
        "unpruned_matrix": unpruned_matrix,
        "unpruned_nodes": tree_module.size(unpruned)["nodes"],
    }

    ev = results.get("evaluation")
    if not ev:
        report.skip("eval", "evaluation", "results.json 无该块，请跑 run.py --evaluate")
        return fresh_eval
    report.check("eval", "bn.accuracy", ev["bn"]["accuracy"], fresh_eval["bn_accuracy"], tol=TOL)
    report.check("eval", "dt.accuracy", ev["dt"]["accuracy"], fresh_eval["dt_accuracy"], tol=TOL)
    report.check("eval", "bn.matrix", ev["bn"]["matrix"], bn_matrix)
    report.check("eval", "dt.matrix", ev["dt"]["matrix"], dt_matrix)
    report.check("eval", "unpruned.accuracy", ev["unpruned"]["accuracy"],
                 fresh_eval["unpruned_accuracy"], tol=TOL)
    report.check("eval", "unpruned.size.nodes", ev["unpruned"]["size"]["nodes"],
                 fresh_eval["unpruned_nodes"])

    # 未剪枝混淆矩阵的守恒律：行和等于各真实类的样本数（其总和即测试集规模），
    # 全部元素之和 = 测试集规模，对角线和 = 未剪枝准确率 × 测试集规模。
    # 注意测试集是均衡的（每类 200 例），所以“每行都等于 1000”是错的量纲。
    # 这些不变量作用在**记录下来的矩阵**上，而不是刚算出来的矩阵上。
    recorded = ev["unpruned"]["matrix"]
    report.check("eval", "unpruned.matrix", recorded, unpruned_matrix)
    true_counts = [0] * len(labels)
    for row in d["test"]:
        true_counts[index_of[row["y"]]] += 1
    row_sums = [sum(r) for r in recorded]
    diag = sum(recorded[i][i] for i in range(len(labels)))
    report.check("eval", "unpruned.matrix.row_sums", true_counts, row_sums)
    report.check("eval", "unpruned.matrix.total", total, sum(row_sums))
    report.check("eval", "unpruned.matrix.diag", ev["unpruned"]["accuracy"] * total, diag,
                 tol=TOL)
    return fresh_eval


# --------------------------------------------------------------------------
# baseline 对照（可选）
# --------------------------------------------------------------------------
def normalize_posterior(obj):
    """把几种可能的 baseline 写法统一成 {疾病: 概率}。"""
    if isinstance(obj, dict):
        return {k: float(v) for k, v in obj.items()}
    out = {}
    for item in obj or []:
        if isinstance(item, dict):
            key = item.get("value") or item.get("disease") or item.get("label")
            out[key] = float(item.get("p", item.get("prob")))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out[item[0]] = float(item[1])
    return out


def path_features(obj):
    """把 baseline 的路径统一成特征名列表。"""
    out = []
    for step in obj or []:
        if isinstance(step, dict):
            out.append(step.get("feature") or step.get("f") or step.get("node"))
        else:
            out.append(str(step).split("=")[0].strip())
    return out


def find_baseline(explicit):
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    for candidate in (LAB_DIR.parent / "reference" / "baseline.json",
                      LAB_DIR.parent / "data" / "baseline.json",
                      LAB_DIR / "baseline.json"):
        if candidate.is_file():
            return candidate
    return None


def check_baseline(report, d, fresh, baseline):
    """只比对 baseline 里真实存在、且本实现有对应量的字段。"""
    print("\nbaseline: %s" % baseline)
    try:
        base = json.loads(Path(baseline).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.skip("baseline", "load", "读取失败：%s" % exc)
        return {}

    found = {}

    def lookup(*keys):
        node = base
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return None
            node = node[key]
        return node

    loaded_case = lookup("case156") or lookup("case") or {}

    bn = (loaded_case.get("bn") or {}) if isinstance(loaded_case, dict) else {}
    if "z" in bn:
        report.check("baseline", "case156.bn.z", bn["z"], fresh["case"]["bn"]["z"], tol=TOL)
        found["z"] = True
    if "trace_len" in bn:
        report.check("baseline", "case156.bn.trace_len", bn["trace_len"],
                     fresh["case"]["bn"]["trace_len"])
        found["trace_len"] = True
    if "posterior" in bn:
        want = normalize_posterior(bn["posterior"])
        got = {r["value"]: r["p"] for r in fresh["case"]["bn"]["posterior"]}
        if set(want) == set(got):
            for label in want:
                report.check("baseline", "case156.bn.posterior[%s]" % label, want[label],
                             got[label], tol=TOL)
            found["posterior"] = True
        else:
            report.skip("baseline", "case156.bn.posterior",
                        "疾病键不一致：%s vs %s" % (sorted(want), sorted(got)))

    dt = (loaded_case.get("dt") or {}) if isinstance(loaded_case, dict) else {}
    if "path" in dt:
        report.check("baseline", "case156.dt.path", path_features(dt["path"]),
                     fresh["case"]["dt"]["path"])
        found["dt_path"] = True
    if "fallback" in dt:
        report.check("baseline", "case156.dt.fallback", bool(dt["fallback"]),
                     fresh["case"]["dt"]["fallback"])
        found["dt_fallback"] = True

    ev = base.get("evaluation") or {}
    for key, fresh_key in (("bn_accuracy", "bn_accuracy"), ("dt_accuracy", "dt_accuracy"),
                           ("unpruned_accuracy", "unpruned_accuracy"),
                           ("unpruned_nodes", "unpruned_nodes")):
        if key in ev:
            if "eval" not in fresh:
                report.skip("baseline", "evaluation.%s" % key,
                            "baseline 含该字段，但未加 --evaluate")
                continue
            report.check("baseline", "evaluation.%s" % key, ev[key],
                         fresh["eval"][fresh_key], tol=TOL)
            found[key] = True

    if not found:
        report.skip("baseline", "*", "文件存在但没有可识别的字段（顶层键：%s）"
                    % sorted(base)[:8])
    return found


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def check_improvements(report, d, results):
    """第 6 节新增块（dt_ccp / bn_*）的守恒律断言。

    这里的检查分两类：
      - **不变量**：混淆矩阵行和 = 各类真实样本数、对角线和 = 准确率 × 总数、
        簇划分覆盖全部证据、TAN 边数 = 证据数 - 1 …
      - **重放**：按记录的步数在完整树上重放剪枝，节点数/准确率必须与记录一致。
    """
    labels = d["labels"]
    total = len(d["test"])
    index_of = {label: i for i, label in enumerate(labels)}
    true_counts = [0] * len(labels)
    for row in d["test"]:
        true_counts[index_of[row["y"]]] += 1

    # ---------------- 决策树 CCP ----------------
    dt_ccp = results.get("dt_ccp")
    if not dt_ccp:
        report.skip("improve", "dt_ccp", "results.json 无 dt_ccp 块（先跑 improve.py）")
    else:
        matrix = dt_ccp["matrix"]
        row_sums = [sum(r) for r in matrix]
        diag = sum(matrix[i][i] for i in range(len(matrix)))
        report.check("improve", "dt_ccp.matrix.row_sums", true_counts, row_sums)
        report.check("improve", "dt_ccp.matrix.total", total, sum(row_sums))
        report.check("improve", "dt_ccp.matrix.diag", dt_ccp["accuracy"] * total, diag, tol=TOL)
        report.check("improve", "dt_ccp.correct", dt_ccp["correct"],
                     round(dt_ccp["accuracy"] * total))
        report.check("improve", "dt_ccp.step_in_range", True,
                     1 <= dt_ccp["selected_step"] <= dt_ccp["sequence_steps"])
        report.check("improve", "dt_ccp.replayed_steps", dt_ccp["selected_step"],
                     dt_ccp["replayed_steps"])

        evaluation = results.get("evaluation") or {}
        if evaluation.get("unpruned"):
            report.check("improve", "dt_ccp.full_tree == 未剪枝树",
                         evaluation["unpruned"]["size"], dt_ccp["full_tree"])

        # 重放：重建完整树，按记录的步数剪枝，再数节点、重算准确率
        full = tree_module.build_tree(d["train"], d["dt_features"],
                                      max_depth=None, min_leaf=1)
        pruned, done = ccp.replay_steps(full, dt_ccp["selected_step"])
        report.check("improve", "dt_ccp.pruned_tree (重放)", tree_module.size(pruned),
                     dt_ccp["pruned_tree"])
        report.check("improve", "dt_ccp.replayed_steps (重放)", dt_ccp["selected_step"], done)
        report.check("improve", "dt_ccp.accuracy (重放)", dt_ccp["accuracy"],
                     ccp.accuracy(pruned, d["test"], tree_module.predict))

    # ---------------- 贝叶斯网络：降权试验 ----------------
    pool = results.get("bn_pool")
    if not pool:
        report.skip("improve", "bn_pool", "results.json 无 bn_pool 块")
    else:
        members = [key for cluster in pool["clusters"] for key in cluster["members"]]
        report.check("improve", "bn_pool.clusters 覆盖全部证据", sorted(d["feature_keys"]),
                     sorted(members))
        report.check("improve", "bn_pool.cluster_count", len(pool["clusters"]),
                     pool["cluster_count"])
        gamma_values = [row["gamma"] for row in pool["gamma_grid"]]
        report.check("improve", "bn_pool.gamma 在网格内", True,
                     pool["gamma_selected"] in gamma_values)
        if pool["gamma_selected"] == 0:
            report.check("improve", "bn_pool.γ=0 时前后一致", pool["test_accuracy_before"],
                         pool["test_accuracy_after"])

    # ---------------- 贝叶斯网络：TAN ----------------
    tan = results.get("bn_tan")
    if not tan:
        report.skip("improve", "bn_tan", "results.json 无 bn_tan 块")
    else:
        report.check("improve", "bn_tan.edge_count", len(d["feature_keys"]) - 1,
                     tan["edge_count"])
        children = [edge["child"] for edge in tan["tree_edges"]]
        # 树的根没有父节点，因此 16 个证据里应当恰好 15 个各出现一次，剩下 1 个是根
        report.check("improve", "bn_tan.父节点唯一且缺 1 个", True,
                     len(children) == len(set(children)) == len(d["feature_keys"]) - 1
                     and set(children) <= set(d["feature_keys"])
                     and len(set(d["feature_keys"]) - set(children)) == 1)
        report.check("improve", "bn_tan.test_accuracy 在 [0,1]", True,
                     0.0 <= tan["test_accuracy"] <= 1.0)
        case = tan.get("case156")
        if case:
            report.check("improve", "bn_tan.case156 后验和", 1.0,
                         sum(row["p"] for row in case["posterior"]))
            report.check("improve", "bn_tan.case156 top1 一致", case["top1"],
                         case["posterior"][0]["value"])

    # ---------------- 贝叶斯网络：温度校准 ----------------
    calib = results.get("bn_calib")
    if not calib:
        report.skip("improve", "bn_calib", "results.json 无 bn_calib 块")
    else:
        temps = [row["temperature"] for row in calib["temperature_grid"]]
        report.check("improve", "bn_calib.T 在网格内", True,
                     calib["temperature_selected"] in temps)
        # 单调变换不改变 Top-1，因此前后准确率必须完全相同
        report.check("improve", "bn_calib.校准前后准确率不变",
                     calib["before"]["accuracy"], calib["after"]["accuracy"])

    # ---------------- 贝叶斯网络：选择性预测 ----------------
    selective = results.get("bn_selective")
    if not selective:
        report.skip("improve", "bn_selective", "results.json 无 bn_selective 块")
    else:
        row = selective["selected_test"]
        report.check("improve", "bn_selective.τ 在网格内", True,
                     selective["tau_selected"] in selective["tau_grid"])
        report.check("improve", "bn_selective.coverage 一致",
                     row["covered"] / total, row["coverage"])
        expected = row["covered_correct"] / row["covered"] if row["covered"] else 0.0
        report.check("improve", "bn_selective.覆盖内准确率一致", expected,
                     row["accuracy_covered"])
        report.check("improve", "bn_selective.覆盖数 ≤ 总数", True, row["covered"] <= total)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="复现 results.json 并可选对照 baseline")
    parser.add_argument("--results", default=str(RESULTS_PATH), help="results.json 路径")
    parser.add_argument("--baseline", default=None, help="baseline.json 路径（可选）")
    parser.add_argument("--no-default-baseline", action="store_true",
                        help="即使存在 reference/baseline.json 也不比对")
    parser.add_argument("--evaluate", action="store_true", help="额外复现 1000 例评估")
    args = parser.parse_args(argv)

    results_path = Path(args.results)
    if not results_path.is_file():
        raise SystemExit("找不到 %s；先运行 run.py" % results_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))

    d = data_module.load_dataset(DATA_PATH)
    print("data:", DATA_PATH)
    print("shape:", (len(d["train"]), len(d["test"]), len(d["features"]), len(d["labels"])),
          "| results.json 生成于", results.get("generated_at", "未知"))

    fresh = recompute(d)
    report = Report()
    check_against_results(report, d, fresh, results)

    if args.evaluate:
        fresh["eval"] = check_evaluation(report, d, fresh, results)
    else:
        report.skip("eval", "evaluation", "未加 --evaluate，跳过 1000 例复现")

    check_improvements(report, d, results)

    baseline = None if args.no_default_baseline else find_baseline(args.baseline)
    if baseline:
        check_baseline(report, d, fresh, baseline)
    else:
        print("\nbaseline: 未找到 baseline.json")
        print("  → 本轮只做自洽性回归；逐字段基线对照标记为“待人工对照”。")

    print()
    print_rows(report)
    passed, failed, skipped = report.summary()
    print("\nsummary: %d passed, %d failed, %d skipped" % (passed, failed, skipped))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
