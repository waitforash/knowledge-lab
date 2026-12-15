"""教程 S2 逐节检查点（适配本工程的字典式数据 API）。

教程示例使用 pandas 风格的 ``train, test, features, labels = load_dataset()``；
本工程在保持同一数据契约的前提下，使用 ``load_dataset() -> dict``。
这里不改模块，只把检查语句映射到本工程的 API，并验证相同的数学性质。
运行：
    py -3 -B python-lab/check_step.py --step 1
    ...
    py -3 -B python-lab/check_step.py --all
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bayes
import data as data_mod
import tree as tree_mod


def step1():
    d = data_mod.load_dataset()
    shape = (len(d["train"]), len(d["test"]), len(d["features"]), len(d["labels"]))
    assert shape == (4000, 1000, 16, 5), shape
    print("STEP1 PASS shape=", shape)
    print("test[156]=", d["test"][156]["id"], d["test"][156]["y"], d["test"][156]["x"])


def step2():
    d = data_mod.load_dataset()
    model = bayes.estimate_network(d["train"], d["features"], d["labels"])
    assert len(model["nodes"]) == 17
    stats = bayes.validate(model)
    assert stats["max_deviation"] < 1e-12
    node = next(n for n in model["nodes"] if n["id"] == "E_123")
    probe = [r for r in node["cpt"] if r["when"] == {"Disease": "pneu"}]
    total = sum(r["p"] for r in probe)
    assert abs(total - 1.0) < 1e-12
    print("STEP2 PASS nodes=17 rows=%d max_dev=%g E_123|pneu_sum=%.15f" % (
        stats["rows"], stats["max_deviation"], total))


def step3():
    d = data_mod.load_dataset()
    model = bayes.estimate_network(d["train"], d["features"], d["labels"])
    posterior, z, trace = bayes.infer(model, "Disease", {"E_201": 1, "E_123": 0})
    assert abs(sum(r["p"] for r in posterior) - 1.0) < 1e-12
    assert len(trace) == 14, len(trace)
    print("STEP3 PASS posterior_sum=%.15f z=%.15g trace_len=%d top=%s %.6f" % (
        sum(r["p"] for r in posterior), z, len(trace), posterior[0]["value"], posterior[0]["p"]))
    print("trace[0]=", trace[0])


def step4():
    d = data_mod.load_dataset()
    train = d["train"]
    assert tree_mod.entropy([train[0]]) == 0
    root = tree_mod.build_tree(train, d["dt_features"], max_depth=4, min_leaf=8)
    print("STEP4 PASS entropy(single)=0 root_feature=%s gain=%.15f" % (
        root["feature"], root["gain"]))
    assert root["feature"] == "E_123"
    assert abs(root["gain"] - 0.5770012989308757) < 1e-12


def step5():
    d = data_mod.load_dataset()
    train, test = d["train"], d["test"]
    root = tree_mod.build_tree(train, d["dt_features"], max_depth=4, min_leaf=8)
    assert sum(r["n"] for r in tree_mod.rules(root)) == len(train)
    assert tree_mod.predict(root, {})["fallback"] is True
    pred = tree_mod.predict(root, test[156]["x"])
    size = tree_mod.size(root)
    assert (size["nodes"], size["leaves"], size["depth"]) == (17, 9, 4), size
    assert pred["label"] == "urti", pred
    print("STEP5 PASS rules_cover=4000 root_fallback=%s test156=%s/%s size=%s" % (
        tree_mod.predict(root, {})["fallback"], pred["label"],
        d["label_names"][pred["label"]], size))


STEPS = {1: step1, 2: step2, 3: step3, 4: step4, 5: step5}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, choices=sorted(STEPS))
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.all or args.step is None:
        for n in sorted(STEPS):
            STEPS[n]()
    else:
        STEPS[args.step]()


if __name__ == "__main__":
    main()
