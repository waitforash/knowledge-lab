"""S1–S4 统一入口：跑病例、隐藏证据、留出集评估，并生成自包含 HTML。

用法（在 python-lab/ 下）：
    py -3 run.py --case 156 --html report.html
    py -3 run.py --case 156 --hide E_123 --html missing.html
    py -3 run.py --case 156 --evaluate --html evaluation.html

每次运行都会重算 data / BN / DT 三个检查点，并把结果合并写入
python-lab/results.json；--evaluate 才会写入评估段（较慢）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import html
import json
import sys
from pathlib import Path

import bayes
import data as data_module
import tree as tree_module

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "ddxplus.js"
RESULTS_PATH = BASE_DIR / "results.json"

AGE_BINS_LABEL = ["<18 未成年", "18–39", "40–64", "65+"]


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value), quote=True)


def pct(p, digits=1):
    if p <= 0:
        return "0.0%"
    if p < 0.0005:
        # 后验极尖锐时（如全证据下的 BN），小数位百分比会全部退化成 <0.1%，
        # 这里改用科学计数，保留类间相对大小，避免整表看起来一模一样。
        return "%.2e" % p
    if p > 0.9995:
        return "&gt;99.9%"
    return ("%." + str(digits) + "f%%") % (p * 100)


def value_label(value):
    if value == 1:
        return "是"
    if value == 0:
        return "否"
    return str(value)


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_names_of(d):
    names = {f["k"]: f["n"] for f in d["features"]}
    names["age"] = "年龄段"
    names["sex"] = "性别"
    return names


def prior_map(model):
    return {row["value"]: row["p"] for row in model["nodes"][0]["cpt"]}


def branch_label(feature, value):
    if feature == "age":
        return str(value)
    if feature == "sex":
        return str(value)
    return value_label(value)


# --------------------------------------------------------------------------
# 模型与病例
# --------------------------------------------------------------------------
def build_models(d):
    model = bayes.estimate_network(d["train"], d["features"], d["labels"], alpha=1.0)
    stats = bayes.validate(model)
    tree = tree_module.build_tree(
        d["train"], d["dt_features"],
        max_depth=tree_module.DEFAULT_MAX_DEPTH,
        min_leaf=tree_module.DEFAULT_MIN_LEAF,
    )
    return model, stats, tree


def case_result(d, index, model, tree, hidden=()):
    """计算一个病例：BN 后验 + DT 路径。hidden 为要当作“不知道”的特征。"""
    row = d["test"][index]
    hidden = [h for h in hidden]
    unknown_keys = set(hidden)
    evidence = {k: row["x"][k] for k in d["feature_keys"] if k not in unknown_keys}
    x = {k: v for k, v in row["x"].items() if k not in unknown_keys}

    posterior, z, trace = bayes.infer(model, "Disease", evidence)
    dt = tree_module.predict(tree, x)

    peak = max([step["product_rows"] for step in trace], default=1)
    names = d["label_names"]
    return {
        "id": row["id"],
        "index": index,
        "gold": row["y"],
        "gold_name": names[row["y"]],
        "age": row["age"],
        "age_group": row["x"]["age"],
        "sex": row["x"]["sex"],
        "hidden": hidden,
        "evidence": evidence,
        "observed": len(evidence),
        "bn": {
            "z": z,
            "trace_len": len(trace),
            "peak_rows": peak,
            "posterior": [
                {"value": r["value"], "name": names[r["value"]], "p": r["p"]}
                for r in posterior
            ],
            "trace": trace,
        },
        "dt": {
            "label": dt["label"],
            "label_name": names[dt["label"]],
            "confidence": dt["confidence"],
            "fallback": dt["fallback"],
            "path": [
                {
                    "feature": step["feature"],
                    "name": feature_names_of(d).get(step["feature"], step["feature"]),
                    "value": step["value"],
                    "fallback": step["fallback"],
                }
                for step in dt["path"]
            ],
            "node": {
                "n": dt["node"]["n"],
                "label": dt["node"]["label"],
                "counts": dt["node"]["counts"],
                "depth": dt["node"]["depth"],
            },
        },
    }


def evaluate_all(d, model, tree):
    """照 studio.js 的 runEvaluation：BN、剪枝树、未剪枝树 + 混淆矩阵。"""
    labels = d["labels"]
    index_of = {label: i for i, label in enumerate(labels)}
    bn_matrix = [[0] * len(labels) for _ in labels]
    dt_matrix = [[0] * len(labels) for _ in labels]
    bn_correct = dt_correct = 0

    pool = []
    for row in d["test"]:
        evidence = {k: row["x"][k] for k in d["feature_keys"]}
        posterior, _, _ = bayes.infer(model, "Disease", evidence)
        pred_bn = posterior[0]["value"]

        pred_dt = tree_module.predict(tree, row["x"])["label"]

        if pred_bn == row["y"]:
            bn_correct += 1
        if pred_dt == row["y"]:
            dt_correct += 1
        bn_matrix[index_of[row["y"]]][index_of[pred_bn]] += 1
        dt_matrix[index_of[row["y"]]][index_of[pred_dt]] += 1

        pool.append({
            "row": row,
            "posterior": posterior,
            "pred": pred_bn,
            "gap": posterior[0]["p"] - posterior[1]["p"],
            "positive": sum(1 for k in d["feature_keys"] if row["x"][k] == 1),
        })

    unpruned = tree_module.build_tree(d["train"], d["dt_features"], max_depth=None, min_leaf=1)
    unpruned_matrix = [[0] * len(labels) for _ in labels]
    unpruned_correct = 0
    for row in d["test"]:
        pred = tree_module.predict(unpruned, row["x"])["label"]
        if pred == row["y"]:
            unpruned_correct += 1
        unpruned_matrix[index_of[row["y"]]][index_of[pred]] += 1

    total = len(d["test"])
    return {
        "total": total,
        "bn": {"accuracy": bn_correct / total, "correct": bn_correct, "matrix": bn_matrix},
        "dt": {"accuracy": dt_correct / total, "correct": dt_correct, "matrix": dt_matrix},
        "unpruned": {
            "accuracy": unpruned_correct / total,
            "correct": unpruned_correct,
            "matrix": unpruned_matrix,
            "size": tree_module.size(unpruned),
            "max_depth": None,
            "min_leaf": 1,
        },
        "pruned_size": tree_module.size(tree),
    }, pool


def teaching_cases(d, pool, tree, model):
    """复刻 selectCases：4 个典型 + 3 个非典型 + 3 个易混淆。

    仅用于报告展示；正式指标永远来自全部 1000 例。
    """
    used = set()
    chosen = []

    def take(items, tag, count):
        for item in items:
            if item["row"]["id"] in used:
                continue
            chosen.append({"item": item, "tag": tag})
            used.add(item["row"]["id"])
            count -= 1
            if count == 0:
                break

    for label in d["labels"][:4]:
        group = sorted(
            [p for p in pool if p["row"]["y"] == label],
            key=lambda p: p["gap"], reverse=True,
        )
        take(group, "典型", 1)
    take(sorted(pool, key=lambda p: p["positive"]), "非典型", 3)
    take(sorted(pool, key=lambda p: p["gap"]), "混淆", 3)

    names = d["label_names"]
    feature_names = feature_names_of(d)
    result = []
    for entry in chosen:
        item = entry["item"]
        row = item["row"]
        dt = tree_module.predict(tree, row["x"])
        result.append({
            "id": row["id"],
            "tag": entry["tag"],
            "gold": row["y"],
            "gold_name": names[row["y"]],
            "age": row["age"],
            "sex": row["x"]["sex"],
            "positive": item["positive"],
            "bn_pred": item["pred"],
            "bn_pred_name": names[item["pred"]],
            "bn_top_p": item["posterior"][0]["p"],
            "bn_posterior": [
                {"value": r["value"], "name": names[r["value"]], "p": r["p"]}
                for r in item["posterior"]
            ],
            "dt_label": dt["label"],
            "dt_label_name": names[dt["label"]],
            "dt_confidence": dt["confidence"],
            "dt_fallback": dt["fallback"],
            "dt_node_n": dt["node"]["n"],
            "dt_rule": tree_module.rule_text(
                {"if": dt["path"], "then": dt["label"]}, feature_names, names
            ),
        })
    return result


# --------------------------------------------------------------------------
# HTML 组件
# --------------------------------------------------------------------------
CSS = """
:root{
  --bg:#f5f3ee; --card:#fffdf9; --ink:#1d2430; --muted:#68717f;
  --line:#e4dfd4; --accent:#1f6f5c; --accent-soft:#e3f1ec;
  --warm:#b45309; --warm-soft:#fdf0e2; --blue:#2b5f8a; --blue-soft:#e7f0f7;
  --shadow:0 1px 2px rgba(29,36,48,.05),0 12px 30px -18px rgba(29,36,48,.35);
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{
  margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.7 "Segoe UI","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
}
.page{max-width:1080px;margin:0 auto;padding:44px 24px 90px}
.hero{border-bottom:1px solid var(--line);padding-bottom:26px;margin-bottom:30px}
.eyebrow{margin:0 0 10px;color:var(--accent);font-size:12px;font-weight:700;
  letter-spacing:.16em;text-transform:uppercase}
h1{margin:0 0 12px;font:600 34px/1.25 "Iowan Old Style",Georgia,"Songti SC",serif;
  letter-spacing:-.01em}
.lede{margin:0;color:var(--muted);max-width:74ch}
.disclaimer{margin:16px 0 0;padding:9px 13px;border-left:3px solid var(--warm);
  background:var(--warm-soft);color:#7c4a12;font-size:13px;border-radius:0 8px 8px 0}
.grid{display:grid;gap:18px}
.grid.two{grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}
.grid.three{grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}
.grid.metrics{grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;
  padding:22px 24px;box-shadow:var(--shadow)}
.card h2{margin:0 0 4px;font:600 20px/1.3 "Iowan Old Style",Georgia,"Songti SC",serif}
.card h2 + .sub{margin:0 0 18px;color:var(--muted);font-size:13px}
.card.flush{padding:0;overflow:hidden}
.card.flush h2{padding:20px 24px 0;margin:0}
.card.flush .body{padding:16px 24px 22px}
.section{margin-top:34px}
.section > h2{font:600 24px/1.3 "Iowan Old Style",Georgia,"Songti SC",serif;margin:0 0 14px}
.muted{color:var(--muted)}
.small{font-size:13px}
.mono{font-family:"Cascadia Mono","SFMono-Regular",Consolas,monospace;font-size:12.5px}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.badge{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;
  background:#f0ede6;border:1px solid var(--line);font-size:12.5px;color:#49515d}
.badge.good{background:var(--accent-soft);border-color:#bfe0d5;color:#155e4c}
.badge.warn{background:var(--warm-soft);border-color:#f0d3b3;color:#8a4a09}
.badge.blue{background:var(--blue-soft);border-color:#c8dcea;color:#24506f}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px 22px;margin:0}
.kv div{border-top:1px solid var(--line);padding-top:9px}
.kv dt{color:var(--muted);font-size:12px;letter-spacing:.02em}
.kv dd{margin:2px 0 0;font-weight:600;font-size:15px;word-break:break-word}
.bar-row{margin:0 0 14px}
.bar-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:5px}
.bar-head span{font-weight:600}
.bar-head b{font-variant-numeric:tabular-nums;font-weight:600}
.bar-head .tag{font-weight:400;color:var(--muted);font-size:12px;margin-left:6px}
.track{position:relative;height:11px;background:#ece8df;border-radius:999px;overflow:visible}
.track i{display:block;height:100%;border-radius:999px;
  background:linear-gradient(90deg,#2a8a72,#1f6f5c)}
.track i.alt{background:linear-gradient(90deg,#4c86b3,#2b5f8a)}
.track em.prior{position:absolute;top:-4px;bottom:-4px;width:2px;background:#4b5563;
  border-radius:2px;box-shadow:0 0 0 1px rgba(255,255,255,.7)}
.legend{display:flex;flex-wrap:wrap;gap:16px;align-items:center;margin-top:4px;
  color:var(--muted);font-size:12.5px}
.legend i{display:inline-block;width:22px;height:8px;border-radius:999px;
  background:linear-gradient(90deg,#2a8a72,#1f6f5c);vertical-align:middle;margin-right:6px}
.legend em{display:inline-block;width:2px;height:14px;background:#4b5563;
  vertical-align:middle;margin-right:6px}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;
  background:#efece5;color:#4b5563;border:1px solid var(--line)}
.pill.yes{background:var(--accent-soft);color:#155e4c;border-color:#bfe0d5}
.pill.no{background:#f1f0ee;color:#5d6470}
.pill.unknown{background:var(--warm-soft);color:#8a4a09;border-color:#f0d3b3}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{padding:9px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
thead th{font-size:12px;color:var(--muted);font-weight:600;background:#f8f6f1;
  border-top:1px solid var(--line)}
tbody tr:last-child td{border-bottom:none}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td.good{background:var(--accent-soft);font-weight:700;color:#155e4c}
.table-scroll{overflow-x:auto}
ol.steps{list-style:none;margin:0;padding:0;counter-reset:step}
ol.steps li{position:relative;padding:0 0 18px 46px;counter-increment:step}
ol.steps li:before{content:counter(step,decimal-leading-zero);position:absolute;left:0;top:2px;
  font:600 12px/20px "Cascadia Mono",Consolas,monospace;color:var(--accent);
  background:var(--accent-soft);border:1px solid #bfe0d5;border-radius:8px;
  width:32px;height:24px;text-align:center}
ol.steps li:after{content:"";position:absolute;left:16px;top:28px;bottom:4px;width:1px;
  background:var(--line)}
ol.steps li:last-child{padding-bottom:0}
ol.steps li:last-child:after{display:none}
ol.steps strong{display:block;margin-bottom:2px}
ol.steps p{margin:0;color:var(--muted);font-size:13.5px}
.metric{background:var(--card);border:1px solid var(--line);border-radius:16px;
  padding:18px 20px;box-shadow:var(--shadow)}
.metric b{display:block;font:600 30px/1.2 "Iowan Old Style",Georgia,serif;
  font-variant-numeric:tabular-nums;color:var(--accent)}
.metric.alt b{color:var(--blue)}
.metric.warm b{color:var(--warm)}
.metric span{display:block;color:var(--muted);font-size:12.5px;margin-top:2px}
details{margin-top:8px}
summary{cursor:pointer;color:var(--blue);font-size:13px}
summary.good{color:#155e4c;font-weight:600}
summary.bad{color:#a03a2a;font-weight:600}
details .inner{margin-top:8px;padding:10px 12px;background:#f8f6f1;border-radius:10px;
  border:1px solid var(--line)}
.note{padding:12px 15px;border-radius:12px;background:var(--blue-soft);
  border:1px solid #c8dcea;color:#24506f;font-size:13.5px}
.note.warn{background:var(--warm-soft);border-color:#f0d3b3;color:#7c4a12}
.callout{font:600 22px/1.35 "Iowan Old Style",Georgia,"Songti SC",serif;margin:0 0 4px}
.split{height:1px;background:var(--line);margin:20px 0}
.delta-pos{color:#155e4c;font-weight:600}
.delta-neg{color:#a03a2a;font-weight:600}
footer{margin-top:44px;padding-top:18px;border-top:1px solid var(--line);
  color:var(--muted);font-size:12.5px}
code{font-family:"Cascadia Mono","SFMono-Regular",Consolas,monospace;
  background:#f0ede6;padding:1px 5px;border-radius:5px;font-size:12.5px}
"""


def page_shell(title, eyebrow, h1, lede, body):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{CSS}</style>
</head>
<body>
<div class="page">
<header class="hero">
<p class="eyebrow">{esc(eyebrow)}</p>
<h1>{esc(h1)}</h1>
<p class="lede">{lede}</p>
<p class="disclaimer">本页面由本地 Python 标准库脚本生成，仅用于课程教学与方法对照，不构成任何医疗建议或临床决策依据。</p>
</header>
{body}
<footer>知识表达与推理实验 · 图搜索式诊断系统（贝叶斯网络 + 决策树） ·
数据 {esc(dataset_meta_line())} · 所有数字来自本仓库 run.py 的实测输出</footer>
</div>
</body>
</html>
"""


def dataset_meta_line():
    return "DDXPlus 教学子集 4000 / 1000 · 16 证据 + 年龄性别 · 5 类"


def bars(posterior, prior=None, alt=False, highlight=None):
    rows = []
    for row in posterior:
        width = max(0.0, min(100.0, row["p"] * 100))
        marker = ""
        extra_class = " alt" if alt else ""
        if prior is not None and row["value"] in prior:
            marker = '<em class="prior" title="训练先验 %s" style="left:%.2f%%"></em>' % (
                pct(prior[row["value"]]), prior[row["value"]] * 100)
        if highlight and row["value"] == highlight:
            extra_class += " hl"
        rows.append(
            '<div class="bar-row"><div class="bar-head"><span>%s</span><b>%s</b></div>'
            '<div class="track"><i class="%s" style="width:%.2f%%"></i>%s</div></div>'
            % (esc(row["name"]), pct(row["p"]), extra_class.strip(), width, marker)
        )
    legend = ""
    if prior is not None:
        legend = ('<div class="legend"><span><i></i>当前后验</span>'
                  '<span><em></em>训练先验（短线位置）</span></div>')
    return "".join(rows) + legend


def case_header(case, extra_badges=""):
    return f"""
<div class="card">
  <h2>病例 {esc(case['id'])}</h2>
  <p class="sub">金标准在页面中仅用于事后核对，未参与任何推理。</p>
  <dl class="kv">
    <div><dt>年龄</dt><dd>{esc(case['age'])} 岁 · {esc(case['age_group'])}</dd></div>
    <div><dt>性别</dt><dd>{esc(case['sex'])}</dd></div>
    <div><dt>已观测证据</dt><dd>{case['observed']} / 16</dd></div>
    <div><dt>测试标签</dt><dd>{esc(case['gold_name'])} <span class="muted small">({esc(case['gold'])})</span></dd></div>
  </dl>
  <div class="badges">{extra_badges}</div>
</div>"""


def evidence_table(d, case, highlight=None):
    rows = []
    for feature in d["features"]:
        key = feature["k"]
        if key in case["hidden"]:
            badge = '<span class="pill unknown">未知</span>'
        else:
            value = case["evidence"].get(key)
            badge = '<span class="pill yes">是</span>' if value == 1 else '<span class="pill no">否</span>'
        if key == highlight:
            badge = '<span class="pill unknown">未知（本轮隐藏）</span>'
        rows.append(
            "<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
            % (esc(feature["n"]), esc(key),
               "症状" if feature["type"] == "symptom" else "风险因素", badge)
        )
    return ('<div class="table-scroll"><table><thead><tr><th>特征</th><th>编码</th>'
            '<th>类型</th><th>本病例取值</th></tr></thead><tbody>%s</tbody></table></div>'
            % "".join(rows))


def dt_steps(case):
    steps = []
    for step in case["dt"]["path"]:
        shown = branch_label(step["feature"], step["value"])
        if step["fallback"]:
            steps.append(
                '<li><strong>%s = %s</strong><p>该取值在训练集中没有对应分支，'
                '停止下降，回退到当前节点的多数类。</p></li>'
                % (esc(step["name"]), esc(shown))
            )
        else:
            steps.append(
                '<li><strong>%s = %s</strong><p>沿该分支进入下一层。</p></li>'
                % (esc(step["name"]), esc(shown))
            )
    if not case["dt"]["path"]:
        steps.append('<li><strong>根节点即叶节点</strong><p>无需判定。</p></li>')
    steps.append(
        '<li><strong>结论：%s</strong><p>当前节点覆盖 %d 条训练样本，'
        '叶内多数类比例 %s%s。</p></li>'
        % (esc(case["dt"]["label_name"]), case["dt"]["node"]["n"],
           pct(case["dt"]["confidence"]),
           "，已发生回退" if case["dt"]["fallback"] else "")
    )
    return '<ol class="steps">%s</ol>' % "".join(steps)


def rules_table(tree, d):
    feature_names = feature_names_of(d)
    names = d["label_names"]
    rows = []
    for rule in tree_module.rules(tree):
        rows.append(
            "<tr><td>%s</td><td class=\"num\">%d</td><td class=\"num\">%s</td>"
            "<td class=\"mono\">%s</td></tr>"
            % (esc(tree_module.rule_text(rule, feature_names, names)),
               rule["n"], pct(rule["confidence"]),
               esc(json.dumps(rule["distribution"], ensure_ascii=False)))
        )
    return ('<div class="table-scroll"><table><thead><tr><th>IF–THEN 规则</th>'
            '<th class="num">覆盖训练样本</th><th class="num">叶内多数类比例</th>'
            '<th>类别分布</th></tr></thead><tbody>%s</tbody></table></div>'
            % "".join(rows))


# --------------------------------------------------------------------------
# 三份报告
# --------------------------------------------------------------------------
def render_report(d, model, model_stats, tree, case):
    prior = prior_map(model)
    posteriors = case["bn"]["posterior"]

    stats_cards = f"""
<div class="grid metrics">
  <div class="metric"><b>{case['bn']['z']:.4f}</b><span>证据联合概率 z</span></div>
  <div class="metric alt"><b>{case['bn']['trace_len']}</b><span>待消元变量 / 轨迹条数</span></div>
  <div class="metric"><b>{len(model['nodes'])}</b><span>BN 节点（1 + 16）</span></div>
  <div class="metric warm"><b>{tree_module.size(tree)['nodes']}</b><span>决策树节点 · {tree_module.size(tree)['leaves']} 叶</span></div>
</div>"""

    trace_note = (
        "16 项证据全部观测后，只剩下查询变量 Disease，没有隐藏变量需要消元，"
        "因此轨迹长度为 0；z 由 5 个先验分别乘入 16 个似然后求和得到。"
        if case["bn"]["trace_len"] == 0 else
        "存在未观测特征，变量消元按顺序把它们从因子中求和消去；轨迹共 %d 条。"
        % case["bn"]["trace_len"]
    )

    body = f"""
<div class="grid two">
  {case_header(case, '<span class="badge blue">完整证据 · 16/16</span>'
                     '<span class="badge">BN 不使用年龄 / 性别</span>')}
  <div class="card">
    <h2>本次推理的读法</h2>
    <p class="sub">先验来自训练频数；后验是证据约束后的条件概率。</p>
    <p>贝叶斯网络回答“在这些症状下，各类疾病的概率分别是多少”，
    它给出整条分布而不是一条路径；决策树回答“按哪几个判定条件能走到哪个类别”，
    给出的是节点里的训练样本频率。两者假设不同，Top-1 不必一致。</p>
    <p class="note">{esc(trace_note)}</p>
  </div>
</div>

<div class="section">
  <h2>疾病后验分布</h2>
  <div class="grid two">
    <div class="card">
      <h2>后验 vs 先验</h2>
      <p class="sub">彩条 = 当前后验；黑色短线 = 训练集先验。</p>
      {bars(posteriors, prior=prior)}
      <p class="small muted">条形为线性刻度：Top-1 后验超过 99.9% 时，其余分支的条宽已无法显示，
      它们的具体量级见右侧 Top-3 表（小数用科学计数法）。</p>
    </div>
    <div class="card">
      <h2>Top-3 与先验位移</h2>
      <p class="sub">后验排序第一不等于确诊，只表示模型下的相对可能性。</p>
      <div class="table-scroll"><table><thead><tr><th>排名</th><th>疾病</th>
      <th class="num">后验</th><th class="num">先验</th><th class="num">位移</th></tr></thead><tbody>
      {"".join(
        '<tr><td>%d</td><td>%s</td><td class="num">%s</td><td class="num">%s</td>'
        '<td class="num %s">%+.1f pp</td></tr>'
        % (i + 1, esc(row["name"]), pct(row["p"]), pct(prior[row["value"]]),
           "delta-pos" if row["p"] >= prior[row["value"]] else "delta-neg",
           (row["p"] - prior[row["value"]]) * 100)
        for i, row in enumerate(posteriors[:3])
      )}
      </tbody></table></div>
      <div class="split"></div>
      <p class="small muted">全部 5 类的排序见左侧条形图；数值同时写入
      <code>results.json</code> 的 <code>case.bn.posterior</code>。</p>
    </div>
  </div>
</div>

<div class="section">
  <h2>决策树判定路径</h2>
  <div class="grid two">
    <div class="card">
      <h2>沿规则走到结论</h2>
      <p class="sub">参数：max_depth=4，min_leaf=8；年龄、性别参与建树。</p>
      {dt_steps(case)}
    </div>
    <div class="card">
      <h2>当前节点分布</h2>
      <p class="sub">节点覆盖 {case['dt']['node']['n']} 条训练样本，深度 {case['dt']['node']['depth']}。</p>
      {bars([{"value": k, "name": d["label_names"][k], "p": v / case["dt"]["node"]["n"]}
             for k, v in sorted(case['dt']['node']['counts'].items(),
                                 key=lambda kv: -kv[1])])}
      <p class="small muted" style="margin-top:12px">这里的百分比是叶内样本频率，
      不是概率模型的置信度。</p>
    </div>
  </div>
</div>

<div class="section">
  <h2>模型与证据</h2>
  {stats_cards}
  <div class="grid two" style="margin-top:18px">
    <div class="card">
      <h2>本病例的 16 项证据</h2>
      <p class="sub">位掩码解码结果；BN 只接收这 16 项，不读年龄与性别。</p>
      {evidence_table(d, case)}
    </div>
    <div class="card">
      <h2>BN 结构摘要</h2>
      <p class="sub">星形结构：Disease → 16 个条件独立的证据节点。</p>
      <dl class="kv">
        <div><dt>平滑系数 α</dt><dd>{model['alpha']:.1f}</dd></div>
        <div><dt>训练样本</dt><dd>{model['training_rows']}</dd></div>
        <div><dt>CPT 父值组合</dt><dd>{model_stats['rows']}</dd></div>
        <div><dt>归一化最大偏差</dt><dd>{model_stats['max_deviation']:.2e}</dd></div>
      </dl>
      <div class="split"></div>
      <p class="small muted">17 个因子先按证据筛行，再相乘；因为所有证据都已观测，
      没有求和消元步骤（消元轨迹长度为 0）。先验、CPT 行数与归一化校验见上方
      「BN 结构摘要」，变量消元的完整过程在隐藏证据（<code>--hide</code>）场景里才会出现。</p>
    </div>
  </div>
</div>

<div class="section">
  <h2>IF–THEN 规则表</h2>
  <div class="card flush">
    <h2>从剪枝树提取的 {len(tree_module.rules(tree))} 条规则</h2>
    <p class="sub" style="padding:0 24px">每条规则对应一个叶节点；覆盖样本数与叶内比例均来自训练集。</p>
    <div class="body">{rules_table(tree, d)}</div>
  </div>
</div>
"""
    return page_shell(
        "病例 test-156 · 完整证据诊断报告",
        "REPORT / FULL EVIDENCE",
        "一次完整证据下的双模型诊断",
        "同一份 16 项证据，分别交给贝叶斯网络做后验更新、交给决策树走判定路径；"
        "所有数值由本地 Python 标准库实现算出。",
        body,
    )


def render_missing(d, model, tree, full_case, missing_case):
    prior = prior_map(model)
    before = {row["value"]: row["p"] for row in full_case["bn"]["posterior"]}
    after_rows = missing_case["bn"]["posterior"]

    delta_rows = []
    for row in after_rows:
        old = before[row["value"]]
        delta = row["p"] - old
        # 全证据下后验已接近 0/1，pp 差值会全部显示成 ±0.0；
        # 因此再给一列“倍数”，让微小的相对变化也能被看见。
        if abs(delta) < 5e-5:
            delta_text = "≈0 pp（%.1e）" % delta
        else:
            delta_text = "%+.2f pp" % (delta * 100)
        if old > 0:
            ratio = row["p"] / old
            ratio_text = "×%.2f" % ratio
            ratio_cls = "delta-pos" if ratio > 1.005 else ("delta-neg" if ratio < 0.995 else "")
        else:
            ratio_text, ratio_cls = "—", ""
        delta_rows.append(
            '<tr><td>%s</td><td class="num">%s</td><td class="num">%s</td>'
            '<td class="num %s">%s</td><td class="num %s">%s</td></tr>'
            % (esc(row["name"]), pct(old), pct(row["p"]),
               "delta-pos" if delta >= 0 else "delta-neg", delta_text,
               ratio_cls, ratio_text)
        )

    fallback_badges = (
        '<span class="badge warn">E_123（COPD 史）设为未知</span>'
        '<span class="badge %s">决策树 %s</span>'
        % ("warn" if missing_case["dt"]["fallback"] else "good",
           "已回退" if missing_case["dt"]["fallback"] else "未回退")
    )

    body = f"""
<div class="grid two">
  {case_header(missing_case, fallback_badges)}
  <div class="card">
    <h2>同一个“不知道”，两种处理</h2>
    <p class="sub">把 E_123 从证据字典里删掉，而不是填成 0。</p>
    <p><strong>贝叶斯网络：</strong>把 E_123 当作隐藏变量，在因子中求和消去
    （sum out），得到的是对两种取值加权后的分布，不确定性被保留。</p>
    <p><strong>决策树：</strong>没有“求和”这一步，只能停在当前节点，
    用该节点的多数类作为结论，并明确记录一次 fallback。</p>
    <p class="note warn">未知 ≠ 阴性。把未知填成 0 会引入一个并未观测到的证据，
    这是两种实现都必须避免的偷懒做法。</p>
  </div>
</div>

<div class="section">
  <h2>贝叶斯后验：隐藏前后</h2>
  <div class="grid two">
    <div class="card">
      <h2>隐藏 E_123 之后</h2>
      <p class="sub">15/16 项证据；z = {missing_case['bn']['z']:.4f}，
      消元轨迹 {missing_case['bn']['trace_len']} 条。</p>
      {bars(after_rows, prior=prior)}
    </div>
    <div class="card">
      <h2>逐类变化</h2>
      <p class="sub">相对完整证据（16/16）的后验差值，“倍数” = 隐藏后 / 隐藏前。</p>
      <div class="table-scroll"><table><thead><tr><th>疾病</th>
      <th class="num">完整证据</th><th class="num">隐藏 E_123</th>
      <th class="num">变化</th><th class="num">倍数</th></tr></thead><tbody>
      {"".join(delta_rows)}
      </tbody></table></div>
      <p class="small muted" style="margin-top:12px">Top-1 的百分点变化几乎为 0，
      但支气管炎、肺炎的后验放大了数倍：其余 15 项证据已把结论钉死，
      E_123 的边际信息有限。这并不说明该特征不重要——它正是决策树的根节点，
      在只有一两条证据时影响很大。</p>
    </div>
  </div>
</div>

<div class="section">
  <h2>决策树：回退发生在哪里</h2>
  <div class="grid two">
    <div class="card">
      <h2>判定过程</h2>
      <p class="sub">{'在第一个条件就遇到未知值。' if missing_case['dt']['fallback'] else '路径未遇到未知值。'}</p>
      {dt_steps(missing_case)}
    </div>
    <div class="card">
      <h2>回退节点的依据</h2>
      <p class="sub">节点覆盖 {missing_case['dt']['node']['n']} 条训练样本。</p>
      {bars([{"value": k, "name": d["label_names"][k], "p": v / missing_case["dt"]["node"]["n"]}
             for k, v in sorted(missing_case['dt']['node']['counts'].items(),
                                 key=lambda kv: -kv[1])])}
      <p class="small muted" style="margin-top:12px">这些是训练样本频率；
      回退结论的“置信度”只描述该节点纯度，不描述医学确定性。</p>
    </div>
  </div>
</div>

<div class="section">
  <h2>证据状态</h2>
  <div class="card">
    <h2>E_123 已从证据中移除</h2>
    <p class="sub">其余 15 项保持原值；移除而不是置 0 是刻意的。</p>
    {evidence_table(d, missing_case, highlight="E_123")}
  </div>
</div>

<div class="section">
  <h2>这对评估意味着什么</h2>
  <div class="card">
    <p>留出集评估用的是完整 0/1 证据（16/16），所以 <code>evaluation.html</code>
    里的准确率不包含“未知值”情形。缺值处理是单独的鲁棒性议题：
    要量化它，需要人为遮蔽证据并统计两种模型的表现，这属于后续 S5 的扩展实验，
    本轮不把缺失场景的数字混进主评估表。</p>
  </div>
</div>
"""
    return page_shell(
        "病例 test-156 · 隐藏 E_123 的缺值对照",
        "REPORT / MISSING VALUE",
        "当 COPD 史未知：概率求和与路径回退",
        "同一病例、同一份特征，只把 E_123 从“否”改成“未知”，"
        "观察贝叶斯网络与决策树各自如何处理不确定性。",
        body,
    )


def confusion_table(matrix, labels, names):
    head = "".join("<th class=\"num\">%s</th>" % esc(names[y]) for y in labels)
    rows = []
    for i, gold in enumerate(labels):
        cells = []
        for j, pred in enumerate(labels):
            cls = ' class="num good"' if i == j else ' class="num"'
            cells.append("<td%s>%d</td>" % (cls, matrix[i][j]))
        rows.append("<tr><th>%s</th>%s</tr>" % (esc(names[gold]), "".join(cells)))
    return ('<div class="table-scroll"><table><thead><tr><th>真实 \\ 预测</th>%s</tr></thead>'
            '<tbody>%s</tbody></table></div>' % (head, "".join(rows)))


def teaching_case_rows(entries):
    rows = []
    for entry in entries:
        post = "".join(
            '<div>%s %s</div>' % (esc(r["name"]), pct(r["p"]))
            for r in entry["bn_posterior"]
        )
        bn_cls = "good" if entry["bn_pred"] == entry["gold"] else "bad"
        dt_cls = "good" if entry["dt_label"] == entry["gold"] else "bad"
        rows.append(
            '<tr><td>%s<br><span class="small muted">%s · %d 项阳性</span></td>'
            '<td>%s</td><td>%s</td>'
            '<td><details><summary class="%s">%s %s</summary>'
            '<div class="inner">%s</div></details></td>'
            '<td><details><summary class="%s">%s%s</summary>'
            '<div class="inner">%s<br>叶内比例 %s · n=%d</div></details></td></tr>'
            % (
                esc(entry["id"]), esc(entry["tag"]), entry["positive"],
                esc(entry["gold_name"]),
                '<span class="%s">%s</span>' % (
                    "good" if entry["bn_pred"] == entry["gold"] else "bad",
                    esc(entry["bn_pred_name"])),
                bn_cls, esc(entry["bn_pred_name"]), pct(entry["bn_top_p"]), post,
                dt_cls, esc(entry["dt_label_name"]),
                " · 回退" if entry["dt_fallback"] else "",
                esc(entry["dt_rule"]), pct(entry["dt_confidence"]), entry["dt_node_n"],
            )
        )
    return "".join(rows)


def render_evaluation(d, model, tree, evaluation, cases):
    names = d["label_names"]
    labels = d["labels"]
    bn = evaluation["bn"]
    dt = evaluation["dt"]
    unpruned = evaluation["unpruned"]
    pruned_size = evaluation["pruned_size"]

    case_rows = teaching_case_rows(cases)

    body = f"""
<div class="grid metrics">
  <div class="metric"><b>{pct(bn['accuracy'])}</b><span>贝叶斯网络 Top-1 · {bn['correct']}/{evaluation['total']}</span></div>
  <div class="metric alt"><b>{pct(dt['accuracy'])}</b><span>剪枝树（depth=4, leaf=8）· {dt['correct']}/{evaluation['total']}</span></div>
  <div class="metric warm"><b>{pct(unpruned['accuracy'])}</b><span>未剪枝树 · {unpruned['size']['nodes']} 节点</span></div>
  <div class="metric"><b>{pruned_size['nodes']}</b><span>当前剪枝树节点 · {pruned_size['leaves']} 叶 · 深度 {pruned_size['depth']}</span></div>
</div>

<div class="section">
  <h2>评估口径</h2>
  <div class="card">
    <p>训练集 {len(d['train'])} 例建模型，留出测试集 {evaluation['total']} 例只用于汇报。
    BN 使用 16 个证据特征；两棵决策树使用 18 个特征（含年龄分箱、性别）。
    未剪枝树仅把 <code>max_depth</code> 设为 <code>None</code>、
    <code>min_leaf</code> 设为 1，仍保留纯度与零增益停止条件，作为“不预剪枝”的对照。</p>
    <div class="legend" style="margin-top:10px">
      <span class="badge">α = {model['alpha']:.1f}</span>
      <span class="badge">DT max_depth = 4</span>
      <span class="badge">DT min_leaf = 8</span>
      <span class="badge">测试集不参与调参</span>
    </div>
  </div>
</div>

<div class="section">
  <h2>混淆矩阵</h2>
  <div class="grid two">
    <div class="card">
      <h2>贝叶斯网络</h2>
      <p class="sub">行为真实类别，列为预测类别；对角线为正确。</p>
      {confusion_table(bn['matrix'], labels, names)}
    </div>
    <div class="card">
      <h2>剪枝决策树</h2>
      <p class="sub">同一测试集、同一批真实标签。</p>
      {confusion_table(dt['matrix'], labels, names)}
    </div>
  </div>
</div>

<div class="section">
  <h2>教学病例对照表</h2>
  <div class="card flush">
    <h2>10 个病例：4 典型 + 3 非典型 + 3 易混淆</h2>
    <p class="sub" style="padding:0 24px">挑选规则与教程一致，但正式指标只来自上面 1000 例；
    本表用于解释两种模型的差异，不能当作准确率。</p>
    <div class="body table-scroll">
      <table><thead><tr><th>病例 / 类型</th><th>金标准</th><th>贝叶斯 Top-1</th>
      <th>后验排序（展开）</th><th>决策树与规则（展开）</th></tr></thead>
      <tbody>{"".join(case_rows)}</tbody></table>
    </div>
  </div>
</div>

<div class="section">
  <h2>第一眼的差异</h2>
  <div class="grid two">
    <div class="card">
      <h2>剪枝 vs 未剪枝</h2>
      <p>剪枝树把节点数从 {unpruned['size']['nodes']} 压到 {pruned_size['nodes']}，
      准确率从 {pct(unpruned['accuracy'])} 变为 {pct(dt['accuracy'])}。
      这组差值就是“预剪枝是否划算”的直接证据：节点更少、规则更短，
      但可能牺牲一部分拟合能力。</p>
      <p class="small muted">树深上限 4、叶最少 8 例是课程指定参数，不是在本测试集上调出来的；
      若要用测试集选参，必须再划验证集。</p>
    </div>
    <div class="card">
      <h2>BN vs DT</h2>
      <p>BN 假设 16 个证据在给定疾病后条件独立，参数少、概率可解释；
      决策树自动挑特征、给规则，但只输出叶内频率，且对未知值只能回退。</p>
      <p>两者准确率不必相同，也不该用其中一个去“证明”另一个错；
      它们回答的是不同问题。</p>
    </div>
  </div>
</div>
"""
    return page_shell(
        "留出集评估 · 1000 例",
        "EVALUATION / HELD-OUT TEST",
        "1000 例留出集：三种模型的对照",
        "贝叶斯网络 Top-1、剪枝决策树、未剪枝决策树——同一训练集、同一测试集，"
        "只改变模型假设或剪枝强度。",
        body,
    )


# --------------------------------------------------------------------------
# 结果组装
# --------------------------------------------------------------------------
def load_existing_results(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def shape_assertions(d):
    """S1 检查点的显式记录：每项都写 actual / expected，便于逐条比对。"""
    actual = [len(d["train"]), len(d["test"]), len(d["features"]), len(d["labels"])]
    checks = []
    for name, got, want in zip(("train", "test", "features", "labels"), actual,
                               list(data_module.EXPECTED_SHAPE)):
        checks.append({"name": name, "actual": got, "expected": want, "passed": got == want})
    checks.append({"name": "dt_features", "actual": len(d["dt_features"]),
                   "expected": 18, "passed": len(d["dt_features"]) == 18})
    return {
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
        "note": "位掩码方向 (mask >> j) & 1（j = features 下标）；"
                "年龄四段 <18 / 18–39 / 40–64 / 65+；BN 只用 16 证据，DT 用 18 特征。",
    }


def fallback_case(d, model, tree, full_case):
    """把树的根特征当作未知，记录 DT 的回退位置与 BN 的对应变化。

    与 --hide 无关，每次运行都写，保证 results.json 里始终有可对照的缺失值样本。
    """
    root_feature = tree["feature"]
    case = case_result(d, 156, model, tree, hidden=[root_feature])
    path = case["dt"]["path"]
    fallback_depth = next((i for i, step in enumerate(path) if step["fallback"]), None)
    return {
        "hidden": [root_feature],
        "hidden_name": feature_names_of(d).get(root_feature, root_feature),
        "fallback": case["dt"]["fallback"],
        "fallback_depth": fallback_depth,
        "dt_label": case["dt"]["label"],
        "dt_label_name": case["dt"]["label_name"],
        "dt_confidence": case["dt"]["confidence"],
        "dt_node": case["dt"]["node"],
        "dt_path": path,
        "bn_top1_before": full_case["bn"]["posterior"][0],
        "bn_top1_after": case["bn"]["posterior"][0],
        "bn_trace_len_after": case["bn"]["trace_len"],
        "note": "根特征未知时 DT 无分支可走，直接回退到根节点多数类；"
                "BN 则对该变量求和消元，后验几乎不变。",
    }


def dataset_section(d):
    return {
        "file": "data/ddxplus.js",
        "md5": md5_of(DATA_PATH),
        "bytes": DATA_PATH.stat().st_size,
        "shape": [len(d["train"]), len(d["test"]), len(d["features"]), len(d["labels"])],
        "shape_expected": list(data_module.EXPECTED_SHAPE),
        "shape_ok": (len(d["train"]), len(d["test"]), len(d["features"]), len(d["labels"]))
                    == data_module.EXPECTED_SHAPE,
        "labels": d["labels"],
        "label_names": d["label_names"],
        "feature_keys": d["feature_keys"],
        "dt_features": d["dt_features"],
        "age_bins": AGE_BINS_LABEL,
        "test156": data_module.describe_case(d, 156),
    }


def bayes_section(model, stats, label_names):
    checkpoint_evidence = {"E_201": 1, "E_123": 0}
    posterior, z, trace = bayes.infer(model, "Disease", checkpoint_evidence)
    return {
        "node_count": len(model["nodes"]),
        "node_count_expected": bayes.BN_NODE_COUNT,
        "validate_ok": True,
        "cpt_parent_assignments": stats["rows"],
        "cpt_max_deviation": stats["max_deviation"],
        "checkpoint": {
            "evidence": checkpoint_evidence,
            "posterior_sum": sum(row["p"] for row in posterior),
            "posterior": [
                {"value": row["value"], "name": label_names[row["value"]], "p": row["p"]}
                for row in posterior
            ],
            "top3": [
                {"value": row["value"], "p": row["p"]} for row in posterior[:3]
            ],
            "z": z,
            "trace_len": len(trace),
            "peak_rows": max([step["product_rows"] for step in trace], default=1),
        },
    }


def tree_section(d, tree):
    case = tree_module.predict(tree, d["test"][156]["x"])
    return {
        "parameters": {
            "max_depth": tree_module.DEFAULT_MAX_DEPTH,
            "min_leaf": tree_module.DEFAULT_MIN_LEAF,
            "features": len(d["dt_features"]),
        },
        "root": {"feature": tree["feature"], "gain": tree["gain"], "n": tree["n"]},
        "size": tree_module.size(tree),
        "rule_count": len(tree_module.rules(tree)),
        "case156": {
            "label": case["label"],
            "label_name": d["label_names"][case["label"]],
            "confidence": case["confidence"],
            "fallback": case["fallback"],
            "path": case["path"],
            "node_n": case["node"]["n"],
            "node_counts": case["node"]["counts"],
        },
    }


def summarize_case(d, case):
    return {
        "id": case["id"],
        "index": case["index"],
        "gold": case["gold"],
        "gold_name": case["gold_name"],
        "age": case["age"],
        "age_group": case["age_group"],
        "sex": case["sex"],
        "hidden": case["hidden"],
        "observed": case["observed"],
        "evidence": case["evidence"],
        "bn": {
            "z": case["bn"]["z"],
            "trace_len": case["bn"]["trace_len"],
            "peak_rows": case["bn"]["peak_rows"],
            "posterior": case["bn"]["posterior"],
            "top3": case["bn"]["posterior"][:3],
        },
        "dt": {
            "label": case["dt"]["label"],
            "label_name": case["dt"]["label_name"],
            "confidence": case["dt"]["confidence"],
            "fallback": case["dt"]["fallback"],
            "path": case["dt"]["path"],
            "node": case["dt"]["node"],
        },
    }


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="知识表达实验：BN + DT 诊断系统")
    parser.add_argument("--case", type=int, default=156, help="测试集下标，默认 156")
    parser.add_argument("--hide", nargs="+", default=[], metavar="FEATURE",
                        help="把指定证据特征当作未知，例如 --hide E_123")
    parser.add_argument("--evaluate", action="store_true", help="跑 1000 例留出集评估")
    parser.add_argument("--html", type=str, default=None, help="输出 HTML 路径")
    parser.add_argument("--results", type=str, default=str(RESULTS_PATH),
                        help="results.json 路径（默认 python-lab/results.json）")
    args = parser.parse_args(argv)

    d = data_module.load_dataset(DATA_PATH)
    model, stats, tree = build_models(d)

    missing = [key for key in args.hide if key not in d["feature_keys"]]
    if missing:
        raise SystemExit("--hide 里有未知特征：%s" % ", ".join(missing))

    if not 0 <= args.case < len(d["test"]):
        raise SystemExit("--case 越界：测试集只有 %d 例" % len(d["test"]))

    full_case = case_result(d, args.case, model, tree)
    target_case = case_result(d, args.case, model, tree, hidden=args.hide) if args.hide else full_case

    results_path = Path(args.results)
    results = load_existing_results(results_path)
    results.setdefault("runs", [])

    results["generated_at"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    results["python"] = sys.version.split()[0]
    results["parameters"] = {
        "bn_alpha": 1.0,
        "bn_features": 16,
        "dt_max_depth": tree_module.DEFAULT_MAX_DEPTH,
        "dt_min_leaf": tree_module.DEFAULT_MIN_LEAF,
        "dt_features": 18,
        "age_bins": AGE_BINS_LABEL,
        "note": "core.js 的 buildTree 默认 minLeaf=4；本项目按课程要求固定 min_leaf=8。",
    }
    results["dataset"] = dataset_section(d)
    results["shape_assertions"] = shape_assertions(d)
    results["bayes"] = bayes_section(model, stats, d["label_names"])
    results["tree"] = tree_section(d, tree)
    results["case"] = summarize_case(d, full_case)
    results["fallback_case"] = fallback_case(d, model, tree, full_case)

    if args.hide:
        results["missing"] = {
            "hidden": args.hide,
            "before": {
                "z": full_case["bn"]["z"],
                "posterior": full_case["bn"]["posterior"],
                "dt_fallback": full_case["dt"]["fallback"],
            },
            "after": summarize_case(d, target_case),
        }

    if args.evaluate:
        evaluation, pool = evaluate_all(d, model, tree)
        results["evaluation"] = {
            "total": evaluation["total"],
            "bn": {k: evaluation["bn"][k] for k in ("accuracy", "correct", "matrix")},
            "dt": {k: evaluation["dt"][k] for k in ("accuracy", "correct", "matrix")},
            "unpruned": evaluation["unpruned"],
            "pruned_size": evaluation["pruned_size"],
            "labels": d["labels"],
        }
        results["teaching_cases"] = teaching_cases(d, pool, tree, model)

    results["runs"].append({
        "at": results["generated_at"],
        "case": args.case,
        "hide": args.hide,
        "evaluate": args.evaluate,
        "html": args.html,
    })

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")

    if args.html:
        if args.evaluate:
            document = render_evaluation(d, model, tree, evaluation, results.get("teaching_cases", []))
        elif args.hide:
            document = render_missing(d, model, tree, full_case, target_case)
        else:
            document = render_report(d, model, stats, tree, target_case)
        out_path = Path(args.html)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(document, encoding="utf-8")
        print("HTML -> %s (%d bytes)" % (out_path.resolve(), len(document.encode("utf-8"))))

    # 控制台摘要（不含任何编造数字，全部来自本轮计算）
    print("dataset shape:", results["dataset"]["shape"], "ok =", results["dataset"]["shape_ok"])
    print("BN nodes:", len(model["nodes"]), "| CPT rows:", stats["rows"],
          "| max dev:", stats["max_deviation"])
    cp = results["bayes"]["checkpoint"]
    print("BN checkpoint z =", cp["z"], "| trace =", cp["trace_len"])
    print("  top3:", ", ".join("%s %.4f" % (r["value"], r["p"]) for r in cp["top3"]))
    print("DT root:", tree["feature"], "gain =", tree["gain"], "| size:", results["tree"]["size"])
    print("case %s: gold=%s | BN top=%s %.4f | DT=%s fallback=%s"
          % (target_case["id"], target_case["gold"],
             target_case["bn"]["posterior"][0]["value"], target_case["bn"]["posterior"][0]["p"],
             target_case["dt"]["label"], target_case["dt"]["fallback"]))
    fb = results["fallback_case"]
    print("fallback case: hide %s -> DT=%s depth=%s | BN top1 %s %.6f (before %.6f)"
          % (fb["hidden"][0], fb["dt_label"], fb["fallback_depth"],
             fb["bn_top1_after"]["value"], fb["bn_top1_after"]["p"],
             fb["bn_top1_before"]["p"]))
    if args.evaluate:
        print("eval BN acc = %.4f | pruned DT acc = %.4f | unpruned acc = %.4f (%d nodes)"
              % (results["evaluation"]["bn"]["accuracy"],
                 results["evaluation"]["dt"]["accuracy"],
                 results["evaluation"]["unpruned"]["accuracy"],
                 results["evaluation"]["unpruned"]["size"]["nodes"]))
    print("results ->", results_path.resolve())


if __name__ == "__main__":
    main()
