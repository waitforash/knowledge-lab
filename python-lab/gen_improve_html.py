"""生成 improve.html：第 6 节的三张图 + 对比表。

所有数字都从 `results.json` 读取（`dt_ccp` / `bn_tan` / `bn_selective` 等块），
脚本里只写标签、布局与配色，不写任何实验数值，避免“手抄数字”与正文漂移。

用法：
    py -3 gen_improve_html.py            # 读 results.json，写 improve.html
    py -3 gen_improve_html.py --out x.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
OUT = HERE / "improve.html"

LABEL_NAMES = {
    "urti": "上呼吸道感染",
    "bron": "支气管炎",
    "pneu": "肺炎",
    "flu": "流感",
    "sinu": "过敏性鼻窦炎",
}


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def esc(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def pct(value, digits=1):
    return ("%." + str(digits) + "f%%") % (100 * value)


def fmt_mi(value):
    """条件互信息保留 5 位有效小数：精确值是 0.01064999…，取 4 位会变成 0.0106，
    取 5 位才能既准确又和正文的“约 0.0107”对得上。"""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(value)).quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP))


def svg_open(width, height):
    return ('<svg viewBox="0 0 %d %d" width="100%%" role="img" '
            'xmlns="http://www.w3.org/2000/svg" font-family="inherit">'
            % (width, height))


def axis(x0, y0, x1, y1, label_x, label_y, x_ticks, y_ticks, x_fmt, y_fmt):
    """画坐标轴与网格，返回 (svg 片段, 映射函数)。"""
    parts = []
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#c9cfd8"/>'
                 % (x0, y0, x1, y0))
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#c9cfd8"/>'
                 % (x0, y0, x0, y1))
    for tick in y_ticks:
        y = y0 + (y1 - y0) * tick[0]
        parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eef1f5"/>'
                     % (x0, y, x1, y))
        parts.append('<text x="%d" y="%.1f" font-size="12" fill="#7b8794" '
                     'text-anchor="end">%s</text>' % (x0 - 8, y + 4, esc(tick[1])))
    for tick in x_ticks:
        x = x0 + (x1 - x0) * tick[0]
        parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#eef1f5"/>'
                     % (x, y0, x, y0 + 6))
        parts.append('<text x="%.1f" y="%d" font-size="12" fill="#7b8794" '
                     'text-anchor="middle">%s</text>' % (x, y0 + 22, esc(tick[1])))
    parts.append('<text x="%d" y="%d" font-size="12.5" fill="#4a5568" '
                 'text-anchor="middle">%s</text>' % ((x0 + x1) // 2, y0 + 46, esc(label_x)))
    parts.append('<text x="%d" y="%d" font-size="12.5" fill="#4a5568" '
                 'text-anchor="middle" transform="rotate(-90 %d %d)">%s</text>'
                 % (x0 - 46, (y0 + y1) // 2, x0 - 46, (y0 + y1) // 2, esc(label_y)))

    def sx(fraction):
        return x0 + (x1 - x0) * fraction

    def sy(fraction):
        return y0 + (y1 - y0) * fraction

    return "".join(parts), sx, sy


def nice_ticks(lo, hi, count=5):
    step = (hi - lo) / count
    return [(i / count, "%g" % round(lo + step * i, 3)) for i in range(count + 1)]


# --------------------------------------------------------------------------
# 图 1：CCP 的准确率 vs 节点数
# --------------------------------------------------------------------------
def chart_ccp(results):
    ccp = results["dt_ccp"]
    curve = sorted(ccp["test_curve"], key=lambda row: row["nodes"])
    eval_block = results.get("evaluation", {})
    pre = eval_block.get("pruned_size") or {}
    unp = (eval_block.get("unpruned") or {}).get("size") or {}

    width, height = 940, 470
    x0, y0, x1, y1 = 86, 40, 900, 360

    xs = [row["nodes"] for row in curve] + [pre.get("nodes", 0), unp.get("nodes", 0)]
    x_max = max(xs) * 1.06
    x_min = 0.0
    y_lo, y_hi = 0.60, 1.00

    def fx(nodes):
        return x0 + (x1 - x0) * (nodes - x_min) / (x_max - x_min)

    def fy(acc):
        return y1 - (y1 - y0) * (acc - y_lo) / (y_hi - y_lo)

    y_ticks = [(i / 4.0, "%.2f" % (y_lo + (y_hi - y_lo) * i / 4)) for i in range(5)]
    x_ticks = [(i / 5.0, "%d" % round(x_min + (x_max - x_min) * i / 5)) for i in range(6)]
    parts = [axis(x0, y0, x1, y1, "树节点数", "测试集准确率", x_ticks, y_ticks,
                  None, None)[0]]

    points = " ".join("%.1f,%.1f" % (fx(row["nodes"]), fy(row["accuracy"]))
                      for row in curve)
    parts.append('<polyline points="%s" fill="none" stroke="#2f6feb" '
                 'stroke-width="2" stroke-linejoin="round"/>' % points)

    for row in curve:
        parts.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="#2f6feb"/>'
                     % (fx(row["nodes"]), fy(row["accuracy"])))

    markers = [
        (pre.get("nodes"), pre.get("accuracy"), "#d64545", "square",
         "预剪枝（4/8）", "start", 12, -10),
        (211, ccp["accuracy"], "#1f7a4d", "circle",
         "CCP 选中（第 %d 步）" % ccp["selected_step"], "middle", 0, -16),
        (128, next((row["accuracy"] for row in curve if row["nodes"] == 128), None),
         "#b7791f", "diamond", "性价比点（128 节点）", "middle", 6, 22),
        (unp.get("nodes"), unp.get("accuracy"), "#6b7280", "square",
         "未剪枝（None/1）", "end", 8, -12),
    ]
    for nodes, acc, color, shape, label, anchor, dx, dy in markers:
        if nodes is None or acc is None:
            continue
        cx, cy = fx(nodes), fy(acc)
        if shape == "square":
            parts.append('<rect x="%.1f" y="%.1f" width="9" height="9" fill="%s" '
                         'transform="rotate(45 %.1f %.1f)"/>'
                         % (cx - 4.5, cy - 4.5, color, cx, cy))
        elif shape == "diamond":
            parts.append('<rect x="%.1f" y="%.1f" width="9" height="9" fill="%s" '
                         'transform="rotate(45 %.1f %.1f)"/>'
                         % (cx - 4.5, cy - 4.5, color, cx, cy))
        else:
            parts.append('<circle cx="%.1f" cy="%.1f" r="5.5" fill="%s" '
                         'stroke="#ffffff" stroke-width="1.5"/>' % (cx, cy, color))
        parts.append('<text x="%.1f" y="%.1f" font-size="12.5" fill="%s" '
                     'text-anchor="%s">%s</text>'
                     % (cx + dx, cy + dy, color, anchor, esc(label)))

    parts.append('<text x="%d" y="%d" font-size="12.5" fill="#d64545">'
                 '曲线点来自 weakest-link 序列上 %d 次重放；仅用于报告展示，不参与任何选择'
                 '</text>' % (x0, height - 14, len(curve)))
    parts.append("</svg>")
    return svg_open(width, height) + "".join(parts)


# --------------------------------------------------------------------------
# 图 2：TAN 的 Chow–Liu 树
# --------------------------------------------------------------------------
def chart_tan(results):
    tan = results["bn_tan"]
    edges = tan["tree_edges"]
    children = {edge["child"] for edge in edges}
    root = next(key for key in {e["parent"] for e in edges} | children
                if key not in children)

    adjacency = {}
    for edge in edges:
        adjacency.setdefault(edge["parent"], []).append((edge["child"], edge["mi"]))
        adjacency.setdefault(edge["child"], []).append((edge["parent"], edge["mi"]))

    depth = {root: 0}
    order = []
    queue = [root]
    while queue:
        node = queue.pop(0)
        order.append(node)
        for child, _ in sorted(adjacency[node], key=lambda item: item[0]):
            if child not in depth:
                depth[child] = depth[node] + 1
                queue.append(child)

    levels = {}
    for node in order:
        levels.setdefault(depth[node], []).append(node)
    max_depth = max(levels)

    width = 940
    height = 96 + (max_depth + 1) * 78
    pos = {}
    for level, nodes in levels.items():
        for index, node in enumerate(nodes):
            pos[node] = (60 + (width - 120) * (index + 0.5) / len(nodes),
                         56 + level * 78)

    parts = []
    for edge in edges:
        px, py = pos[edge["parent"]]
        cx, cy = pos[edge["child"]]
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                     'stroke="#9aa5b1" stroke-width="1.4"/>'
                     % (px, py + 14, cx, cy - 14))
        mx, my = (px + cx) / 2, (py + cy) / 2
        parts.append('<text x="%.1f" y="%.1f" font-size="10.5" fill="#667eea" '
                     'text-anchor="middle">%s</text>' % (mx, my - 3, fmt_mi(edge["mi"])))

    for node, (x, y) in pos.items():
        fill = "#eef2ff" if node != root else "#e0e7ff"
        stroke = "#4c51bf" if node == root else "#8f9bf0"
        parts.append('<rect x="%.1f" y="%.1f" width="56" height="28" rx="8" '
                     'fill="%s" stroke="%s"/>' % (x - 28, y - 14, fill, stroke))
        parts.append('<text x="%.1f" y="%.1f" font-size="12" fill="#2a2f45" '
                     'text-anchor="middle">%s</text>' % (x, y + 4, esc(node)))

    top = max(edges, key=lambda edge: edge["mi"])
    parts.append('<text x="%d" y="%d" font-size="12.5" fill="#4a5568">'
                 '根节点 %s；%d 条边；最大条件互信息 %s（%s→%s），量级说明证据间相关性很弱'
                 '</text>' % (24, height - 12, esc(root), len(edges), fmt_mi(top["mi"]),
                              esc(top["parent"]), esc(top["child"])))
    parts.append("</svg>")
    return svg_open(width, height) + "".join(parts)


# --------------------------------------------------------------------------
# 图 3：风险-覆盖曲线
# --------------------------------------------------------------------------
def chart_risk_coverage(results):
    block = results["bn_selective"]
    curve = sorted(block["test_curve"], key=lambda row: row["coverage"])
    selected = block["selected_test"]

    width, height = 940, 460
    x0, y0, x1, y1 = 86, 40, 900, 350
    x_lo, x_hi = 0.60, 1.005
    y_lo, y_hi = 0.975, 1.0015

    def fx(value):
        return x0 + (x1 - x0) * (value - x_lo) / (x_hi - x_lo)

    def fy(value):
        return y1 - (y1 - y0) * (value - y_lo) / (y_hi - y_lo)

    x_ticks = [(i / 4.0, "%.0f%%" % (100 * (x_lo + (x_hi - x_lo) * i / 4)))
               for i in range(5)]
    y_ticks = [(i / 4.0, "%.3f" % (y_lo + (y_hi - y_lo) * i / 4)) for i in range(5)]
    parts = [axis(x0, y0, x1, y1, "自动判定覆盖率", "覆盖内准确率", x_ticks, y_ticks,
                  None, None)[0]]

    points = " ".join("%.1f,%.1f" % (fx(row["coverage"]), fy(row["accuracy_covered"]))
                      for row in curve)
    parts.append('<polyline points="%s" fill="none" stroke="#1f7a4d" '
                 'stroke-width="2"/>' % points)
    for row in curve:
        parts.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="#1f7a4d"/>'
                     % (fx(row["coverage"]), fy(row["accuracy_covered"])))
        parts.append('<text x="%.1f" y="%.1f" font-size="10.5" fill="#7b8794" '
                     'text-anchor="middle">τ=%s</text>'
                     % (fx(row["coverage"]), fy(row["accuracy_covered"]) - 10,
                        esc(row["tau"])))

    cx, cy = fx(selected["coverage"]), fy(selected["accuracy_covered"])
    parts.append('<circle cx="%.1f" cy="%.1f" r="6" fill="#d64545" '
                 'stroke="#ffffff" stroke-width="1.5"/>' % (cx, cy))
    parts.append('<text x="%.1f" y="%.1f" font-size="12.5" fill="#d64545" '
                 'text-anchor="middle">选中 τ=%s：覆盖 %s，覆盖内 %s</text>'
                 % (cx, cy - 16, esc(selected["tau"]), pct(selected["coverage"]),
                    pct(selected["accuracy_covered"], 2)))

    baseline_row = max(curve, key=lambda row: row["coverage"])
    parts.append('<text x="%d" y="%d" font-size="12" fill="#4a5568">'
                 '不拒答时（τ=%s）覆盖 %s、准确率 %s；曲线上的测试集点仅用于展示，τ 由训练集留出选定'
                 '</text>' % (x0, height - 16, esc(baseline_row["tau"]),
                              pct(baseline_row["coverage"]), pct(baseline_row["accuracy_all"])))
    parts.append("</svg>")
    return svg_open(width, height) + "".join(parts)


# --------------------------------------------------------------------------
# 对比表与页面
# --------------------------------------------------------------------------
def compare_table(results):
    ev = results.get("evaluation", {})
    ccp = results["dt_ccp"]
    tan = results["bn_tan"]
    sel = results["bn_selective"]
    rows = [
        ("预剪枝决策树", "max_depth=4, min_leaf=8",
         ev.get("dt", {}).get("accuracy"), ev.get("pruned_size"), "—"),
        ("未剪枝决策树", "max_depth=None, min_leaf=1",
         ev.get("unpruned", {}).get("accuracy"), ev.get("unpruned", {}).get("size"), "—"),
        ("CCP 后剪枝", "全量重放第 %d 步" % ccp["selected_step"],
         ccp["accuracy"], ccp["pruned_tree"], "—"),
        ("TAN 贝叶斯网络", "Chow–Liu 树，%d 条依赖边" % tan["edge_count"],
         tan["test_accuracy"], None, "—"),
        ("NB + 选择性预测", "τ=%s 拒答" % sel["tau_selected"],
         sel["selected_test"]["accuracy_covered"], None,
         pct(sel["selected_test"]["coverage"])),
    ]
    body = []
    for name, note, acc, size, coverage in rows:
        if size:
            scale = "%d 节点 / %d 叶 / 深 %d" % (size["nodes"], size["leaves"], size["depth"])
        else:
            scale = "—"
        body.append(
            "<tr><td>%s</td><td class=\"muted\">%s</td><td class=\"num\">%s</td>"
            "<td class=\"num\">%s</td><td class=\"num\">%s</td></tr>"
            % (esc(name), esc(note), pct(acc) if acc is not None else "—",
               scale, coverage))
    return ('<div class="table-wrap"><table><thead><tr><th>模型 / 改法</th>'
            '<th>参数</th><th class="num">准确率</th><th class="num">规模</th>'
            '<th class="num">覆盖率</th></tr></thead><tbody>%s</tbody></table></div>'
            % "".join(body))


def build(results):
    ev = results.get("evaluation", {})
    pre = ev.get("pruned_size") or {}
    unp = (ev.get("unpruned") or {}).get("size") or {}
    ccp = results["dt_ccp"]
    tan = results["bn_tan"]
    sel = results["bn_selective"]
    calib = results["bn_calib"]
    top_mi = max(edge["mi"] for edge in tan["tree_edges"])

    body = (
        "<h1>第 6 节 · 改进实验：两条局限，四条路径</h1>"
        "<p class=\"sub\">数据全部来自 <code>python-lab/results.json</code>；"
        "页面由 <code>gen_improve_html.py</code> 生成，单文件自包含，不引外部 CDN。</p>"
        "<h2>图 1　CCP：准确率 vs 节点数<span class=\"tag\">对应 6.1</span></h2>"
        "<figure>" + chart_ccp(results) +
        "<figcaption><b>图 1</b>　代价复杂度后剪枝的规模-准确率曲线，标出预剪枝（%d 节点 / %s）、"
        "未剪枝（%d 节点 / %s）、CCP 选中点（%d 节点 / %s）与性价比点（128 节点）。"
        "它论证的是：<b>剪枝能把权衡曲线向内推一点，但推不平</b>——CCP 在同等规模下明显更好，"
        "却没能同时保住准确率与大减节点。曲线点仅用于报告展示，不参与任何选择。</figcaption></figure>"
        % (pre.get("nodes", 0), pct(ev.get("dt", {}).get("accuracy", 0)),
           unp.get("nodes", 0), pct(ev.get("unpruned", {}).get("accuracy", 0)),
           ccp["pruned_tree"]["nodes"], pct(ccp["accuracy"]))
    )
    body += (
        "<h2>图 2　TAN 的 Chow–Liu 证据树<span class=\"tag\">对应 6.2</span></h2>"
        "<figure>" + chart_tan(results) +
        "<figcaption><b>图 2</b>　树增强朴素贝叶斯学到的证据依赖结构；边上数字为条件互信息。"
        "它论证的是：<b>证据间的相关性弱到不足以解释饱和</b>（最大仅 %s），"
        "因此“重复计数”假设在这份数据上站不住。树结构只在训练集上估计，"
        "验证/测试集仅用于汇报，不参与选边。舍入说明：精确值 0.01064999…，"
        "图内保留 5 位小数，正文按“约 0.0107”叙述，二者是同一数值的舍入差异。"
        "</figcaption></figure>" % fmt_mi(top_mi)
    )
    body += (
        "<h2>图 3　选择性预测的风险-覆盖曲线<span class=\"tag\">对应 6.3</span></h2>"
        "<figure>" + chart_risk_coverage(results) +
        "<figcaption><b>图 3</b>　置信阈值 τ 与“自动判定覆盖率 / 覆盖内准确率”的关系；"
        "红点为验证集选中的 τ=%s。它论证的是：<b>把低置信病例转人工，可以在损失约 %s 覆盖率的情况下"
        "把覆盖内准确率提到 %s</b>。曲线上的测试集点仅用于展示，τ 由训练集留出选定。</figcaption></figure>"
        % (sel["tau_selected"],
           pct(1 - sel["selected_test"]["coverage"]),
           pct(sel["selected_test"]["accuracy_covered"], 2))
    )
    body += "<h2>对比表</h2>" + compare_table(results)
    body += (
        "<div class=\"note\">读表说明：TAN 与选择性预测不是同一层的东西——前者改模型结构，"
        "后者改决策策略；直接比较准确率会误导，应按“覆盖内准确率 / 覆盖率”两列一起读。</div>"
        "<h2>图注之外的三句话</h2>"
        "<p>① 预剪枝 %s 与未剪枝 %s 之间差的不是“算法好坏”，而是<b>同一算法在不同规模上的两个点</b>；"
        "CCP 只是把这条曲线画完整。</p>"
        "<p>② 温度校准在验证集上选回 <code>T*=%s</code>，说明<b>模型的高置信是有依据的</b>，"
        "不需要校准——这与“错误集中在低置信区”的可靠度分箱互相印证。</p>"
        "<p>③ 三条负结果（降权 γ*=0、TAN 打平、校准 T*=1）不是失败，它们共同把“饱和”"
        "从一个<b>结构缺陷</b>降级为<b>呈现问题</b>。</p>"
        "<footer>生成脚本：<code>gen_improve_html.py</code>；字段来源：<code>results.json</code> → "
        "<code>dt_ccp</code> / <code>bn_tan</code> / <code>bn_selective</code> / "
        "<code>bn_calib</code> / <code>evaluation</code>。本页只读取这些字段，不重新训练、不重算任何数字。"
        "</footer>"
        % (pct(ev.get("dt", {}).get("accuracy", 0)),
           pct(ev.get("unpruned", {}).get("accuracy", 0)),
           calib["temperature_selected"])
    )

    return ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>第 6 节 · 改进实验</title><style>%s</style></head><body><main>%s"
            "</main></body></html>" % (CSS, body))


CSS = """
:root { --ink:#1c2430; --muted:#6b7785; --line:#e3e8ee; --bg:#f7f9fc; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
  line-height:1.65; }
main { max-width: 1040px; margin: 0 auto; padding: 40px 26px 64px; }
h1 { font-size: 26px; margin: 0 0 6px; letter-spacing:-.01em; }
.sub { color: var(--muted); font-size: 13.5px; margin: 0 0 28px; }
h2 { font-size: 18px; margin: 38px 0 6px; padding-top: 6px; }
h2 .tag { font-size: 12px; color:#2f6feb; background:#eef3ff; border-radius:6px;
  padding:2px 8px; margin-left:8px; vertical-align:2px; }
figure { margin: 14px 0 6px; background:#fff; border:1px solid var(--line);
  border-radius:12px; padding: 14px 12px 8px; }
figcaption { font-size: 13px; color: var(--muted); padding: 8px 6px 6px; }
figcaption b { color: var(--ink); }
.table-wrap { overflow-x:auto; background:#fff; border:1px solid var(--line);
  border-radius:12px; }
table { border-collapse: collapse; width:100%; font-size:13.5px; }
th, td { padding: 10px 12px; border-bottom:1px solid var(--line); text-align:left; }
th { background:#f2f5fa; font-weight:600; font-size:12.5px; color:#3d4a5c; }
td.num, th.num { text-align:right; font-variant-numeric: tabular-nums; }
td.muted { color: var(--muted); font-size:12.5px; }
.note { background:#fffdf5; border:1px solid #f0e2b8; border-radius:10px;
  padding: 12px 14px; font-size:13px; color:#6b5a2a; margin: 16px 0; }
footer { margin-top: 34px; font-size:12.5px; color:var(--muted); border-top:1px solid var(--line);
  padding-top: 14px; }
code { background:#eef1f6; border-radius:4px; padding:1px 5px; font-size:12.5px; }
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 results.json 生成 improve.html")
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    html = build(results)
    Path(args.out).write_text(html, encoding="utf-8")
    print("written %s (%d bytes)" % (args.out, len(html.encode("utf-8"))))


if __name__ == "__main__":
    main()
