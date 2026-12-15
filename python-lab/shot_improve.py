"""把 improve.html 的三张图用无头 Edge 截图成 screenshots/S7-S9.png。

做法：从 improve.html 里抽出 <figure>…</figure> 与页面 <style>，各包成一个
独立的临时 HTML（图 + 图注 + 标题），再用 msedge --headless 截图。

说明：本机沙箱内 Edge 的子进程 / 命名管道被拒绝（mojo platform_channel … 拒绝访问），
此脚本无法出图，S7–S9 需手动截图；脚本保留作为“换到不受限环境可复现”的留档。
仅用标准库（subprocess / re / shutil / os），不依赖第三方包。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHOTS = os.path.join(ROOT, "screenshots")
EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

SHOT_NAMES = ["S7-ccp-curve.png", "S8-tan-tree.png", "S9-risk-coverage.png"]


def find_edge():
    for path in EDGE_CANDIDATES:
        if os.path.exists(path):
            return path
    raise SystemExit("未找到 msedge.exe，需手动截图")


def extract(path):
    html = open(path, encoding="utf-8").read()
    style = re.search(r"<style>(.*?)</style>", html, re.S).group(1)
    heads = re.findall(r"<h2>(.*?)</h2>", html, re.S)
    figs = re.findall(r"<figure>.*?</figure>", html, re.S)
    if len(figs) != 3:
        raise SystemExit("期望 3 个 figure，实际 %d 个" % len(figs))
    return style, heads[:3], figs


def build_page(style, heading, figure):
    return (
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<title>improve.html 图</title><style>%s</style></head><body>"
        "<main><h2>%s</h2>%s</main></body></html>" % (style, heading, figure)
    )


def main():
    edge = find_edge()
    style, heads, figs = extract(os.path.join(HERE, "improve.html"))
    os.makedirs(SHOTS, exist_ok=True)
    tmp = os.path.join(HERE, "_shot_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    profile = os.path.join(tmp, "profile")
    try:
        for i, (heading, figure, name) in enumerate(zip(heads, figs, SHOT_NAMES), start=1):
            page = os.path.join(tmp, "fig%d.html" % i)
            out = os.path.join(SHOTS, name)
            with open(page, "w", encoding="utf-8", newline="\n") as f:
                f.write(build_page(style, heading, figure))
            cmd = [
                edge, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                "--no-first-run", "--no-default-browser-check",
                "--user-data-dir=" + profile,
                "--window-size=1100,900",
                "--virtual-time-budget=3000",
                "--screenshot=" + out,
                "file:///" + page.replace("\\", "/"),
            ]
            print("shot", i, "->", name, flush=True)
            # 沙箱下不能用管道捕获子进程输出（WinError 5），直接丢弃
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
            if not os.path.exists(out):
                raise SystemExit("Edge 未产出截图：%s（需手动截图）" % name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
