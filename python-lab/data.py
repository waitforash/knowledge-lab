"""STEP 1 数据契约：解码 DDXPlus 教学子集。

只依赖 Python 标准库。数据文件是网站原样的 `window.DDXPLUS = {...};`，
这里剥掉外面的 JS 赋值语句，用 json 解析后按位掩码解码：

  rows[i] = [age, sex, disease_index, evidence_mask]

  - 证据位：第 j 个特征 = (mask >> j) & 1
  - 年龄分箱（与教程 core.js / studio.js 完全一致）：
      <18 -> 未成年, <40 -> 18–39, <65 -> 40–64, 其余 65+
  - 性别：1 -> 男, 0 -> 女

解码后每行是可读的字典：
  {"id": "test-156", "y": "pneu", "x": {特征: 0/1, "age": "40–64", "sex": "男"},
   "age": 42}

注意：`features` 只保留 16 个证据特征（贝叶斯网络用）；`dt_features`
在末尾追加 age / sex，共 18 个（决策树用）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# data/ddxplus.js 相对本文件的位置：python-lab/../data/ddxplus.js
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "ddxplus.js"

# 年龄分箱边界。使用与 core.js 相同的四段；18–39 的短横线是 EN DASH。
AGE_BINS = ((18, "未成年"), (40, "18–39"), (65, "40–64"))
AGE_TOP = "65+"

# 形状契约：4000 训练 / 1000 测试 / 16 证据特征 / 5 类疾病
EXPECTED_SHAPE = (4000, 1000, 16, 5)

_JS_WRAPPER = re.compile(r"window\.DDXPLUS\s*=\s*(\{.*\})\s*;?\s*$", re.S)


def age_group(age):
    """把整数年龄映射到四段分箱（字符串即决策树的分支键）。"""
    for edge, name in AGE_BINS:
        if age < edge:
            return name
    return AGE_TOP


def decode_row(row, index, split, features, labels):
    """解码单行原始三元组 + 位掩码。"""
    age, sex, disease_index, mask = row
    x = {f["k"]: (mask >> j) & 1 for j, f in enumerate(features)}
    x["age"] = age_group(age)
    x["sex"] = "男" if sex else "女"
    return {
        "id": "%s-%d" % (split, index),
        "y": labels[disease_index],
        "x": x,
        "age": age,
    }


def load_dataset(path=None):
    """读取并解码整个数据集，返回约定字典。失败时抛 AssertionError。"""
    path = Path(path) if path is not None else DEFAULT_DATA_PATH
    text = path.read_text(encoding="utf-8")
    match = _JS_WRAPPER.search(text)
    if not match:
        raise ValueError("找不到 window.DDXPLUS = {...}; 包装：%s" % path)

    raw = json.loads(match.group(1))
    for key in ("meta", "features", "diseases", "train", "test"):
        if key not in raw:
            raise ValueError("数据缺少字段：%s" % key)

    features = raw["features"]            # 16 个证据特征
    diseases = raw["diseases"]
    labels = [d["k"] for d in diseases]
    label_names = {d["k"]: d["n"] for d in diseases}

    train = [decode_row(r, i, "train", features, labels) for i, r in enumerate(raw["train"])]
    test = [decode_row(r, i, "test", features, labels) for i, r in enumerate(raw["test"])]

    # 决策树额外使用人口学特征
    dt_features = [f["k"] for f in features] + ["age", "sex"]

    data = {
        "meta": raw["meta"],
        "features": features,                       # 16
        "feature_keys": [f["k"] for f in features],  # 16
        "dt_features": dt_features,                 # 18
        "diseases": diseases,
        "labels": labels,
        "label_names": label_names,
        "train": train,
        "test": test,
    }

    shape = (len(train), len(test), len(features), len(labels))
    assert shape == EXPECTED_SHAPE, "形状不符合契约：得到 %r，期望 %r" % (shape, EXPECTED_SHAPE)
    assert len(dt_features) == 18, "决策树特征数应为 18，得到 %d" % len(dt_features)
    return data


def evidence_of(row, keys):
    """从一行里只取证据特征，得到可直接喂给 BN 的证据字典。"""
    return {k: row["x"][k] for k in keys if k in row["x"]}


def describe_case(data, index):
    """把 test[index] 解码成适合写进 results.json 的摘要。"""
    row = data["test"][index]
    return {
        "id": row["id"],
        "index": index,
        "gold": row["y"],
        "gold_name": data["label_names"][row["y"]],
        "age": row["age"],
        "age_group": row["x"]["age"],
        "sex": row["x"]["sex"],
        "positive": [k for k in data["feature_keys"] if row["x"][k] == 1],
        "negative": [k for k in data["feature_keys"] if row["x"][k] == 0],
        "evidence": evidence_of(row, data["feature_keys"]),
    }


def _print_checkpoint(data):
    """直接运行本文件时的最小检查点（不写文件，方便肉眼确认）。"""
    case = describe_case(data, 156)
    print("shape =", (len(data["train"]), len(data["test"]), len(data["features"]), len(data["labels"])))
    print("labels =", data["labels"])
    print("test[156] =", json.dumps(case, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _print_checkpoint(load_dataset())
