# -*- coding: utf-8 -*-
"""S02：构建 Domain、Intent、Slot 标签体系。

基于 CrossWOZ 原始 dialog_act 四元组 (Intent, Domain, Slot, Value)，
从实际数据中统计并生成以下标签体系（区分说话方 usr / sys）：

1. domains        业务领域词表（酒店/餐馆/景点/地铁/出租）；
2. intents        意图词表（usr: General/Inform/Request/Select；
                            sys: General/Inform/NoOffer/Recommend）；
3. da_labels      对话行为标签词表，作为多标签分类目标。
                  官方 usr_da_voc.json 为 142 个四段式标签（第 4 段为 Value 占位，如 +1 / + / +none），
                  去掉第 4 段后去重恰好得到 127 个三段式标签，与本函数扫描结果完全一致：
                  - 内容行为:  "Intent+Domain+Slot"，如 "Inform+酒店+价格"；
                  - General 行为: 官方将子意图放在 Domain 位，如 "General+greet+none"；
4. bio_slot_types 可做文本跨度抽取（BIO 序列标注）的槽位类型集合，
                  即 Value 为具体取值（concrete）的 Inform 行为对应的 (Domain, Slot)，
                  如 "酒店-价格"、"酒店-酒店设施-SPA"；
5. value_modes    各 (Intent, Domain, Slot) 的 Value 取值模式统计
                  （none / empty / concrete），供 S03 判定标注转换策略。

标签体系完全由实际数据扫描得到，不做人工假设；
General/NoOffer 行为的 Value 恒为 "none"，Request 行为的 Value 恒为空字符串，
这两类语义由分类头处理，不做 BIO 转换。
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

try:
    from .load_data import load_all
except ImportError:
    from load_data import load_all

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Value 取值模式
VALUE_NONE = "none"        # Value == "none"，无值（General / NoOffer）
VALUE_EMPTY = "empty"      # Value == ""，请求型行为，无具体值
VALUE_CONCRETE = "concrete"  # 具体取值（Inform / Recommend / Select）

# 内容型 Intent（非 General），其标签携带 Domain/Slot 信息
CONTENT_INTENTS = {"Inform", "Request", "Select", "NoOffer", "Recommend"}


def iter_acts(dialogues: list[dict[str, Any]], role: str | None = None) -> Iterator[dict[str, Any]]:
    """遍历对话数据中的全部 dialog_act 四元组。

    Args:
        dialogues: load_dataset / load_all 返回的统一结构数据。
        role: 限定说话方 "usr" / "sys"，None 表示全部。

    Yields:
        {"intent": ..., "domain": ..., "slot": ..., "value": ..., "role": ...}
    """
    for dialogue in dialogues:
        for turn in dialogue["turns"]:
            if role is not None and turn["role"] != role:
                continue
            for act in turn["dialog_acts"]:
                yield {
                    "role": turn["role"],
                    "intent": act[0],
                    "domain": act[1],
                    "slot": act[2],
                    "value": act[3],
                }


def _value_mode(value: str) -> str:
    """将原始 Value 归为三种取值模式。"""
    if value == "none":
        return VALUE_NONE
    if value == "":
        return VALUE_EMPTY
    return VALUE_CONCRETE


def _da_label(act: dict[str, Any]) -> str:
    """将四元组转换为对话行为标签（去掉 Value 占位）。

    内容行为: "Intent+Domain+Slot"；General 行为官方将子意图放在 Domain 位，
    Slot/Value 位为 "none"，故同样适用 "Intent+Domain+Slot" 格式，
    如 "General+greet+none"、"NoOffer+酒店+none"。
    """
    return f"{act['intent']}+{act['domain']}+{act['slot']}"


def build_ontology(dialogues: list[dict[str, Any]], role: str) -> dict[str, Any]:
    """扫描指定说话方的全部行为，构建标签体系。"""
    if role not in {"usr", "sys"}:
        raise ValueError(f"role 必须是 'usr' 或 'sys'，收到 {role!r}")

    domains: Counter = Counter()
    intents: Counter = Counter()
    da_label_counts: Counter = Counter()
    value_mode_by_triple: dict[tuple[str, str, str], set[str]] = {}
    triple_counts: Counter = Counter()
    n_acts = 0

    for act in iter_acts(dialogues, role=role):
        n_acts += 1
        domains[act["domain"]] += 1
        intents[act["intent"]] += 1
        da_label_counts[_da_label(act)] += 1
        key = (act["intent"], act["domain"], act["slot"])
        triple_counts[key] += 1
        value_mode_by_triple.setdefault(key, set()).add(_value_mode(act["value"]))

    # BIO 可抽取槽位类型：Value 为具体取值的 Inform 行为
    bio_slot_types = sorted(
        f"{domain}-{slot}"
        for (intent, domain, slot), modes in value_mode_by_triple.items()
        if intent == "Inform" and VALUE_CONCRETE in modes
    )

    # 三元组明细（含取值模式与出现次数）
    triples = [
        {
            "intent": intent,
            "domain": domain,
            "slot": slot,
            "count": triple_counts[(intent, domain, slot)],
            "value_modes": sorted(value_mode_by_triple[(intent, domain, slot)]),
        }
        for (intent, domain, slot) in sorted(value_mode_by_triple)
    ]

    return {
        "role": role,
        "domains": sorted(domains),
        "domain_counts": dict(domains.most_common()),
        "intents": sorted(intents),
        "intent_counts": dict(intents.most_common()),
        "da_labels": sorted(da_label_counts),
        "da_label_counts": dict(da_label_counts.most_common()),
        "bio_slot_types": bio_slot_types,
        "triples": triples,
        "stats": {
            "n_acts": n_acts,
            "n_da_labels": len(da_label_counts),
            "n_bio_slot_types": len(bio_slot_types),
        },
    }


def build_all(datasets: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """在全部数据划分上构建 usr / sys 两套标签体系。"""
    if datasets is None:
        datasets = load_all()
    merged = [d for dialogues in datasets.values() for d in dialogues]
    return {
        "usr": build_ontology(merged, "usr"),
        "sys": build_ontology(merged, "sys"),
    }


def save_ontology(ontology: dict[str, Any], path: Path | None = None) -> Path:
    """将标签体系保存为 JSON。"""
    if path is None:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = PROCESSED_DATA_DIR / "ontology.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ontology, f, ensure_ascii=False, indent=2)
    return path


def load_ontology(path: Path | None = None) -> dict[str, Any]:
    """读取已保存的标签体系。"""
    if path is None:
        path = PROCESSED_DATA_DIR / "ontology.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    ontology = build_all()
    out_path = save_ontology(ontology)
    print(f"[OK] 标签体系已保存: {out_path}")
    for role in ("usr", "sys"):
        o = ontology[role]
        s = o["stats"]
        print(
            f"[{role}] acts={s['n_acts']}, da_labels={s['n_da_labels']}, "
            f"bio_slot_types={s['n_bio_slot_types']}, domains={o['domains']}, "
            f"intents={o['intents']}"
        )
