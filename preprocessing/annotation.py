# -*- coding: utf-8 -*-
"""S03：槽位值定位及 BIO 标注转换。

将 usr 轮次中带具体取值（concrete）的 Inform 行为转换为字符级 BIO 序列标注。

定位策略（分层，按优先级）：
1. exact        值在原句中精确子串匹配；
2. norm         字符级归一化匹配（全角→半角、去空白），归一化保持逐字符映射，
                可回溯原句位置；中文数字跨表示（"三百" vs "300"）不匹配，如实记录；
3. variant      值变体匹配：后缀同义替换（以下/以内/之内 等）、去尾部单位（元/分/小时 等）；
4. facility     设施类槽位（酒店设施-XXX）且 value=="是" 时，在句中定位设施名本身；
5. unmatched    以上均失败，记录为未定位（语义转述、跨轮继承等，属 DST/归一化范畴）。

BIO 标注规则：
- 标签集来自 ontology.json 的 bio_slot_types，槽位类型命名 "Domain-Slot"；
- 同一轮次多个跨度重叠时，长跨度优先、同长按行为顺序，后到放弃并记录冲突；
- 不对 Request（空值）、General/NoOffer（none）、Select（领域名分类值）、
  设施 value=="否"（否定语境）做 BIO 标注。
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .load_data import load_dataset
    from .ontology import load_ontology
except ImportError:
    from load_data import load_dataset
    from ontology import load_ontology

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RULE_EXACT = "exact"
RULE_NORM = "norm"
RULE_VARIANT = "variant"
RULE_FACILITY = "facility"
RULE_UNMATCHED = "unmatched"

# 后缀同义替换表（保守集合，仅覆盖数据中观察到的变体）
SUFFIX_SYNONYMS = {
    "以下": ["以下", "以内", "之内"],
    "以内": ["以内", "以下", "之内"],
    "以上": ["以上", "或以上", "及以上"],
    "之内": ["之内", "以内", "以下"],
    "左右": ["左右", "上下"],
}

# 可去除的尾部单位（用于值变体尝试）
TRAILING_UNITS = ("元", "分", "小时", "星级", "星", "天", "人")

# 全角→半角映射（保持字符数不变）
_FULL2HALF = {chr(i): chr(i - 0xFEE0) for i in range(0xFF01, 0xFF5F)}
_FULL2HALF["　"] = " "  # 全角空格


def _char_normalize(text: str) -> tuple[str, list[int]]:
    """字符级归一化：全角转半角、去除空白，返回（归一化串, 逐字符到原句的索引映射）。

    归一化不改变字符一一对应关系（空白被删除，映射表跳过即可），
    因此在归一化串上找到的跨度可精确映射回原句位置。
    """
    norm_chars: list[str] = []
    index_map: list[int] = []
    for i, ch in enumerate(text):
        half = _FULL2HALF.get(ch, ch)
        if half.isspace():
            continue
        norm_chars.append(half.lower())
        index_map.append(i)
    return "".join(norm_chars), index_map


def _suffix_variants(value: str) -> list[str]:
    """生成值的后缀变体：同义替换 + 去尾部单位 + 去内部空白。"""
    variants: list[str] = []

    def _sub(s: str) -> list[str]:
        # 对出现的每个同义后缀做逐个替换（保守：单处替换）
        outs = [s]
        for suffix, syns in SUFFIX_SYNONYMS.items():
            for pos in _find_all(s, suffix):
                for alt in syns:
                    outs.append(s[:pos] + alt + s[pos + len(suffix):])
        return outs

    def _find_all(s: str, sub: str) -> list[int]:
        positions, start = [], 0
        while True:
            pos = s.find(sub, start)
            if pos < 0:
                return positions
            positions.append(pos)
            start = pos + 1

    for base in _sub(value):
        variants.append(base)
        stripped = base
        for unit in TRAILING_UNITS:
            if stripped.endswith(unit) and len(stripped) > len(unit):
                stripped = stripped[: -len(unit)]
        if stripped != base:
            variants.append(stripped)
        variants.append(base.replace(" ", "").replace("-", "").replace("－", ""))
    # 去重保序
    seen, out = set(), []
    for v in variants:
        if v and v not in seen and v != value:
            seen.add(v)
            out.append(v)
    return out


def _span_in_norm(norm_text: str, index_map: list[int], norm_value: str) -> tuple[int, int] | None:
    """在归一化串中定位值，返回原句字符区间 [start, end)（含 end）。"""
    pos = norm_text.find(norm_value)
    if pos < 0:
        return None
    start = index_map[pos]
    end = index_map[pos + len(norm_value) - 1]
    return start, end


def locate_span(text: str, value: str, slot: str) -> tuple[tuple[int, int], str] | None:
    """按分层策略在原句中定位值，返回 ((start, end), rule) 或 None。"""
    # 1. 精确匹配
    pos = text.find(value)
    if pos >= 0:
        return (pos, pos + len(value) - 1), RULE_EXACT

    # 2. 归一化匹配（全角/空白/大小写）
    norm_text, index_map = _char_normalize(text)
    norm_value, _ = _char_normalize(value)
    if norm_value:
        span = _span_in_norm(norm_text, index_map, norm_value)
        if span is not None:
            return span, RULE_NORM

    # 3. 值变体匹配（变体同时尝试精确与归一化两种通道）
    for variant in _suffix_variants(value):
        pos = text.find(variant)
        if pos >= 0:
            return (pos, pos + len(variant) - 1), RULE_VARIANT
        norm_variant, _ = _char_normalize(variant)
        if norm_variant:
            span = _span_in_norm(norm_text, index_map, norm_variant)
            if span is not None:
                return span, RULE_VARIANT

    # 4. 设施类槽位：value=="是" 时定位设施名本身
    if slot.startswith("酒店设施-") and value == "是":
        facility_name = slot.split("-", 1)[1]
        pos = text.find(facility_name)
        if pos >= 0:
            return (pos, pos + len(facility_name) - 1), RULE_FACILITY
        norm_name, _ = _char_normalize(facility_name)
        if norm_name:
            span = _span_in_norm(norm_text, index_map, norm_name)
            if span is not None:
                return span, RULE_FACILITY

    return None


def _slot_type(domain: str, slot: str) -> str:
    """BIO 槽位类型命名，与 ontology.json 的 bio_slot_types 一致。"""
    return f"{domain}-{slot}"


def annotate_turn(dialogue_id: str, turn: dict[str, Any]) -> dict[str, Any]:
    """将一个 usr 轮次转换为字符级 BIO 样本。"""
    text = turn["text"]
    tags = ["O"] * len(text)
    matched: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    spans: list[tuple[int, int, int, str]] = []  # (start, end, order, slot_type)

    for order, act in enumerate(turn["dialog_acts"]):
        intent, domain, slot, value = act[0], act[1], act[2], act[3]
        if intent != "Inform" or value in ("", "none"):
            continue
        located = locate_span(text, value, slot)
        if located is None:
            unmatched.append({"intent": intent, "domain": domain, "slot": slot, "value": value})
            continue
        (start, end), rule = located
        spans.append((start, end, order, _slot_type(domain, slot), rule))

    # 长跨度优先、同长按行为顺序，写入 BIO 标签
    spans.sort(key=lambda x: (-(x[1] - x[0] + 1), x[2]))
    for start, end, _, slot_type, rule in spans:
        if any(tags[i] != "O" for i in range(start, end + 1)):
            conflicts.append({"slot_type": slot_type, "span": [start, end]})
            continue
        tags[start] = f"B-{slot_type}"
        for i in range(start + 1, end + 1):
            tags[i] = f"I-{slot_type}"
        matched.append({"slot_type": slot_type, "span": [start, end],
                        "value": text[start: end + 1], "rule": rule})

    # 该轮全部对话行为标签（127 维多标签分类目标，格式与 ontology.json 一致）
    da_labels = list(dict.fromkeys(
        f"{act[0]}+{act[1]}+{act[2]}" for act in turn["dialog_acts"]
    ))

    return {
        "dialogue_id": dialogue_id,
        "turn_id": turn["turn_id"],
        "text": text,
        "da_labels": da_labels,
        "tags": tags,
        "matched": matched,
        "unmatched": unmatched,
        "conflicts": conflicts,
    }


def build_bio_split(split: str) -> list[dict[str, Any]]:
    """构建一个数据划分的全部 usr 轮次 BIO 样本（含无行为轮次，全部保留）。"""
    dialogues = load_dataset(split)
    samples = []
    for dialogue in dialogues:
        for turn in dialogue["turns"]:
            if turn["role"] != "usr":
                continue
            samples.append(annotate_turn(dialogue["dialogue_id"], turn))
    return samples


def save_split(samples: list[dict[str, Any]], split: str) -> Path:
    """保存一个划分的 BIO 样本。"""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DATA_DIR / f"bio_usr_{split}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False)
    return path


if __name__ == "__main__":
    ontology = load_ontology()
    valid_slot_types = set(ontology["usr"]["bio_slot_types"])
    print(f"BIO 槽位类型数: {len(valid_slot_types)}")
    for split in ("train", "val", "test"):
        samples = build_bio_split(split)
        path = save_split(samples, split)
        n_matched = sum(len(s["matched"]) for s in samples)
        n_unmatched = sum(len(s["unmatched"]) for s in samples)
        n_conflict = sum(len(s["conflicts"]) for s in samples)
        n_b = sum(1 for s in samples for t in s["tags"] if t.startswith("B-"))
        print(
            f"[OK] {split}: samples={len(samples)}, matched_spans={n_matched}, "
            f"unmatched={n_unmatched}, conflicts={n_conflict}, B-tags={n_b}, "
            f"saved={path.name}"
        )
