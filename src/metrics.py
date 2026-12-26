# -*- coding: utf-8 -*-
"""评估指标（纯 Python/NumPy 实现，不依赖 pandas/sklearn 环境）。"""

from collections import Counter
from typing import Iterable, Sequence

import numpy as np


def _prf(tp: int, pred_cnt: int, gold_cnt: int) -> tuple[float, float, float]:
    p = tp / pred_cnt if pred_cnt else 0.0
    r = tp / gold_cnt if gold_cnt else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def multilabel_metrics(
    y_true: Sequence[Sequence[int]],
    y_pred: Sequence[Sequence[int]],
) -> dict[str, float]:
    """多标签分类指标：micro/macro P/R/F1 与完全匹配率（exact match）。"""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    tp_per = ((yt == 1) & (yp == 1)).sum(axis=0)
    pred_per = yp.sum(axis=0)
    gold_per = yt.sum(axis=0)

    tp = int(tp_per.sum())
    pred_c = int(pred_per.sum())
    gold_c = int(gold_per.sum())
    micro_p, micro_r, micro_f1 = _prf(tp, pred_c, gold_c)

    f1s = []
    for t, pc, gc in zip(tp_per.tolist(), pred_per.tolist(), gold_per.tolist()):
        f1s.append(_prf(t, pc, gc)[2])
    exact = float(np.all(yt == yp, axis=1).mean()) if len(yt) else 0.0
    return {
        "micro_p": micro_p,
        "micro_r": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "exact_match": exact,
    }


def per_label_f1(
    y_true: Sequence[Sequence[int]],
    y_pred: Sequence[Sequence[int]],
    label_names: Sequence[str],
) -> list[dict]:
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    rows = []
    for j, name in enumerate(label_names):
        tp = int(((yt[:, j] == 1) & (yp[:, j] == 1)).sum())
        pc = int(yp[:, j].sum())
        gc = int(yt[:, j].sum())
        p, r, f = _prf(tp, pc, gc)
        rows.append({"label": name, "support": gc, "p": p, "r": r, "f1": f})
    return sorted(rows, key=lambda r: r["f1"])


def _entities_with_end(tags: list[str]) -> set[tuple[int, int, str]]:
    entities: set[tuple[int, int, str]] = set()
    cur_type = None
    cur_start = 0
    n = len(tags)
    for i in range(n):
        tag = tags[i]
        if tag.startswith("B-"):
            if cur_type is not None:
                entities.add((cur_start, i, cur_type))
            cur_type = tag[2:]
            cur_start = i
        elif tag.startswith("I-"):
            typ = tag[2:]
            if cur_type != typ:
                if cur_type is not None:
                    entities.add((cur_start, i, cur_type))
                cur_type = typ
                cur_start = i
        else:
            if cur_type is not None:
                entities.add((cur_start, i, cur_type))
            cur_type = None
    if cur_type is not None:
        entities.add((cur_start, n, cur_type))
    return entities


def bio_entities(tags: Sequence[str]) -> set[tuple[int, int, str]]:
    """从 BIO 字符串序列提取实体集合 {(start, end_exclusive, type)}。"""
    return _entities_with_end(list(tags))


def bio_metrics(
    gold_tags: Sequence[Sequence[str]],
    pred_tags: Sequence[Sequence[str]],
) -> dict[str, float]:
    """严格实体级 P/R/F1（边界与类型完全一致才算对）及句级槽位完全匹配率。"""
    gold_total = pred_total = tp = exact = 0
    for g, p in zip(gold_tags, pred_tags):
        ge = bio_entities(g)
        pe = bio_entities(p)
        gold_total += len(ge)
        pred_total += len(pe)
        tp += len(ge & pe)
        if ge == pe:
            exact += 1
    precision, recall, f1 = _prf(tp, pred_total, gold_total)
    return {
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "slot_exact_match": exact / max(1, len(gold_tags)),
        "gold_entities": gold_total,
        "pred_entities": pred_total,
        "correct_entities": tp,
    }


def counter_top(counter_items, k: int = 10):
    return Counter(counter_items).most_common(k)
