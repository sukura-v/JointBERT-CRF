# -*- coding: utf-8 -*-
"""验证/测试评估与预测结果结构化（训练与独立评估共用同一口径）。"""

from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .metrics import bio_entities, multilabel_metrics
from .model import JointBertCRF


def _prf(tp: int, pred_c: int, gold_c: int) -> tuple[float, float, float]:
    p = tp / pred_c if pred_c else 0.0
    r = tp / gold_c if gold_c else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def slot_metrics_from_char_entities(
    gold_ents: list[list[dict[str, Any]]],
    pred_ents: list[list[dict[str, Any]]],
) -> dict[str, float]:
    tp = pred_total = gold_total = exact = 0
    for g_list, p_list in zip(gold_ents, pred_ents):
        gs = {(e["start"], e["end"], e["slot_type"]) for e in g_list}
        ps = {(e["start"], e["end"], e["slot_type"]) for e in p_list}
        gold_total += len(gs)
        pred_total += len(ps)
        tp += len(gs & ps)
        if gs == ps:
            exact += 1
    p, r, f = _prf(tp, pred_total, gold_total)
    return {
        "entity_precision": p,
        "entity_recall": r,
        "entity_f1": f,
        "slot_exact_match": exact / max(1, len(gold_ents)),
        "tp": tp,
        "pred_entities": pred_total,
        "gold_entities": gold_total,
    }


def gold_char_entities(char_tags: list[str], text: str) -> list[dict[str, Any]]:
    ents = []
    for s, e, typ in sorted(bio_entities(char_tags)):
        ents.append({"slot_type": typ, "start": int(s), "end": int(e), "value": text[s:e]})
    return ents


def pred_token_entities(
    pred_tags_full: list[str], offsets: list[tuple[int, int]], text: str
) -> list[dict[str, Any]]:
    """把整段子词序列（含 [CLS]/[SEP]）上的预测 BIO 映射回原文子串。"""
    content_idx = [i for i, off in enumerate(offsets) if off[1] > off[0]]
    seq_tags = [pred_tags_full[i] for i in content_idx]
    ents = []
    for s_idx, e_idx, typ in sorted(bio_entities(seq_tags)):
        start_char = offsets[content_idx[s_idx]][0]
        end_char = offsets[content_idx[e_idx - 1]][1]
        ents.append({
            "slot_type": typ,
            "start": int(start_char),
            "end": int(end_char),
            "value": text[start_char:end_char],
        })
    return ents


def _domain_of_slot(slot_type: str) -> str:
    return slot_type.split("-", 1)[0]


def _domain_of_da(da_label: str) -> str:
    parts = da_label.split("+")
    return parts[1] if len(parts) >= 2 else da_label


@torch.no_grad()
def evaluate_model(
    model: JointBertCRF,
    dataloader: DataLoader,
    vocab,
    device: torch.device,
    threshold: float = 0.5,
    use_bf16: bool = False,
    max_batches: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    all_y_true: list[list[int]] = []
    all_y_pred: list[list[int]] = []
    gold_char_all: list[list[dict]] = []
    pred_char_all: list[list[dict]] = []
    records: list[dict[str, Any]] = []

    for step, batch in enumerate(dataloader):
        if max_batches and step >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        slot_labels = batch["slot_labels"]  # 保留 CPU 原值，-100 为补位

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.sigmoid(out["intent_logits"].float()).cpu().numpy()
        pred_intent = (probs >= threshold).astype(int).tolist()
        true_intent = batch["intent_labels"].numpy().astype(int).tolist()

        if getattr(model, "use_crf", True):
            decoded = model.crf.decode(out["slot_emissions"], attention_mask)
        else:
            greedy_ids = out["slot_emissions"].argmax(dim=-1).cpu()
            decoded = [greedy_ids[i].tolist() for i in range(greedy_ids.size(0))]
        for b in range(len(batch["input_ids"])):
            text = batch["texts"][b]
            # 用非补位区间切片得到完整未补齐序列标签
            valid_len = int((batch["attention_mask"][b] != 0).sum().item())
            pred_ids_full = decoded[b][:valid_len]
            pred_tags_full = vocab.bio_names(pred_ids_full)
            offsets = [tuple(x) for x in batch["offsets"][b][:valid_len]]

            gold_tags_full = vocab.bio_names(slot_labels[b, :valid_len].tolist())
            g_ents = []
            for s, e, typ in sorted(bio_entities(gold_tags_full)):
                # 过滤掉特殊符号上可能出现的实体（其标签为 O，正常为空）
                sub_offsets = offsets[s:e]
                if not sub_offsets:
                    continue
                cs, ce = sub_offsets[0][0], sub_offsets[-1][1]
                if ce > cs:
                    g_ents.append({"slot_type": typ, "start": int(cs), "end": int(ce), "value": text[cs:ce]})
            p_ents = pred_token_entities(pred_tags_full, offsets, text)

            all_y_true.append(true_intent[b])
            all_y_pred.append(pred_intent[b])
            gold_char_all.append(g_ents)
            pred_char_all.append(p_ents)

            gold_da = [vocab.id2da[i] for i, v in enumerate(true_intent[b]) if v == 1]
            pred_da = [vocab.id2da[i] for i, v in enumerate(pred_intent[b]) if v == 1]
            records.append({
                "text": text,
                "gold_da": gold_da,
                "pred_da": pred_da,
                "gold_intent_ids": [i for i, v in enumerate(true_intent[b]) if v == 1],
                "pred_intent_ids": [i for i, v in enumerate(pred_intent[b]) if v == 1],
                "gold_slots": g_ents,
                "pred_slots": p_ents,
            })

    da_metrics = multilabel_metrics(all_y_true, all_y_pred)
    slot_metrics = slot_metrics_from_char_entities(gold_char_all, pred_char_all)
    joint_exact = sum(
        1 for yt, yp, gs, ps in zip(all_y_true, all_y_pred, gold_char_all, pred_char_all)
        if yt == yp and {(e["start"], e["end"], e["slot_type"]) for e in gs}
        == {(e["start"], e["end"], e["slot_type"]) for e in ps}
    ) / max(1, len(all_y_true))

    # 分领域 DA 与槽位指标
    domain_stats: dict[str, Any] = {}
    da_labels = vocab.da_labels
    da_domain_idx: dict[str, list[int]] = defaultdict(list)
    for j, name in enumerate(da_labels):
        da_domain_idx[_domain_of_da(name)].append(j)
    bio_domains = sorted({
        _domain_of_slot(e["slot_type"]) for gs in gold_char_all for e in gs
    } | {
        _domain_of_slot(e["slot_type"]) for ps in pred_char_all for e in ps
    })
    for dom in sorted(set(da_domain_idx.keys()) | set(bio_domains)):
        entry: dict[str, Any] = {}
        idxs = da_domain_idx.get(dom, [])
        if idxs:
            yt_sub = [[row[i] for i in idxs] for row in all_y_true]
            yp_sub = [[row[i] for i in idxs] for row in all_y_pred]
            entry["da"] = multilabel_metrics(yt_sub, yp_sub)
        gs_dom = [[e for e in gs if _domain_of_slot(e["slot_type"]) == dom] for gs in gold_char_all]
        ps_dom = [[e for e in ps if _domain_of_slot(e["slot_type"]) == dom] for ps in pred_char_all]
        entry["slot"] = slot_metrics_from_char_entities(gs_dom, ps_dom)
        domain_stats[dom] = entry

    metrics: dict[str, Any] = {
        "threshold": threshold,
        "n_samples": len(all_y_true),
        "da": da_metrics,
        "slot": slot_metrics,
        "joint_exact_match": joint_exact,
        "joint_score": (da_metrics["micro_f1"] + slot_metrics["entity_f1"]) / 2.0,
        "per_domain": domain_stats,
    }
    return metrics, records


def tune_intent_threshold(
    model: JointBertCRF,
    dataloader: DataLoader,
    vocab,
    device: torch.device,
    use_bf16: bool = False,
    candidates: Optional[list[float]] = None,
) -> tuple[float, float]:
    """在验证集上搜索使意图 micro-F1 最大的 Sigmoid 阈值，返回 (best_threshold, best_f1)。"""
    if candidates is None:
        candidates = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30 ~ 0.70
    model.eval()
    all_probs: list[np.ndarray] = []
    all_true: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
            all_probs.append(torch.sigmoid(out["intent_logits"].float()).cpu().numpy())
            all_true.append(batch["intent_labels"].numpy().astype(np.int32))
    probs = np.concatenate(all_probs, axis=0)
    yt = np.concatenate(all_true, axis=0)
    best_th, best_f1 = 0.5, -1.0
    for th in candidates:
        yp = (probs >= th).astype(np.int32)
        f1 = multilabel_metrics(yt, yp)["micro_f1"]
        if f1 > best_f1:
            best_th, best_f1 = th, f1
    return best_th, best_f1
