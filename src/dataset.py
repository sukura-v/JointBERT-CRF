# -*- coding: utf-8 -*-
"""S04：输入构造 —— 字符级 BIO 到 BERT 子词对齐、多热标签与动态补齐。

对齐规则：
- 每个非特殊子词默认取其所覆盖原句首字符的 BIO 标签；
- 若同一英文词/词段被拆成多个子词（共享 word_id），后续子词的 B- 改写为 I-，
  避免一个实体内部重复出现 B- 标签；
- [CLS]、[SEP] 等特殊符号标签设为 O(0)，批内动态补齐（padding）位置设为 -100；
- intent_labels 为 127 维 0/1 多热向量。
"""

import json
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from .labels import LabelVocab

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def encode_sample(
    text: str,
    da_labels: Sequence[str] | None,
    char_tags: Sequence[str] | None,
    tokenizer,
    max_len: int,
    vocab: LabelVocab,
) -> dict[str, Any]:
    enc = tokenizer(
        text,
        max_length=max_len,
        truncation=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    offsets = enc["offset_mapping"]
    special_mask = enc["special_tokens_mask"]
    word_ids = enc.word_ids()

    slot_labels: list[int] = []
    seen_words: set[int] = set()
    for i in range(len(input_ids)):
        if special_mask[i] == 1 or word_ids[i] is None:
            slot_labels.append(vocab.o_tag_id)
            continue
        char_pos = offsets[i][0]
        if char_tags is None or char_pos >= len(char_tags):
            raw_tag = "O"
        else:
            raw_tag = char_tags[char_pos]
        wid = word_ids[i]
        if wid in seen_words and raw_tag.startswith("B-"):
            raw_tag = "I-" + raw_tag[2:]
        elif wid in seen_words and not raw_tag.startswith("I-"):
            raw_tag = "O"
        seen_words.add(wid)
        slot_labels.append(vocab.bio2id.get(raw_tag, vocab.o_tag_id))

    item: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "slot_labels": slot_labels,
        "offsets": offsets,
        "text": text,
    }
    item["intent_labels"] = vocab.to_multi_hot(list(da_labels or []))
    item["char_tags"] = list(char_tags) if char_tags is not None else None
    item["da_names"] = list(da_labels) if da_labels is not None else []
    return item


def collate_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    max_t = max(len(b["input_ids"]) for b in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_t), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    slot_labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    intent_labels = torch.zeros((bsz, len(batch[0]["intent_labels"])), dtype=torch.float)

    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(b["attention_mask"], dtype=torch.long)
        slot_labels[i, :n] = torch.tensor(b["slot_labels"], dtype=torch.long)
        intent_labels[i] = torch.tensor(b["intent_labels"], dtype=torch.float)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "slot_labels": slot_labels,
        "intent_labels": intent_labels,
        "offsets": [b["offsets"] for b in batch],
        "texts": [b["text"] for b in batch],
    }


class JointBertDataset(Dataset):
    """读取 S03 生成的 bio_usr_{split}.json，预编码为模型输入。"""

    def __init__(
        self,
        data_path: str | Path,
        tokenizer,
        max_len: int,
        vocab: LabelVocab,
        samples: list[dict[str, Any]] | None = None,
    ):
        if samples is None:
            with open(data_path, "r", encoding="utf-8") as f:
                samples = json.load(f)
        self.raw_samples = samples
        self.items = [
            encode_sample(
                s["text"], s.get("da_labels", []), s["tags"], tokenizer, max_len, vocab
            )
            for s in samples
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]
