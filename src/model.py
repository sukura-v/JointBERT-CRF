# -*- coding: utf-8 -*-
"""JointBERT-CRF 模型定义（S05 BERT + S06 多标签意图头 + S07 槽位 CRF 头）。

维度对应（batch=16 示例）：
- h_all:      (16, T, 768)
- h_CLS:      (16, 768)
- intent_logits:  (16, 127)  -> Sigmoid 后 >= 阈值记为 1
- slot_emissions: (16, T, 107) -> 交给 CRF 做序列标注（非激活态发射分数）

总损失：L = w_da * BCEWithLogits(intent_logits, intent_labels)
            + w_slot * CRF_NLL(slot_emissions, slot_labels, mask)（按有效 token 平均）
"""

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import BertConfig, BertModel

from .crf import CRFLayer
from .labels import LabelVocab


class JointBertCRF(nn.Module):
    def __init__(
        self,
        bert_model_name_or_path: str,
        num_intents: int = 127,
        num_bio: int = 107,
        dropout: float = 0.1,
        bert_config: Optional[BertConfig] = None,
        pretrained: bool = True,
        use_crf: bool = True,
    ):
        super().__init__()
        self.bert_model_name_or_path = str(bert_model_name_or_path)
        # 禁用 transformers 5.x 默认的远程 hub 自定义算子内核（ kernels-community ），使用标准 PyTorch 算子
        if bert_config is not None:
            bert_config.use_kernels = False
            self.bert = BertModel(bert_config)
        elif pretrained:
            self.bert = BertModel.from_pretrained(bert_model_name_or_path, use_kernels=False)
        else:
            cfg = BertConfig.from_pretrained(bert_model_name_or_path)
            cfg.use_kernels = False
            self.bert = BertModel(cfg)
        self.bert.config.use_kernels = False

        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_classifier = nn.Linear(hidden_size, num_intents)
        self.slot_classifier = nn.Linear(hidden_size, num_bio)
        self.crf = CRFLayer(num_bio)
        self.num_intents = num_intents
        self.num_bio = num_bio
        self.use_crf = use_crf

    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> tuple[Tensor, Tensor]:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h_all = outputs.last_hidden_state  # (B, T, H)
        h_cls = h_all[:, 0]               # (B, H)
        return h_cls, h_all

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        intent_labels: Optional[Tensor] = None,
        slot_labels: Optional[Tensor] = None,
        da_loss_weight: float = 1.0,
        slot_loss_weight: float = 1.0,
    ) -> dict[str, Optional[Tensor]]:
        h_cls, h_all = self.encode(input_ids, attention_mask)
        intent_logits = self.intent_classifier(self.dropout(h_cls))   # (B, 127)
        slot_emissions = self.slot_classifier(self.dropout(h_all))    # (B, T, 107)

        da_loss = None
        slot_loss = None
        loss = None
        if intent_labels is not None:
            da_loss = F.binary_cross_entropy_with_logits(
                intent_logits.float(), intent_labels.float()
            )
            loss = da_loss_weight * da_loss
        if slot_labels is not None:
            if self.use_crf:
                safe_labels = slot_labels.clone()
                valid_mask = slot_labels != -100
                safe_labels[~valid_mask] = 0
                slot_loss = self.crf.nll_loss(slot_emissions, safe_labels, valid_mask)
            else:
                # 消融模式：不使用 CRF 转移约束，退化为逐 token Softmax 分类
                slot_loss = F.cross_entropy(
                    slot_emissions.reshape(-1, self.num_bio).float(),
                    slot_labels.reshape(-1),
                    ignore_index=-100,
                )
            loss = slot_loss_weight * slot_loss if loss is None else loss + slot_loss_weight * slot_loss

        return {
            "loss": loss,
            "da_loss": da_loss,
            "slot_loss": slot_loss,
            "intent_logits": intent_logits,
            "slot_emissions": slot_emissions,
        }

    def checkpoint_config(self) -> dict[str, Any]:
        return {
            "bert_model_name_or_path": self.bert_model_name_or_path,
            "bert_config": self.bert.config.to_dict(),
            "num_intents": self.num_intents,
            "num_bio": self.num_bio,
            "use_crf": self.use_crf,
        }


def build_model_from_checkpoint(ckpt: dict[str, Any]) -> JointBertCRF:
    bert_config = BertConfig.from_dict(ckpt["bert_config"])
    model = JointBertCRF(
        ckpt.get("bert_model_name_or_path", "bert-base-chinese"),
        num_intents=ckpt.get("num_intents", 127),
        num_bio=ckpt.get("num_bio", 107),
        bert_config=bert_config,
        use_crf=ckpt.get("use_crf", True),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model
