# -*- coding: utf-8 -*-
"""纯 PyTorch 实现的线性链条件随机场（CRF）层。

零第三方 CRF 依赖，包含：
- 前向算法（log-space 递推）计算配分函数 log Z(x)；
- 维特比（Viterbi）动态规划解码最优标签路径；
- 支持任意布尔 mask（补位位置不参与状态转移，序列长度按 mask 计数）。

约定：transitions[i, j] 表示从标签 i 转移到标签 j 的分数。
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


def _logsumexp(x: Tensor, dim: int) -> Tensor:
    return torch.logsumexp(x, dim=dim)


class CRFLayer(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def _prepare(self, emissions: Tensor, tags: Optional[Tensor], mask: Tensor):
        # 转为 float32 计算对数空间 DP，保证半精度训练下数值稳定
        emissions = emissions.float()
        mask = mask.bool()
        # 每个样本有效位置构成前缀（当前 collate 均为右侧补齐）
        lengths = mask.long().sum(dim=1)
        if tags is not None:
            tags = tags.clone().long()
            tags[~mask] = 0
        return emissions, tags, mask, lengths

    def nll_loss(self, emissions: Tensor, tags: Tensor, mask: Tensor) -> Tensor:
        """返回按 batch 内有效 token 数平均的负对数似然（per-token NLL）。"""
        return self.sequence_nll(emissions, tags, mask).sum() / mask.sum().clamp(min=1)

    def sequence_nll(self, emissions: Tensor, tags: Tensor, mask: Tensor) -> Tensor:
        emissions, tags, mask, lengths = self._prepare(emissions, tags, mask)
        log_norm = self._partition_function(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask, lengths)
        return log_norm - gold_score

    def _partition_function(self, emissions: Tensor, mask: Tensor) -> Tensor:
        batch_size, seq_len, num_tags = emissions.shape
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]  # (B, K)
        for t in range(1, seq_len):
            # (B, from_k, 1) + (1, from_k, to_k) -> (B, from_k, to_k) 沿 from_k 求和
            scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0)
            next_alpha = _logsumexp(scores, dim=1) + emissions[:, t]
            active = mask[:, t].unsqueeze(1)
            alpha = torch.where(active, next_alpha, alpha)
        alpha = alpha + self.end_transitions.unsqueeze(0)
        return _logsumexp(alpha, dim=1)

    def _score_sentence(
        self, emissions: Tensor, tags: Tensor, mask: Tensor, lengths: Tensor
    ) -> Tensor:
        batch_idx = torch.arange(emissions.size(0), device=emissions.device)
        scores = self.start_transitions[tags[:, 0]] + emissions[:, 0][batch_idx, tags[:, 0]]
        for t in range(1, emissions.size(1)):
            prev_tag = tags[:, t - 1]
            curr_tag = tags[:, t]
            emit_score = emissions[:, t][batch_idx, curr_tag]
            trans_score = self.transitions[prev_tag, curr_tag]
            active = mask[:, t]
            scores = scores + torch.where(active, emit_score + trans_score, torch.zeros_like(scores))
        last_indices = (lengths - 1).clamp(min=0)
        last_tags = tags[batch_idx, last_indices]
        last_tag_scores = self.end_transitions[last_tags]
        return scores + last_tag_scores

    def decode(self, emissions: Tensor, mask: Tensor) -> list[list[int]]:
        """批量向量化的维特比解码，返回每个样本去除补位后的标签编号列表。

        补齐时间步的后向指针设为恒等映射，保证反溯经过补齐段时不改变当前标签，
        因此无需任何逐步 GPU→CPU 同步即可得到每个样本精确的最优路径。
        """
        emissions = emissions.float()
        mask = mask.bool()
        bsz, seq_len, K = emissions.shape
        device = emissions.device
        scores = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        backpointers: list[Tensor] = []
        identity = torch.arange(K, device=device).unsqueeze(0).expand(bsz, -1)

        for t in range(1, seq_len):
            pair = scores.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, from, to)
            best_scores, best_prev = torch.max(pair, dim=1)
            next_scores = best_scores + emissions[:, t]
            active = mask[:, t].unsqueeze(1)
            scores = torch.where(active, next_scores, scores)
            best_prev = torch.where(active, best_prev, identity)
            backpointers.append(best_prev)

        cur = torch.argmax(scores + self.end_transitions.unsqueeze(0), dim=1)  # (B,)
        path = torch.empty((bsz, seq_len), dtype=torch.long, device=device)
        path[:, seq_len - 1] = cur
        for t in range(seq_len - 1, 0, -1):
            cur = backpointers[t - 1].gather(1, cur.unsqueeze(1)).squeeze(1)
            path[:, t - 1] = cur

        lengths = mask.long().sum(dim=1).tolist()
        path_cpu = path.cpu()
        return [path_cpu[b, :int(L)].tolist() for b, L in enumerate(lengths)]
