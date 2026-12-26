import itertools
import math

import torch

from src.crf import CRFLayer


def brute_force(emissions, tags, mask, crf):
    """单条未补齐序列暴力枚举所有路径计算 log Z 与 gold score。"""
    T, K = emissions.shape
    logz = -1e9
    gold_score = -1e9
    best_path = None
    best_score = -1e9
    for path in itertools.product(range(K), repeat=T):
        s = crf.start_transitions[path[0]].item() + emissions[0, path[0]].item()
        for t in range(1, T):
            s += emissions[t, path[t]].item() + crf.transitions[path[t - 1], path[t]].item()
        s += crf.end_transitions[path[-1]].item()
        # log add exp
        m = max(logz, s)
        logz = m + math.log(math.exp(logz - m) + math.exp(s - m)) if logz > -1e8 else s
        if s > best_score:
            best_score = s
            best_path = list(path)
        gt = tags[:T].tolist()
        if list(path) == gt:
            gold_score = s
    return logz, gold_score, best_path, best_score


def test_crf_matches_brute_force_and_viterbi():
    torch.manual_seed(0)
    K, T = 3, 4
    crf = CRFLayer(K)
    emissions = torch.randn(1, T, K)
    tags = torch.tensor([[0, 2, 1, 2]])
    mask = torch.ones(1, T, dtype=torch.bool)

    logz, gold_score, best_path, best_score = brute_force(emissions[0], tags[0], mask[0], crf)
    seq_nll = crf.sequence_nll(emissions, tags, mask)
    assert abs(seq_nll.item() - (logz - gold_score)) < 1e-4

    decoded = crf.decode(emissions, mask)
    assert decoded == [best_path]
    # 验证解码路径确实是分数最高的路径
    p = decoded[0]
    score = crf.start_transitions[p[0]] + emissions[0, 0, p[0]] + crf.end_transitions[p[-1]]
    for t in range(1, T):
        score = score + emissions[0, t, p[t]] + crf.transitions[p[t - 1], p[t]]
    assert abs(score.item() - best_score) < 1e-4


def test_crf_padding_invariance_and_gradients():
    torch.manual_seed(1)
    K = 4
    crf = CRFLayer(K)
    e_short = torch.randn(1, 3, K, requires_grad=True)
    e_pad = torch.cat([e_short, torch.randn(1, 2, K)], dim=1)
    tag_short = torch.tensor([[1, 2, 3]])
    tag_pad = torch.tensor([[1, 2, 3, 0, 0]])
    mask = torch.tensor([[True, True, True, False, False]])

    nll_short = crf.nll_loss(e_short, tag_short, torch.ones(1, 3, dtype=torch.bool))
    nll_pad = crf.nll_loss(e_pad, tag_pad, mask)
    assert abs(nll_short.item() - nll_pad.item()) < 1e-5
    dec = crf.decode(e_pad, mask)
    assert len(dec[0]) == 3

    nll_pad.backward()
    assert e_short.grad is not None and torch.isfinite(e_short.grad).all()
    assert crf.transitions.grad is not None and torch.isfinite(crf.transitions.grad).all()


def test_vectorized_decode_random_padded_lengths():
    torch.manual_seed(7)
    K = 4
    crf = CRFLayer(K)
    for _ in range(15):
        T = 6
        lengths = [3, 6, 4, 2]
        e = torch.randn(len(lengths), T, K)
        mask = torch.arange(T).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
        decoded = crf.decode(e, mask)
        for b, L in enumerate(lengths):
            # 与单条无补齐序列暴力枚举对比
            logz, gold_s, best_p, best_s = brute_force(e[b, :L], torch.zeros(L, dtype=torch.long), None, crf)
            assert decoded[b] == best_p
