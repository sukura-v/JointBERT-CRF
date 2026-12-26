import torch
from transformers import BertConfig

from src.model import JointBertCRF, build_model_from_checkpoint


def make_tiny_model():
    cfg = BertConfig(
        vocab_size=500,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    return JointBertCRF("tiny-random", num_intents=12, num_bio=9, bert_config=cfg)


def test_forward_backward_and_checkpoint_roundtrip():
    torch.manual_seed(0)
    model = make_tiny_model()
    input_ids = torch.randint(1, 500, (3, 10))
    attention_mask = torch.ones(3, 10, dtype=torch.long)
    intent_labels = (torch.rand(3, 12) > 0.8).float()
    slot_labels = torch.randint(0, 9, (3, 10))
    slot_labels[0, 8:] = -100
    attention_mask[0, 8:] = 0

    out = model(
        input_ids, attention_mask,
        intent_labels=intent_labels, slot_labels=slot_labels,
    )
    assert out["intent_logits"].shape == (3, 12)
    assert out["slot_emissions"].shape == (3, 10, 9)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    for param in (
        model.bert.embeddings.word_embeddings.weight,
        model.intent_classifier.weight,
        model.slot_classifier.weight,
        model.crf.transitions,
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all()

    ckpt = {**model.checkpoint_config(), "model_state_dict": model.state_dict(), "threshold": 0.45}
    model2 = build_model_from_checkpoint(ckpt)
    model.eval()
    model2.eval()
    with torch.no_grad():
        o1 = model(input_ids, attention_mask)
        o2 = model2(input_ids, attention_mask)
    assert torch.allclose(o1["intent_logits"], o2["intent_logits"], atol=1e-5)
    assert torch.allclose(o1["slot_emissions"], o2["slot_emissions"], atol=1e-5)


def test_softmax_ablation_branch():
    cfg = BertConfig(
        vocab_size=100, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
    )
    model = JointBertCRF("tiny", num_intents=5, num_bio=7, bert_config=cfg, use_crf=False)
    assert model.use_crf is False
    input_ids = torch.randint(1, 100, (2, 8))
    attention_mask = torch.ones(2, 8, dtype=torch.long)
    slot_labels = torch.randint(0, 7, (2, 8))
    slot_labels[:, 6:] = -100
    out = model(input_ids, attention_mask, slot_labels=slot_labels)
    assert out["slot_loss"].ndim == 0 and torch.isfinite(out["slot_loss"])
    out["loss"].backward()
    assert model.crf.transitions.grad is None  # 未走 CRF 分支
