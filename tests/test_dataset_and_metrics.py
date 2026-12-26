from pathlib import Path

import torch
from transformers import BertTokenizerFast

from src.dataset import collate_batch, encode_sample
from src.labels import LabelVocab
from src.metrics import bio_entities, bio_metrics, multilabel_metrics

ROOT = Path(__file__).resolve().parent.parent


def get_tokenizer():
    local = ROOT / "models" / "bert-base-chinese"
    return BertTokenizerFast.from_pretrained(str(local if local.exists() else "bert-base-chinese"))


def test_encode_and_collate_shapes():
    tok = get_tokenizer()
    vocab = LabelVocab.from_ontology()
    text = "门票免费"
    char_tags = ["O", "O", "B-景点-门票", "I-景点-门票"]
    item = encode_sample(text, ["Inform+景点+门票"], char_tags, tok, 32, vocab)
    assert len(item["slot_labels"]) == len(item["input_ids"]) == len(item["offsets"])
    assert item["slot_labels"][0] == vocab.o_tag_id  # [CLS]
    assert sum(item["intent_labels"]) == 1.0

    # 超长补齐对齐测试
    item2 = encode_sample("你好", [], ["O", "O"], tok, 32, vocab)
    batch = collate_batch([item, item2], pad_token_id=tok.pad_token_id)
    T = batch["input_ids"].shape[1]
    assert batch["intent_labels"].shape == (2, 127)
    assert batch["slot_labels"].shape == (2, T)
    assert torch.all(batch["slot_labels"][1, batch["attention_mask"][1] == 0] == -100)
    assert torch.all(batch["slot_labels"][batch["attention_mask"] == 0] == -100)


def test_subword_continuation_b_to_i():
    tok = get_tokenizer()
    vocab = LabelVocab.from_ontology()
    # 选择一个在 vocab 中不存在、会被切成多个子词的英文串
    word = "abcdefgh"
    text = f"喜欢{word}酒店"
    char_tags = ["O", "O"] + ["B-酒店-名称"] * len(word) + ["O", "O"]
    item = encode_sample(text, [], char_tags, tok, 64, vocab)
    tags = vocab.bio_names(item["slot_labels"])
    # 中间实体的非 O 标签只允许一个 B-（若该词被拆为多个子词，其余为 I-）
    ent_tags = [t for t in tags if t != "O"]
    assert ent_tags.count("B-酒店-名称") == 1


def test_metrics_against_seqeval():
    from seqeval.metrics import f1_score as seqeval_f1

    gold = [["O", "B-景点-门票", "I-景点-门票", "O"], ["B-酒店-名称", "O"]]
    pred = [["O", "B-景点-门票", "I-景点-门票", "O"], ["B-酒店-名称", "B-酒店-名称"]]
    ours = bio_metrics(gold, pred)["entity_f1"]
    ref = seqeval_f1(gold, pred, average="micro")
    assert abs(ours - ref) < 1e-8
    assert bio_entities(["O", "I-餐馆-名称", "I-餐馆-名称", "O"]) == {(1, 3, "餐馆-名称")}

    ml = multilabel_metrics([[1, 0, 1]], [[1, 1, 0]])
    assert ml["micro_p"] == 0.5 and ml["micro_r"] == 0.5 and abs(ml["micro_f1"] - 0.5) < 1e-9
