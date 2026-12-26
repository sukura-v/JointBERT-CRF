from pathlib import Path

import pytest

from preprocessing.load_data import SPLIT_STATS, load_all, load_dataset
from preprocessing.ontology import load_ontology
from preprocessing.annotation import annotate_turn, load_ontology as load_ont2

ROOT = Path(__file__).resolve().parent.parent


def test_load_dataset_official_counts():
    ds = load_all()
    assert set(ds) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        n_d = len(ds[split])
        n_u = sum(len(d["turns"]) for d in ds[split])
        assert n_d == SPLIT_STATS[split]["dialogues"]
        assert n_u == SPLIT_STATS[split]["utterances"]


def test_ontology_usr_shapes_match_comments():
    ont = load_ontology()
    assert len(ont["usr"]["da_labels"]) == 127
    assert len(ont["usr"]["bio_slot_types"]) == 53
    assert 1 + 2 * len(ont["usr"]["bio_slot_types"]) == 107

    # 官方 usr_da_voc.json 为 142 个四段式标签，去第 4 段后应与我们的 127 个标签完全相等
    import json

    official = json.loads((ROOT / "data/raw/usr_da_voc.json").read_text(encoding="utf-8"))
    official_3part = {"+".join(x.split("+")[:3]) for x in official}
    assert len(official) == 142
    assert official_3part == set(ont["usr"]["da_labels"])


def test_bio_samples_consistency():
    import json

    ont = load_ontology()
    valid_bio = {"O"} | {f"{p}-{t}" for t in ont["usr"]["bio_slot_types"] for p in ("B", "I")}
    valid_da = set(ont["usr"]["da_labels"])
    data = json.loads((ROOT / "data/processed/bio_usr_val.json").read_text(encoding="utf-8"))
    assert len(data) == 4229
    for s in data[:300]:
        assert len(s["tags"]) == len(s["text"])
        assert set(s["tags"]).issubset(valid_bio)
        assert set(s["da_labels"]).issubset(valid_da)
        for m in s["matched"]:
            assert s["text"][m["span"][0]: m["span"][1] + 1] == m["value"]
