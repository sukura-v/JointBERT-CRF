# -*- coding: utf-8 -*-
"""标签词表映射：127 个对话行为标签 + 107 个 BIO 槽位标签（usr 侧）。"""

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONTOLOGY_PATH = PROJECT_ROOT / "data" / "processed" / "ontology.json"


class LabelVocab:
    """固定映射关系，保证训练、保存模型与推理解码一致。"""

    def __init__(self, da_labels: list[str], bio_tags: list[str]):
        self.da_labels = list(da_labels)
        self.bio_tags = list(bio_tags)
        self.da2id = {lbl: i for i, lbl in enumerate(self.da_labels)}
        self.bio2id = {tag: i for i, tag in enumerate(self.bio_tags)}
        self.id2da = {i: lbl for i, lbl in enumerate(self.da_labels)}
        self.id2bio = {i: tag for i, tag in enumerate(self.bio_tags)}
        self.o_tag_id = self.bio2id["O"]

    @property
    def num_da(self) -> int:
        return len(self.da_labels)

    @property
    def num_bio(self) -> int:
        return len(self.bio_tags)

    @classmethod
    def from_ontology(cls, path: str | Path = DEFAULT_ONTOLOGY_PATH) -> "LabelVocab":
        with open(path, "r", encoding="utf-8") as f:
            ont = json.load(f)
        da_labels = sorted(ont["usr"]["da_labels"])
        bio_types = sorted(ont["usr"]["bio_slot_types"])
        bio_tags = ["O"] + [f"{p}-{t}" for t in bio_types for p in ("B", "I")]
        return cls(da_labels, bio_tags)

    def to_multi_hot(self, labels: list[str]) -> list[float]:
        vec = [0.0] * self.num_da
        for lbl in labels:
            if lbl in self.da2id:
                vec[self.da2id[lbl]] = 1.0
        return vec

    def da_ids_from_names(self, names: list[str]) -> list[int]:
        return sorted({self.da2id[n] for n in names if n in self.da2id})

    def bio_ids(self, tags: list[str]) -> list[int]:
        return [self.bio2id.get(t, self.o_tag_id) for t in tags]

    def bio_names(self, ids: list[int]) -> list[str]:
        return [self.id2bio.get(i, "O") for i in ids]

    def to_dict(self) -> dict[str, Any]:
        return {"da_labels": self.da_labels, "bio_tags": self.bio_tags}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LabelVocab":
        return cls(data["da_labels"], data["bio_tags"])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LabelVocab":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
