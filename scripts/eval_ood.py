# -*- coding: utf-8 -*-
"""用最终保存的 best_model.pt 在一组人工编写的分布外（OOD）新句式上做推理测试。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import BertTokenizerFast

from train import PROJECT_ROOT
from src.labels import LabelVocab
from src.model import build_model_from_checkpoint
from predict import predict_text

OOD_SENTENCES = [
    "麻烦帮我找一个门票在100元以下，适合玩半天的公园，另外我想知道周边有什么好吃的",
    "我老妈牙不好，推荐一家有包间、推荐菜清淡点的餐馆吧，人均别超过八十",
    "有没有离地铁站近、房间里有SPA和室内游泳池的五星级宾馆？预算600块钱",
    "今晚想去天安门看升旗，附近有便宜点的酒店吗？走路十分钟能到的那种",
    "从北京南站到颐和园坐地铁几号线？大概需要多长时间？",
    "我打车去机场，预算不限，只要车型宽敞干净就行，出发地点在望京SOHO",
    "不要辣不要吃鱼，给我推荐个适合三个人吃饭的地方，最好带免费停车位",
    "刚才说的那家酒店还有空房间吗？能不能把电话号码和详细地址发我一下",
]


def main() -> None:
    ckpt_path = PROJECT_ROOT / "checkpoints" / "best_model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = LabelVocab.from_dict(ckpt["label_vocab"])
    model = build_model_from_checkpoint(ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    tokenizer = BertTokenizerFast.from_pretrained(str(ckpt_path.parent))
    threshold = float(ckpt.get("threshold", 0.5))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    results = [
        predict_text(model, tokenizer, vocab, t, device, max_len=128, threshold=threshold, use_bf16=use_bf16)
        for t in OOD_SENTENCES
    ]
    out = PROJECT_ROOT / "results" / "ood_demo.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OOD 测试结果已保存：{out}")


if __name__ == "__main__":
    main()
