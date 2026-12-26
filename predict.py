# -*- coding: utf-8 -*-
"""推理 Demo：输入一句中文需求，输出对话行为（多标签）和槽位实体（含原文位置）。

用法：
    python predict.py --text "我想找一家人均消费100元左右、有SPA的酒店，顺便告诉我电话"
    python predict.py --interactive
    python predict.py            # 不带参数时跑内置示例
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import BertTokenizerFast

from train import PROJECT_ROOT, load_checkpoint_weights
from src.dataset import collate_batch, encode_sample
from src.evaluation import pred_token_entities
from src.labels import LabelVocab
from src.model import build_model_from_checkpoint, JointBertCRF

DEFAULT_SAMPLES = [
    "您好，我老妈想吃干炸素丸子，请帮我找一家评分是4.5分以上的有这道菜的餐馆。提供给我电话和周边酒店信息，谢了。",
    "我想找一家人均消费100元以内的中餐馆，最好有推荐菜的",
    "帮我订一个价格在300到500元之间、带室内游泳池的酒店，谢谢",
    "请问从北京大学到南站的地铁怎么去？",
]


@torch.no_grad()
def predict_text(
    model: JointBertCRF,
    tokenizer,
    vocab: LabelVocab,
    text: str,
    device: torch.device,
    max_len: int = 128,
    threshold: float = 0.5,
    use_bf16: bool = True,
) -> dict:
    model.eval()
    item = encode_sample(text, [], None, tokenizer, max_len, vocab)
    batch = collate_batch([item], pad_token_id=tokenizer.pad_token_id)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    probs = torch.sigmoid(out["intent_logits"][0].float()).cpu().tolist()
    valid_len = int(attention_mask[0].sum().item())
    if getattr(model, "use_crf", True):
        pred_ids = model.crf.decode(out["slot_emissions"], attention_mask)[0][:valid_len]
    else:
        pred_ids = out["slot_emissions"][0].argmax(dim=-1).cpu().tolist()[:valid_len]
    pred_tags_full = vocab.bio_names(pred_ids)
    offsets = [tuple(o) for o in item["offsets"]]

    intents = [
        {"label": vocab.id2da[i], "prob": round(float(probs[i]), 4)}
        for i in sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        if probs[i] >= threshold
    ]
    slots = pred_token_entities(pred_tags_full, offsets, text)
    return {"text": text, "threshold": threshold, "intents": intents, "slots": slots}


def main() -> None:
    parser = argparse.ArgumentParser(description="JointBERT-CRF 推理")
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "checkpoints" / "best_model.pt"))
    parser.add_argument("--text", action="append", help="要预测的句子，可多次传入")
    parser.add_argument("--interactive", action="store_true", help="交互模式，输入 q/quit 退出")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--save", default="", help="可选：把本次预测结果保存到指定 JSON 文件")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = LabelVocab.from_dict(ckpt["label_vocab"])
    model = build_model_from_checkpoint(ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    tokenizer = BertTokenizerFast.from_pretrained(str(ckpt_path.parent))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    threshold = args.threshold if args.threshold is not None else float(ckpt.get("threshold", 0.5))

    results = []

    def run_one(t: str) -> None:
        r = predict_text(model, tokenizer, vocab, t, device, args.max_len, threshold, use_bf16)
        results.append(r)
        print(f"\n输入：{t}")
        print("对话行为（意图）：" + (", ".join(f"{x['label']}({x['prob']:.2f})" for x in r["intents"]) or "无"))
        if r["slots"]:
            print("抽取槽位：")
            for s in r["slots"]:
                print(f"  - {s['slot_type']}: 「{s['value']}」 (字符区间 [{s['start']}, {s['end']}))")
        else:
            print("抽取槽位：无")

    if args.interactive:
        print("进入交互模式（输入 q 或 quit 退出）")
        while True:
            try:
                s = input("\n请输入需求 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if s.lower() in ("q", "quit", "exit"):
                break
            if s:
                run_one(s)
    else:
        texts = args.text if args.text else DEFAULT_SAMPLES
        for t in texts:
            run_one(t)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n预测结果已保存到 {args.save}")


if __name__ == "__main__":
    main()
