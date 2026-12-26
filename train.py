# -*- coding: utf-8 -*-
"""训练 JointBERT-CRF：联合优化 127 维多标签对话行为分类与 107 槽位 BIO-CRF。

用法示例：
    python train.py --epochs 3 --batch_size 32
"""

import argparse
import json
import math
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import JointBertDataset, collate_batch
from src.evaluation import evaluate_model, tune_intent_threshold
from src.labels import LabelVocab
from src.model import JointBertCRF


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_processed_data() -> None:
    processed = PROJECT_ROOT / "data" / "processed"
    needed = [processed / f"bio_usr_{s}.json" for s in ("train", "val", "test")]
    if (processed / "ontology.json").exists() and all(p.exists() for p in needed):
        # 兼容早期缺少 da_labels 字段的旧产物
        sample = json.loads(needed[0].read_text(encoding="utf-8"))[0]
        if "da_labels" in sample:
            return
    print("[数据] 预处理产物缺失或版本过旧，自动运行 S01–S03 ...", flush=True)
    from preprocessing.ontology import build_all, save_ontology
    from preprocessing.annotation import build_bio_split, save_split

    save_ontology(build_all())
    for split in ("train", "val", "test"):
        save_split(build_bio_split(split), split)


def build_optimizer(model: JointBertCRF, lr_bert: float, lr_head: float, weight_decay: float) -> AdamW:
    decay_params, nodecay_params = [], []
    head_params = []
    bert_param_ids = {id(p) for p in model.bert.parameters()}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) not in bert_param_ids:
            head_params.append(param)
        elif name.endswith(".bias") or "LayerNorm.weight" in name or "layer_norm.weight" in name:
            nodecay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "lr": lr_bert, "weight_decay": weight_decay},
        {"params": nodecay_params, "lr": lr_bert, "weight_decay": 0.0},
        {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
    ]
    return AdamW(groups)


def make_scheduler(optimizer, total_steps: int, warmup_ratio: float) -> LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = max(0, total_steps - step)
        return max(0.0, remaining / float(max(1, total_steps - warmup_steps)))

    return LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    path: Path,
    model: JointBertCRF,
    vocab: LabelVocab,
    epoch: int,
    threshold: float,
    val_metrics: dict | None = None,
    args: argparse.Namespace | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **model.checkpoint_config(),
        "model_state_dict": model.state_dict(),
        "label_vocab": vocab.to_dict(),
        "epoch": epoch,
        "threshold": threshold,
        "val_metrics": val_metrics,
        "train_args": vars(args) if args is not None else None,
    }
    torch.save(payload, path)


def load_checkpoint_weights(model: JointBertCRF, ckpt_path: Path, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    return ckpt


def plot_training_curves(history: list[dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Total loss")
    axes[0].plot(epochs, [h["train_da_loss"] for h in history], marker="s", label="DA BCE loss")
    axes[0].plot(epochs, [h["train_slot_loss"] for h in history], marker="^", label="Slot CRF loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_da_micro_f1"] for h in history], marker="o", label="Val DA micro-F1")
    axes[1].plot(epochs, [h["val_slot_entity_f1"] for h in history], marker="s", label="Val Slot entity-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_title("Validation F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train JointBERT-CRF on CrossWOZ (usr)")
    parser.add_argument("--model_name_or_path", default=str(PROJECT_ROOT / "models" / "bert-base-chinese"))
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "checkpoints"))
    parser.add_argument("--results_dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--lr_bert", type=float, default=3e-5)
    parser.add_argument("--lr_head", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--da_loss_weight", type=float, default=1.0)
    parser.add_argument("--slot_loss_weight", type=float, default=1.0)
    parser.add_argument("--no_crf", action="store_true", help="消融实验：槽位头不使用 CRF，退化为逐位置 Softmax")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tune_threshold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_steps", type=int, default=50)
    parser.add_argument("--max_train_samples", type=int, default=0, help=">0 时只取前 N 条训练样本（用于冒烟测试）")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--fp32", action="store_true", help="关闭 bf16 混合精度")
    args = parser.parse_args()

    ensure_processed_data()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and not args.fp32 and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.output_dir)
    res_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.model_name_or_path
    if Path(model_path).is_dir():
        pass
    elif (PROJECT_ROOT / model_path).is_dir():
        model_path = str((PROJECT_ROOT / model_path).resolve())
    else:
        model_path = "bert-base-chinese"

    print(f"[环境] device={device} bf16={use_bf16} model={model_path}", flush=True)
    tokenizer = BertTokenizerFast.from_pretrained(model_path)
    tokenizer.save_pretrained(out_dir)
    vocab = LabelVocab.from_ontology()
    vocab.save(out_dir / "label_maps.json")
    print(f"[标签] DA 标签 {vocab.num_da} 个，BIO 标签 {vocab.num_bio} 个", flush=True)

    data_dir = PROJECT_ROOT / "data" / "processed"
    t0 = time.time()
    train_ds = JointBertDataset(data_dir / "bio_usr_train.json", tokenizer, args.max_len, vocab)
    val_ds = JointBertDataset(data_dir / "bio_usr_val.json", tokenizer, args.max_len, vocab)
    if args.max_train_samples > 0:
        train_ds.raw_samples = train_ds.raw_samples[: args.max_train_samples]
        train_ds.items = train_ds.items[: args.max_train_samples]
    print(f"[数据] train={len(train_ds)} val={len(val_ds)} 编码耗时 {time.time() - t0:.1f}s", flush=True)

    pad_id = tokenizer.pad_token_id
    collate = partial(collate_batch, pad_token_id=pad_id)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    model = JointBertCRF(
        model_path, num_intents=vocab.num_da, num_bio=vocab.num_bio,
        dropout=args.dropout, use_crf=not args.no_crf,
    ).to(device)
    optimizer = build_optimizer(model, args.lr_bert, args.lr_head, args.weight_decay)
    total_steps = max(1, math.ceil(len(train_loader)) * args.epochs)
    scheduler = make_scheduler(optimizer, total_steps, args.warmup_ratio)

    best_score = -1.0
    best_epoch = -1
    history: list[dict] = []
    best_ckpt_path = out_dir / "best_model.pt"
    global_step = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        sum_loss = sum_da = sum_slot = 0.0
        n_batches = 0
        ep_start = time.time()
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            intent_labels = batch["intent_labels"].to(device, non_blocking=True)
            slot_labels = batch["slot_labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    input_ids=input_ids, attention_mask=attention_mask,
                    intent_labels=intent_labels, slot_labels=slot_labels,
                    da_loss_weight=args.da_loss_weight, slot_loss_weight=args.slot_loss_weight,
                )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1
            n_batches += 1
            sum_loss += float(out["loss"].item())
            sum_da += float(out["da_loss"].item())
            sum_slot += float(out["slot_loss"].item())

            if step % args.log_steps == 0 or step == len(train_loader):
                avg_l = sum_loss / n_batches
                avg_da = sum_da / n_batches
                avg_sl = sum_slot / n_batches
                elapsed = time.time() - ep_start
                eta = elapsed / step * (len(train_loader) - step)
                print(
                    f"[Epoch {epoch}/{args.epochs}] step {step}/{len(train_loader)} "
                    f"loss={avg_l:.4f} (da={avg_da:.4f}, slot={avg_sl:.4f}) "
                    f"lr={scheduler.get_last_lr()[0]:.2e} it/s={step / max(elapsed, 1e-6):.2f} ETA={eta:.0f}s",
                    flush=True,
                )

        val_metrics, _ = evaluate_model(
            model, val_loader, vocab, device,
            threshold=args.threshold, use_bf16=use_bf16,
        )
        score = val_metrics["joint_score"]
        row = {
            "epoch": epoch,
            "train_loss": sum_loss / max(1, n_batches),
            "train_da_loss": sum_da / max(1, n_batches),
            "train_slot_loss": sum_slot / max(1, n_batches),
            "val_da_micro_f1": val_metrics["da"]["micro_f1"],
            "val_da_macro_f1": val_metrics["da"]["macro_f1"],
            "val_da_exact_match": val_metrics["da"]["exact_match"],
            "val_slot_entity_f1": val_metrics["slot"]["entity_f1"],
            "val_slot_exact_match": val_metrics["slot"]["slot_exact_match"],
            "val_joint_score": score,
            "epoch_seconds": round(time.time() - ep_start, 1),
        }
        history.append(row)
        print(
            f"[验证] Epoch {epoch}: DA micro-F1={row['val_da_micro_f1']:.4f} "
            f"macro-F1={row['val_da_macro_f1']:.4f} Slot entity-F1={row['val_slot_entity_f1']:.4f} "
            f"joint={score:.4f} 耗时={row['epoch_seconds']:.0f}s",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            save_checkpoint(
                best_ckpt_path, model, vocab, epoch, args.threshold, val_metrics, args
            )
            print(f"[保存] 新的最佳模型 -> {best_ckpt_path} (joint={score:.4f})", flush=True)

        summary = {
            "args": vars(args),
            "best_epoch": best_epoch,
            "best_val_joint_score": best_score,
            "history": history,
            "train_time_seconds": round(time.time() - start_time, 1),
        }
        (res_dir / "train_history.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    save_checkpoint(out_dir / "last_model.pt", model, vocab, args.epochs, args.threshold, None, args)

    # 恢复最佳模型并在验证集上微调意图阈值
    ckpt = load_checkpoint_weights(model, best_ckpt_path, device)
    best_th = ckpt.get("threshold", args.threshold)
    if args.tune_threshold:
        best_th, best_th_f1 = tune_intent_threshold(model, val_loader, vocab, device, use_bf16)
        print(f"[阈值调优] 验证集最佳意图阈值 {best_th:.2f}，对应 DA micro-F1={best_th_f1:.4f}", flush=True)

    best_val_metrics, _ = evaluate_model(
        model, val_loader, vocab, device, threshold=best_th, use_bf16=use_bf16
    )
    save_checkpoint(
        best_ckpt_path, model, vocab, best_epoch, best_th, best_val_metrics, args
    )
    best_val_summary = {
        "best_epoch": best_epoch,
        "best_threshold": best_th,
        "val_metrics": best_val_metrics,
        "train_time_seconds": round(time.time() - start_time, 1),
    }
    (res_dir / "best_val_summary.json").write_text(
        json.dumps(best_val_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_training_curves(history, res_dir / "training_curves.png")
    print(
        f"[完成] 最佳 Epoch={best_epoch} 阈值={best_th:.2f} "
        f"Val DA micro-F1={best_val_metrics['da']['micro_f1']:.4f} "
        f"Slot F1={best_val_metrics['slot']['entity_f1']:.4f} "
        f"总耗时 {(time.time() - start_time) / 60:.1f} 分钟",
        flush=True,
    )


if __name__ == "__main__":
    main()
