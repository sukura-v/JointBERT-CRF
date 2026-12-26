# -*- coding: utf-8 -*-
"""独立评估 JointBERT-CRF（验证集 / 测试集），输出指标 JSON、预测明细、图表与 Markdown 评估报告。

用法：
    python evaluate.py --split all
    python evaluate.py --split test --threshold 0.5
"""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

from train import PROJECT_ROOT
from src.dataset import JointBertDataset, collate_batch
from src.evaluation import evaluate_model
from src.labels import LabelVocab
from src.metrics import per_label_f1
from src.model import build_model_from_checkpoint, JointBertCRF


def evaluate_split(
    split: str,
    model: JointBertCRF,
    tokenizer,
    vocab: LabelVocab,
    device: torch.device,
    batch_size: int,
    max_len: int,
    threshold: float,
    use_bf16: bool,
    out_dir: Path,
) -> tuple[dict, list[dict]]:
    data_path = PROJECT_ROOT / "data" / "processed" / f"bio_usr_{split}.json"
    ds = JointBertDataset(data_path, tokenizer, max_len, vocab)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=partial(collate_batch, pad_token_id=tokenizer.pad_token_id),
    )
    metrics, records = evaluate_model(
        model, loader, vocab, device, threshold=threshold, use_bf16=use_bf16
    )
    def to_mat(id_lists: list[list[int]]) -> list[list[int]]:
        mat = []
        for ids in id_lists:
            row = [0] * vocab.num_da
            for j in ids:
                row[j] = 1
            mat.append(row)
        return mat

    label_f1 = per_label_f1(
        to_mat([r["gold_intent_ids"] for r in records]),
        to_mat([r["pred_intent_ids"] for r in records]),
        vocab.da_labels,
    )
    # per_label_f1 按 f1 升序排列：前 15 最差，末尾 10 最好
    metrics["per_label_da_best10"] = label_f1[-10:][::-1]
    metrics["per_label_da_worst15"] = label_f1[:15]
    g_idx = [i for i, lbl in enumerate(vocab.da_labels) if lbl.startswith("General+")]
    yt_m, yp_m = to_mat([r["gold_intent_ids"] for r in records]), to_mat([r["pred_intent_ids"] for r in records])
    from src.metrics import multilabel_metrics
    metrics["general_micro_f1"] = multilabel_metrics(
        [[row[i] for i in g_idx] for row in yt_m],
        [[row[i] for i in g_idx] for row in yp_m],
    )["micro_f1"]

    for i, r in enumerate(records):
        r["dialogue_id"] = ds.raw_samples[i].get("dialogue_id")
        r["turn_id"] = ds.raw_samples[i].get("turn_id")
        r["da_exact"] = set(r["gold_da"]) == set(r["pred_da"])
        gs = {(e["start"], e["end"], e["slot_type"]) for e in r["gold_slots"]}
        ps = {(e["start"], e["end"], e["slot_type"]) for e in r["pred_slots"]}
        r["slot_exact"] = gs == ps

    (out_dir / f"{split}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(out_dir / f"{split}_predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print(
        f"[{split}] 样本={metrics['n_samples']} 阈值={threshold:.2f} | "
        f"DA micro-P/R/F1={metrics['da']['micro_p']:.4f}/{metrics['da']['micro_r']:.4f}/{metrics['da']['micro_f1']:.4f} "
        f"macro-F1={metrics['da']['macro_f1']:.4f} DA-EM={metrics['da']['exact_match']:.4f} | "
        f"Slot P/R/F1={metrics['slot']['entity_precision']:.4f}/{metrics['slot']['entity_recall']:.4f}/{metrics['slot']['entity_f1']:.4f} "
        f"Slot-EM={metrics['slot']['slot_exact_match']:.4f} Joint-EM={metrics['joint_exact_match']:.4f}",
        flush=True,
    )
    return metrics, records


def plot_domain_f1(metrics_by_split: dict[str, dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    for fname in ("msyh.ttc", "simhei.ttf"):
        fpath = Path("C:/Windows/Fonts") / fname
        if fpath.exists():
            font_manager.fontManager.addfont(str(fpath))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(fpath)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    split_names = list(metrics_by_split.keys())
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    keys_da = [("micro_p", "DA micro-P"), ("micro_r", "DA micro-R"), ("micro_f1", "DA micro-F1"), ("macro_f1", "DA macro-F1")]
    keys_slot = [("entity_precision", "Slot P"), ("entity_recall", "Slot R"), ("entity_f1", "Slot F1")]
    width = 0.8 / len(split_names)
    for k, (sname, m) in enumerate(zip(split_names, metrics_by_split.values())):
        offset = (k - (len(split_names) - 1) / 2) * width
        axes[0, 0].bar(np.arange(len(keys_da)) + offset, [m["da"][key] for key, _ in keys_da], width, label=sname)
        axes[0, 1].bar(np.arange(len(keys_slot)) + offset, [m["slot"][key] for key, _ in keys_slot], width, label=sname)
    axes[0, 0].set_xticks(range(len(keys_da)), [label for _, label in keys_da])
    axes[0, 0].set_ylim(0, 1.0)
    axes[0, 0].set_title("对话行为（多标签）整体指标")
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", alpha=0.3)

    axes[0, 1].set_xticks(range(len(keys_slot)), [label for _, label in keys_slot])
    axes[0, 1].set_ylim(0, 1.0)
    axes[0, 1].set_title("槽位抽取（实体级）整体指标")
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", alpha=0.3)

    last_split = split_names[-1]
    pd_stats = metrics_by_split[last_split]["per_domain"]
    # 只展示有槽位实体定义的业务领域（greet/bye/thank 为 General 子意图，不含槽位）
    doms = sorted(d for d in pd_stats if pd_stats[d]["slot"]["gold_entities"] > 0)
    da_dom = [pd_stats[d]["da"]["micro_f1"] if "da" in pd_stats[d] else 0.0 for d in doms]
    sl_dom = [pd_stats[d]["slot"]["entity_f1"] for d in doms]
    x = np.arange(len(doms))
    axes[1, 0].bar(x - 0.18, da_dom, 0.36, label="DA micro-F1")
    axes[1, 0].bar(x + 0.18, sl_dom, 0.36, label="Slot entity-F1")
    axes[1, 0].set_xticks(x, doms)
    axes[1, 0].set_ylim(0, 1.18)
    axes[1, 0].legend(loc="upper right", ncol=2, fontsize=8.5)
    axes[1, 0].set_title(f"{last_split} 分领域 F1 对比")
    axes[1, 0].legend()
    axes[1, 0].grid(axis="y", alpha=0.3)

    em_labels = ["DA-EM", "Slot-EM", "Joint-EM"]
    for k, (sname, m) in enumerate(zip(split_names, metrics_by_split.values())):
        vals = [m["da"]["exact_match"], m["slot"]["slot_exact_match"], m["joint_exact_match"]]
        axes[1, 1].bar(np.arange(3) + (k - (len(split_names) - 1) / 2) * width, vals, width, label=sname)
    axes[1, 1].set_xticks(range(3), em_labels)
    axes[1, 1].set_ylim(0, 1.0)
    axes[1, 1].set_title("完全匹配率（Exact Match）")
    axes[1, 1].legend()
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_slots(slots: list[dict]) -> str:
    if not slots:
        return "（无）"
    return "；".join(f"{s['slot_type']}={s['value']}" for s in slots)


def collect_error_cases(records: list[dict]) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = {
        "perfect_case": [],
        "slot_boundary_or_value_error": [],
        "unmatched_gold_value": [],
        "missing_da": [],
        "extra_da": [],
    }
    for r in records:
        if len(buckets["perfect_case"]) < 5 and r["da_exact"] and r["slot_exact"] and len(r["gold_slots"]) >= 2:
            buckets["perfect_case"].append(r)
        if len(buckets["slot_boundary_or_value_error"]) < 8 and r["gold_slots"] and r["pred_slots"] and not r["slot_exact"]:
            buckets["slot_boundary_or_value_error"].append(r)
        if len(buckets["unmatched_gold_value"]) < 8 and not r["gold_slots"] and any(x.startswith("Inform+") for x in r["gold_da"]):
            buckets["unmatched_gold_value"].append(r)
        gold_set, pred_set = set(r["gold_da"]), set(r["pred_da"])
        if len(buckets["missing_da"]) < 8 and gold_set - pred_set:
            buckets["missing_da"].append(dict(r, missing_da=sorted(gold_set - pred_set)))
        if len(buckets["extra_da"]) < 8 and pred_set - gold_set:
            buckets["extra_da"].append(dict(r, extra_da=sorted(pred_set - gold_set)))
    return buckets


def write_markdown_report(
    results: dict[str, dict], records_by_split: dict[str, list[dict]], out_dir: Path
) -> Path:
    lines: list[str] = ["# JointBERT-CRF 模型评估报告（自动生成）", ""]
    lines += [
        "| 划分 | 样本数 | 阈值 | DA micro-P | DA micro-R | DA micro-F1 | DA macro-F1 | DA-EM | Slot P | Slot R | Slot F1 | Slot-EM | Joint-EM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s, m in results.items():
        d, sl = m["da"], m["slot"]
        lines.append(
            f"| {s} | {m['n_samples']} | {m['threshold']:.2f} | {d['micro_p']:.4f} | {d['micro_r']:.4f} | {d['micro_f1']:.4f} | "
            f"{d['macro_f1']:.4f} | {d['exact_match']:.4f} | {sl['entity_precision']:.4f} | {sl['entity_recall']:.4f} | "
            f"{sl['entity_f1']:.4f} | {sl['slot_exact_match']:.4f} | {m['joint_exact_match']:.4f} |"
        )
    lines.append("")
    for s, m in results.items():
        lines += [
            f"## {s} 分领域指标", "",
            "| 领域 | DA micro-F1 | DA-EM | Slot entity-F1 | Slot-EM |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for dom in sorted(m["per_domain"]):
            st = m["per_domain"][dom]
            da_s = f"{st['da']['micro_f1']:.4f}" if "da" in st else "-"
            da_em = f"{st['da']['exact_match']:.4f}" if "da" in st else "-"
            lines.append(f"| {dom} | {da_s} | {da_em} | {st['slot']['entity_f1']:.4f} | {st['slot']['slot_exact_match']:.4f} |")
        lines.append("")
        lines += [
            f"## {s} 表现最弱的 15 个对话行为标签（按 F1 排序）", "",
            "| 标签 | 真实样本数 | P | R | F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for row in m["per_label_da_worst15"]:
            lines.append(f"| {row['label']} | {row['support']} | {row['p']:.4f} | {row['r']:.4f} | {row['f1']:.4f} |")
        lines.append("")

        cases = collect_error_cases(records_by_split[s])
        (out_dir / f"{s}_error_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
        lines += [f"## {s} 典型案例与误差分析", ""]
        titles = {
            "perfect_case": "预测完全正确的复杂样本",
            "slot_boundary_or_value_error": "槽位边界 / 取值抽取差异",
            "unmatched_gold_value": "金标准存在 Inform 行为但 S03 未定位到原文跨度（标签噪声来源）",
            "missing_da": "漏判的对话行为",
            "extra_da": "多判的对话行为",
        }
        for key, title in titles.items():
            lines += [f"### {title}", ""]
            for c in cases[key][:5]:
                lines.append(f"- **原句**：{c['text']}")
                if c.get("missing_da"):
                    lines.append(f"  - 漏判 DA：{c['missing_da']}")
                if c.get("extra_da"):
                    lines.append(f"  - 多判 DA：{c['extra_da']}")
                if key in ("slot_boundary_or_value_error", "unmatched_gold_value", "perfect_case"):
                    lines.append(f"  - 真实槽位：{_fmt_slots(c['gold_slots'])}")
                    lines.append(f"  - 预测槽位：{_fmt_slots(c['pred_slots'])}")
            lines.append("")

    path = out_dir / "metrics_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JointBERT-CRF")
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "checkpoints" / "best_model.pt"))
    parser.add_argument("--split", default="test", choices=["val", "test", "all"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=None, help="默认使用 checkpoint 内调优后的阈值")
    parser.add_argument("--results_dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = LabelVocab.from_dict(ckpt["label_vocab"])
    model = build_model_from_checkpoint(ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    use_bf16 = device.type == "cuda" and not args.fp32 and torch.cuda.is_bf16_supported()
    threshold = args.threshold if args.threshold is not None else float(ckpt.get("threshold", 0.5))

    tokenizer = BertTokenizerFast.from_pretrained(str(ckpt_path.parent))
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = ["val", "test"] if args.split == "all" else [args.split]
    results: dict[str, dict] = {}
    records_by_split: dict[str, list[dict]] = {}
    for s in splits:
        m, r = evaluate_split(
            s, model, tokenizer, vocab, device, args.batch_size, args.max_len,
            threshold, use_bf16, out_dir,
        )
        results[s] = m
        records_by_split[s] = r
    # 若磁盘上已有另一划分的评估产物，合并进总图与 Markdown 报告（不改动其原始 JSON 文件）
    for other in ("val", "test"):
        if other not in results and (out_dir / f"{other}_metrics.json").exists() and (out_dir / f"{other}_predictions.json").exists():
            results[other] = json.loads((out_dir / f"{other}_metrics.json").read_text(encoding="utf-8"))
            records_by_split[other] = json.loads((out_dir / f"{other}_predictions.json").read_text(encoding="utf-8"))
    results = {k: results[k] for k in ("val", "test") if k in results}
    plot_domain_f1(results, out_dir / "metrics_summary.png")
    report_path = write_markdown_report(results, records_by_split, out_dir)
    print(f"[报告] 已生成 {report_path}", flush=True)


if __name__ == "__main__":
    main()
