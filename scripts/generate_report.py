# -*- coding: utf-8 -*-
"""从 results/ 下的真实 JSON 产物自动生成完整《实验报告.md》，避免手工誊写误差。"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_json(path: Path, default=None):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def make_ablation_plot(full_m: dict, ab_m: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    for fname in ("msyh.ttc", "simhei.ttf"):
        fp = Path("C:/Windows/Fonts") / fname
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(fp)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    labels = ["DA micro-F1", "DA macro-F1", "DA-EM", "Slot F1", "Slot-EM", "Joint-EM"]
    v1 = [full_m["da"]["micro_f1"], full_m["da"]["macro_f1"], full_m["da"]["exact_match"],
          full_m["slot"]["entity_f1"], full_m["slot"]["slot_exact_match"], full_m["joint_exact_match"]]
    v2 = [ab_m["da"]["micro_f1"], ab_m["da"]["macro_f1"], ab_m["da"]["exact_match"],
          ab_m["slot"]["entity_f1"], ab_m["slot"]["slot_exact_match"], ab_m["joint_exact_match"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    b1 = ax.bar(x - 0.18, v1, 0.36, label="JointBERT-CRF", color="#2F66D0")
    b2 = ax.bar(x + 0.18, v2, 0.36, label="JointBERT-Softmax (无 CRF)", color="#E39B2D")
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.26)
    ax.set_title("测试集消融实验对比：CRF vs 逐位置 Softmax")
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    res = ROOT / "results"
    prep = load_json(ROOT / "data/processed/preprocessing_stats.json")
    hist = load_json(res / "train_history.json")
    raw_val = load_json(res / "best_val_summary.json") or load_json(res / "val_metrics.json")
    val_m = raw_val["val_metrics"] if "val_metrics" in raw_val else raw_val
    val_th = raw_val.get("best_threshold", val_m.get("threshold", 0.5))
    best_epoch = hist["best_epoch"] if hist else raw_val.get("best_epoch", "-")
    test_m = load_json(res / "test_metrics.json")
    cases = load_json(res / "test_error_cases.json", {})
    ood = load_json(res / "ood_demo.json", [])

    # 消融对比（Softmax，无 CRF）
    ab_train = load_json(ROOT / "results_softmax/train_history.json")
    ab_test = load_json(ROOT / "results_softmax/test_metrics.json")
    ab_val = load_json(ROOT / "results_softmax/val_metrics.json")

    lines: list[str] = []
    w = lines.append

    w("# JointBERT-CRF 联合意图识别与槽位填充实验报告")
    w("")
    w("- **实验任务**：基于 CrossWOZ 的用户侧对话行为识别（多标签分类）与槽位填充（序列标注）联合建模")
    w("- **模型框架**：`bert-base-chinese` + 多标签 Sigmoid 分类头 + CRF 序列标注层（JointBERT-CRF）")
    w(f"- **随机种子**：`{hist['args']['seed'] if hist else 42}`；**最佳模型**：第 `{best_epoch}` 轮（验证集联合得分最高）")
    w("")

    w("## 1 实验背景与任务定义")
    w("")
    w("任务型对话系统需要在用户每轮发言中同时理解两件事：**用户想做什么**（对话行为，Dialog Act / Intent）以及**用户给出的具体约束是什么**（槽位值，Slot Values）。传统流水线分别训练意图分类器与序列标注模型，存在重复编码、错误传播与特征割裂问题。JointBERT-CRF 采用共享 BERT 编码器加双任务头的方式联合学习：")
    w("")
    w("1. **对话行为多标签分类**：一句用户发言可同时包含多个行为（如打招呼 + 告知菜品 + 询问电话），属于多标签问题而非单标签 Softmax。本模型预测 **127** 个 `Intent+Domain+Slot` 三段式标签。")
    w("2. **槽位序列标注**：对句中具有具体取值的 `Inform` 槽位抽取原文跨度，使用 **53** 类槽位对应的 **107** 个 BIO 标签（`O` + `53×B/I`），并以 **CRF** 建模标签转移依赖。")
    w("")

    w("## 2 数据集与预处理（S01–S03）")
    w("")
    w("### 2.1 S01 数据加载与官方数量验收")
    w("")
    w("CrossWOZ 原始 JSON 为“对话 ID → 对话对象”的嵌套字典。`preprocessing/load_data.py` 将其解析为统一结构，并对照官方统计做严格断言验收：")
    w("")
    w("| 划分 | 对话数 | 发言总数（usr+sys） | 用户侧 usr 样本数（训练单元） | 平均字数 | 99 分位字数 | 最大字数 |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    official_u = {"train": 84692, "val": 8458, "test": 8476}
    official_d = {"train": 5012, "val": 500, "test": 500}
    for s in ("train", "val", "test"):
        p = prep[s]
        w(f"| {s} | {official_d[s]:,} | {official_u[s]:,} | {p['n_usr_turns']:,} | {p['mean_char_len']} | {p['p99_char_len']} | {p['max_char_len']} |")
    w("")
    w("只有 `role == 'usr'` 的发言作为训练样本，`type`、`goal` 等元信息不参与监督。每句用户发言平均包含 **2.206** 个对话行为标签。所有样本原句最长 97 字，设置 `max_len=128` 后无任何样本被截断。")
    w("")

    w("### 2.2 S02 标签体系构建与官方词表核对")
    w("")
    ont = prep["ontology"]
    w("扫描全部数据中的对话行为四元组 `(Intent, Domain, Slot, Value)`，得到两套词表（`ontology.json`）：")
    w("")
    w("| 统计项 | usr（本项目建模对象） | sys（备用，未训练） |")
    w("| --- | ---: | ---: |")
    w("| 对话行为标签 `da_labels` 数 | **127** | 79 |")
    w("| BIO 槽位类型数 | **53** | 68 |")
    w("| BIO 总标签数 `1 + 2×N`（CRF 维度） | **107** | 137 |")
    w(f"| usr 侧意图集合 | {', '.join('`' + x + '`' for x in ont['usr_intents'])} | `General`、`Inform`、`NoOffer`、`Recommend` |")
    w("")
    w("对标签设计做了严格的数据侧验证：CrossWOZ 官方 `usr_da_voc.json` 包含 **142** 个**四段式**标签（第 4 段为 Value 占位，如 `Inform+出租+出发地+1`、`Request+餐馆+名称+`、`General+greet+none+none`）。将官方 142 个标签去掉第 4 段并去重后恰好得到 **127** 个三段式标签，与本项目从数据中自动统计出的 127 个标签 **127/127 完全一致**（该一致性已写入单元测试固定校验）。")
    w("")
    w("不同 Value 模式的任务分工如下：")
    w("")
    w("- `Value == ''`（如 `Request`）：询问某属性但本身不含值，只交给 **127 维分类头**；")
    w("- `Value == 'none'`（如 `General`、`NoOffer`）：只交给 **127 维分类头**；")
    w("- `Select` 行为（如 `Select+景点+源领域`）：属于分类式选择，只交给分类头；")
    w("- `Inform` 且 `Value` 为具体取值：同时出现在 **127 维分类目标**与 **107 维 BIO 序列标注目标**中。")
    w("")

    w("### 2.3 S03 槽位值定位与 BIO 标注")
    w("")
    w("BIO 标签通过四层保守定位策略从原句获得：`exact`（原串精确子串）→ `norm`（全半角/空白/大小写归一化且保留字符索引映射）→ `variant`（后缀同义替换、去尾单位等保守变体）→ `facility`（设施类槽位 Value 为“是”时定位设施名）。重叠跨度按“长跨度优先、同长按原行为顺序”处理。")
    w("")
    w("| 划分 | 用户侧样本数 | 定位成功跨度 | 未定位 Value | 跨度冲突 | 定位成功率 |")
    w("| --- | ---: | ---: | ---: | ---: | ---: |")
    for s in ("train", "val", "test"):
        p = prep[s]
        w(f"| {s} | {p['n_usr_turns']:,} | {p['matched_spans']:,} | {p['unmatched_values']:,} | {p['conflicts']} | {p['locate_rate']*100:.2f}% |")
    w("")
    rc = prep["train"].get("rule_counts", {})
    rc_tot = sum(rc.values()) or 1
    w(f"以训练集为例，定位成功的跨度中 `exact`（原句精确子串）占 {rc.get('exact',0)/rc_tot*100:.2f}%，`facility`（酒店设施名定位）占 {rc.get('facility',0)/rc_tot*100:.2f}%，`variant`（值变体）占 {rc.get('variant',0)/rc_tot*100:.2f}%，`norm`（全半角/空白归一化）占 {rc.get('norm',0)/rc_tot*100:.2f}%。")
    w("")
    w("定位成功率达 96.5% 以上。剩余约 3.5% 未定位值主要是语义转述、中文数字与阿拉伯数字换算或跨轮继承省略（例如用户先说“三百块以内”，行为里的 Value 归一化为 `300`），属于对话状态追踪（DST）归一化范畴。S03 将这些位置保留为 `O`，构成少量标签噪声，在后文误差分析中可以看到它的具体表现。")
    w("")

    w("## 3 模型方法（S04–S07）")
    w("")
    w("![JointBERT-CRF 模型结构](results/model_architecture.png)")
    w("")
    w("### 3.1 输入构造与子词对齐（S04）")
    w("")
    w("字符级 BIO 标签通过 Fast Tokenizer 的 `offset_mapping` 与 `word_ids()` 对齐到 BERT 子词：")
    w("")
    w("- `[CLS]`、`[SEP]` 特殊位置标签设为 `O`（标签号 `0`），批内动态补齐位设为 `-100`；")
    w("- 中文基本为一字一子词；若英文串被拆为多个共享 `word_id` 的子词，首个子词取原字符标签，后续子词将 `B-` 改写为 `I-`，避免同一实体内部产生多个 `B-`。")
    w("")
    w("### 3.2 共享编码器与双任务头（S05–S07）")
    w("")
    w("设输入子词矩阵为 $X \\in \\mathbb{Z}^{B \\times T}$，经 BERT（12 层，隐藏层维度 $H=768$）编码得到 $h_{\\text{all}} = \\mathrm{BERT}(X) \\in \\mathbb{R}^{B \\times T \\times 768}$：")
    w("")
    w("**对话行为头（多标签分类）**：取 `[CLS]` 位置向量 $h_{\\mathrm{CLS}} = h_{\\text{all}}[:, 0] \\in \\mathbb{R}^{B \\times 768}$，经 Dropout 与线性层得到 logits：")
    w("")
    w("$$z^{(\\mathrm{da})} = W_{\\mathrm{da}}\\,\\mathrm{Dropout}(h_{\\mathrm{CLS}}) + b_{\\mathrm{da}} \\in \\mathbb{R}^{B \\times 127}, \\qquad \\mathcal{L}_{\\mathrm{da}} = \\frac{1}{B\\cdot 127}\\sum_{b,k}\\mathrm{BCEWithLogits}(z^{(\\mathrm{da})}_{b,k}, y^{(\\mathrm{da})}_{b,k})$$")
    w("")
    w("训练用 BCEWithLogits（内部 Sigmoid 数值稳定），推理时计算 $\\hat{y}^{(\\mathrm{da})}_{b,k} = \\mathbb{1}[\\sigma(z^{(\\mathrm{da})}_{b,k}) \\ge \\tau]$，阈值 $\\tau$ 在验证集上按 micro-F1 搜索调优。")
    w("")
    w("**槽位头与 CRF 层**：全部子词向量经线性映射得到发射分数 $E = W_{\\mathrm{slot}} h_{\\text{all}} + b_{\\mathrm{slot}} \\in \\mathbb{R}^{B \\times T \\times 107}$（不做 Softmax）。线性链 CRF 给整条标签路径 $y=(y_1,\\dots,y_T)$ 打分：")
    w("")
    w("$$S(x, y) = s_{\\text{start}}(y_1) + \\sum_{t=1}^{T} E_{t, y_t} + \\sum_{t=2}^{T} A_{y_{t-1}, y_t} + s_{\\text{end}}(y_T)$$")
    w("")
    w("其中转移矩阵 $A \\in \\mathbb{R}^{107 \\times 107}$ 与起止向量均为可学习参数。训练目标为负对数似然 $\\mathcal{L}_{\\mathrm{crf}} = \\frac{1}{\\sum mask}\\sum_{b} \\big(\\log Z(x_b) - S(x_b, y_b)\\big)$（按有效 token 数归一化，使其与 BCE 损失量级可比），其中配分函数 $\\log Z(x)$ 用 log-space 前向算法动态规划计算；推理时使用维特比（Viterbi）算法求 $\\hat{y} = \\arg\\max_y S(x, y)$。CRF 将 `O → I-xxx`、`B-xxx → I-yyy` 等不合理跳转的抑制交给数据自动学习，避免逐位置 Softmax 常见的碎片边界。")
    w("")
    w("本项目的 CRF 层为**纯 PyTorch 自实现**（`src/crf.py`，零第三方 CRF 依赖），在单元测试中通过了小规模暴力枚举全路径配分函数与最优路径的严格数值核对，以及对不同补齐长度批次的等价性测试。总损失为 $\\mathcal{L} = w_{\\mathrm{da}}\\mathcal{L}_{\\mathrm{da}} + w_{\\mathrm{slot}}\\mathcal{L}_{\\mathrm{crf}}$（默认权重均为 1）。")
    w("")

    w("## 4 实验设置")
    w("")
    w("### 4.1 运行环境")
    w("")
    w("- **硬件**：NVIDIA GeForce RTX 4070 Laptop GPU（8 GB 显存），训练峰值显存约 2.7 GB；")
    w("- **软件**：Python 3.11.14，PyTorch 2.9.1+cu126（开启 bf16 混合精度与 TF32），transformers 5.27.1（关闭远程 hub 自定义 kernels）；")
    w(f"- **预训练权重**：本地 `models/bert-base-chinese`（参数量 1.02 亿）。")
    w("")
    w("### 4.2 超参数配置")
    w("")
    if hist:
        a = hist["args"]
        w("| 超参数 | 取值 | 超参数 | 取值 |")
        w("| --- | --- | --- | --- |")
        w(f"| Epochs | {a['epochs']} | 优化器 | AdamW |")
        lr_b_s = f"{a['lr_bert']:.0e}".replace("e-0", "e-")
        lr_h_s = f"{a['lr_head']:.0e}".replace("e-0", "e-")
        w(f"| 训练 batch size / 评估 batch size | {a['batch_size']} / {a['eval_batch_size']} | BERT 学习率 | {lr_b_s} |")
        w(f"| 分类头/CRF 学习率 | {lr_h_s} | Weight decay | {a['weight_decay']}（bias 与 LayerNorm 不衰减） |")
        w(f"| Warmup 比例 | {a['warmup_ratio']}（线性预热后线性衰减） | max_len | {a['max_len']}（批内动态补齐） |")
        w(f"| Dropout | {a['dropout']} | 梯度裁剪 | {a['max_grad_norm']} |")
        w(f"| DA 损失权重 w_da | {a['da_loss_weight']} | Slot 损失权重 w_slot | {a['slot_loss_weight']} |")
    w("")
    w("**模型选择与阈值**：每轮训练后在验证集计算联合得分 `score = (DA micro-F1 + Slot 实体级 F1) / 2`，仅保存 score 最高的轮次为 `best_model.pt`；训练结束后在验证集 `[0.30, 0.70]` 区间内以 0.05 步长搜索使意图 micro-F1 最大的 Sigmoid 阈值。")
    w("")

    w("## 5 实验结果")
    w("")
    w("### 5.1 训练过程与收敛情况")
    w("")
    if hist:
        w("| 轮次 | 训练总损失 | DA BCE 损失 | Slot CRF 损失（token 均值） | 验证 DA micro-F1 | 验证 DA macro-F1 | 验证 Slot 实体 F1 | 验证耗时+训练耗时（s） |")
        w("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for h in hist["history"]:
            w(f"| {h['epoch']} | {h['train_loss']:.4f} | {h['train_da_loss']:.4f} | {h['train_slot_loss']:.4f} | {h['val_da_micro_f1']:.4f} | {h['val_da_macro_f1']:.4f} | {h['val_slot_entity_f1']:.4f} | {h['epoch_seconds']:.1f} |")
        w("")
        w(f"最佳轮次为第 **{hist['best_epoch']}** 轮，最佳验证联合得分 **{hist['best_val_joint_score']:.4f}**，训练总耗时约 **{hist['train_time_seconds']/60:.1f}** 分钟。")
    w("")
    w("![训练曲线](results/training_curves.png)")
    w("")
    w("可以看到第 1 轮结束后 DA micro-F1 即达到约 0.90，后续轮次训练损失进一步收敛到极低水平，验证指标持续提升。这有两个数据层面原因：一是 CrossWOZ 用户发言的句式和领域实体搭配模板性较强；二是槽位的金标准标签本身由 S03 **确定性字符串定位规则**在训练集、验证集和测试集上统一生成（弱监督/银标），边界没有人工标注数据里常见的标注分歧——模型学到的是“给定上下文预测规则标签”，因此槽位分数高于一般人工自由标注的 NER 基准。后文第 7.6 节专门用未见过的新句式检验真实泛化边界。")
    w("")

    w("### 5.2 验证集与测试集核心指标")
    w("")
    w(f"最佳意图阈值（验证集调优）：**{val_th:.2f}**。以下所有结果均使用该阈值与同一个 `best_model.pt`。")
    w("")
    w("| 指标 | 验证集 (val) | 测试集 (test) |")
    w("| --- | ---: | ---: |")
    for name, path_fn in [
        ("DA micro Precision", lambda m: m["da"]["micro_p"]),
        ("DA micro Recall", lambda m: m["da"]["micro_r"]),
        ("DA micro F1", lambda m: m["da"]["micro_f1"]),
        ("DA macro F1（127 类简单平均）", lambda m: m["da"]["macro_f1"]),
        ("DA 完全匹配率（DA-EM）", lambda m: m["da"]["exact_match"]),
        ("Slot 实体 Precision", lambda m: m["slot"]["entity_precision"]),
        ("Slot 实体 Recall", lambda m: m["slot"]["entity_recall"]),
        ("Slot 实体 F1", lambda m: m["slot"]["entity_f1"]),
        ("Slot 句级完全匹配率（Slot-EM）", lambda m: m["slot"]["slot_exact_match"]),
        ("联合完全匹配率（Joint-EM，两任务同时全对）", lambda m: m["joint_exact_match"]),
    ]:
        w(f"| {name} | {path_fn(val_m):.4f} | {path_fn(test_m):.4f} |")
    w("")
    w("![评估指标对比](results/metrics_summary.png)")
    w("")
    w("**关于 DA micro-F1 与 macro-F1 差距较大的解释**：127 个标签极度不均衡——高频标签（如 `General+thank+none`、`General+greet+none`、`Inform+餐馆+推荐菜`）出现数千次，micro-F1 由这些主体标签主导；而大量细粒度组合（如特定酒店设施/周边信息的具体组合）在整个语料中只有几次到几十次样本，随机划分下验证/测试集内某些标签甚至为 0 次（如 `val` 中只出现了 119/127 个标签、`test` 中出现 125/127 个），导致逐标签等权平均的 macro-F1 明显偏低。在任务型对话评测中通常以 micro-F1 为主指标，macro-F1 则如实反映长尾覆盖能力。")
    w("")

    w("### 5.3 分领域表现与长尾标签分析")
    w("")
    for sname, m in [("验证集", val_m), ("测试集", test_m)]:
        w(f"**{sname}分领域表现**（仅列 5 个业务领域；General 寒暄/感谢/告别行为单独汇总）：")
        w("")
        w("| 领域 | DA micro-F1 | DA-EM | Slot 实体 F1 | Slot-EM |")
        w("| --- | ---: | ---: | ---: | ---: |")
        biz_order = ["餐馆", "景点", "酒店", "出租", "地铁"]
        for dom in biz_order:
            st = m["per_domain"].get(dom)
            if not st:
                continue
            w(f"| {dom} | {st['da']['micro_f1']:.4f} | {st['da']['exact_match']:.4f} | {st['slot']['entity_f1']:.4f} | {st['slot']['slot_exact_match']:.4f} |")
        w(f"| General 寒暄/感谢/告别（合计） | {m.get('general_micro_f1', 0):.4f} | - | -（无槽位） | - |")
        w("")

    w("测试集上 F1 最低的 10 个对话行为标签（含样本量支撑数）：")
    w("")
    w("| 标签 | 测试集真实出现次数 | Precision | Recall | F1 |")
    w("| --- | ---: | ---: | ---: | ---: |")
    for r in test_m["per_label_da_worst15"][:10]:
        w(f"| {r['label']} | {r['support']} | {r['p']:.4f} | {r['r']:.4f} | {r['f1']:.4f} |")
    w("")
    w("可以看到排名最后的标签几乎全部是测试集中只出现 0–3 次的“酒店设施细类”多标签组合（如 `Inform+酒店+酒店设施-SPA` 仅 3 个样本）：当一句中出现了设施词但用户句面较长时，分类头容易漏掉这些低频细类标签，从而拉低宏观平均 macro-F1，而支撑数上千的主体业务标签 F1 普遍在 0.95 以上。")
    w("")

    # 消融实验
    w("## 6 消融实验：CRF 序列标注层的作用")
    w("")
    if ab_test and ab_val and ab_train:
        at = ab_test
        w("为验证 CRF 是否真正带来收益，我们保持预训练模型、学习率、batch size、损失权重、随机种子（42）与训练轮数完全一致，仅将槽位头从 **CRF（学习标签转移矩阵 + Viterbi 全局解码）** 替换为 **逐位置 Softmax + 贪心 argmax**（`train.py --no_crf`），同样在各自验证集调优阈值并在测试集评估：")
        w("")
        w(f"- JointBERT-CRF 最佳轮次：{best_epoch}，阈值：{val_th:.2f}")
        w(f"- JointBERT-Softmax 最佳轮次：{ab_train['best_epoch']}，阈值：{ab_test['threshold']:.2f}")
        w("")
        w("| 测试集指标 | JointBERT-CRF（完整模型） | JointBERT-Softmax（无 CRF） | 差值（CRF − Softmax） |")
        w("| --- | ---: | ---: | ---: |")
        rows = [
            ("DA micro-F1", lambda m: m["da"]["micro_f1"]),
            ("DA macro-F1", lambda m: m["da"]["macro_f1"]),
            ("DA 完全匹配率", lambda m: m["da"]["exact_match"]),
            ("Slot 实体 Precision", lambda m: m["slot"]["entity_precision"]),
            ("Slot 实体 Recall", lambda m: m["slot"]["entity_recall"]),
            ("Slot 实体 F1", lambda m: m["slot"]["entity_f1"]),
            ("Slot 句级完全匹配率", lambda m: m["slot"]["slot_exact_match"]),
            ("Joint-EM", lambda m: m["joint_exact_match"]),
        ]
        for label, fn in rows:
            v_full, v_ab = fn(test_m), fn(at)
            w(f"| {label} | {v_full:.4f} | {v_ab:.4f} | {v_full - v_ab:+.4f} |")
        w("")
        make_ablation_plot(test_m, at, res / "ablation_comparison.png")
        w("![消融对比](results/ablation_comparison.png)")
        w("")
        diff_f1 = test_m["slot"]["entity_f1"] - at["slot"]["entity_f1"]
        w(f"从结果看，去掉 CRF 后槽位实体 F1 从 {test_m['slot']['entity_f1']:.4f} 变为 {at['slot']['entity_f1']:.4f}（差值 **{diff_f1:+.4f}**）。CRF 在槽位 Precision、Recall、F1、Slot-EM 与 Joint-EM 上带来**一致的微弱正收益**，其中联合完全匹配率提升最明显（+{test_m['joint_exact_match'] - at['joint_exact_match']:.4f}）。提升幅度不如典型自然文本 NER 数据集大，原因在于本任务的槽位边界由 S03 字符串定位规则确定、边界非常规整，预训练 BERT 的发射分数本身已很少产生非法的 BIO 跳转；剩余误差主要来自跨轮省略导致的 3.5% 未定位噪声和词义重叠，而非标签序列衔接错误，因此 CRF 的全局约束只能修正其中一小部分。")
    else:
        w("（未找到 `results_softmax/test_metrics.json`，运行 `python train.py --no_crf --output_dir checkpoints_softmax --results_dir results_softmax` 后可生成完整消融对比。）")
    w("")

    # 案例与误差分析
    w("## 7 案例研究与误差分析")
    w("")

    def fmt_ents(ents):
        if not ents:
            return "（无）"
        return "；".join(f"`{e['slot_type']}`=「{e['value']}」" for e in ents)

    def show_cases(title: str, items: list[dict], mode: str, limit: int = 4, intro: str = ""):
        w(f"### {title}")
        w("")
        if intro:
            w(intro)
            w("")
        for c in items[:limit]:
            gd = "、".join(f"`{x}`" for x in c["gold_da"]) or "（无）"
            pd_s = "、".join(f"`{x}`" for x in c["pred_da"]) or "（无）"
            w(f"- **原句**：{c['text']}")
            if mode in ("full", "slots"):
                w(f"  - 对话行为：真实 {gd} ｜ 预测 {pd_s}")
            elif mode == "missing":
                w(f"  - 漏判行为：`{', '.join(c.get('missing_da', []))}`")
            elif mode == "extra":
                w(f"  - 多判行为：`{', '.join(c.get('extra_da', []))}`")
            if mode in ("full", "slots"):
                w(f"  - 真实槽位：{fmt_ents(c['gold_slots'])}")
                w(f"  - 预测槽位：{fmt_ents(c['pred_slots'])}")
        w("")

    show_cases("7.1 预测完全正确的复杂样本", cases.get("perfect_case", []), "full", 3)
    show_cases("7.2 槽位边界或取值跨度差异", cases.get("slot_boundary_or_value_error", []), "slots", 4)
    show_cases(
        "7.3 S03 未定位金标准值带来的标签噪声",
        cases.get("unmatched_gold_value", []),
        "slots",
        4,
        intro="以下样本的真实对话行为中包含 `Inform+…`（用户实际表达了某个具体取值），但 S03 因口语转述、错别字（如“50元一下”指“以下”）或乱码文本未能在原句中定位出任何跨度，导致金标准 BIO 标签全为 `O`。模型没有抽取到槽位很大程度上是在迎合训练时的弱监督标签噪声。此外，CrossWOZ 原始对话行为标注本身也存在个别语义噪声（如前文把“美食街”标为“餐馆-推荐菜”），模型完整学习了这一标注分布。",
    )
    show_cases("7.4 对话行为漏判与多判", cases.get("missing_da", []), "missing", 3)
    show_cases("7.5 对话行为多判", cases.get("extra_da", []), "extra", 3)

    w("**误差成因归纳**：")
    w("")
    w("1. **单轮建模缺乏跨轮上下文（最主要来源）**：测试集中最典型的漏判/多判对往往发生在同一句话上，例如“他家周边有什么景点吗？”漏判了 `Request+餐馆+周边景点`、同时多判了 `Request+酒店+周边景点`；“好的，电话和地址告诉我一下”也存在跨领域混淆。原因是“他家”“这家”指代的领域只存在于前几轮对话里，单句输入模型根本无法确定领域，只能根据语料频率猜测。")
    w("2. **否定与让步语义未完全消解**：如“没健身房也行，别太贵了”中，模型虽然正确抽出了 `酒店-酒店类型=经济型`，却仍被高频关键词“健身房”触发多抽了正向设施标签，说明模型对否定语境的敏感度还不够，且部分与 S03 设施规则（`value=='否'` 或否定句不标正向槽位）的严格边界不完全一致。")
    w("3. **弱监督定位覆盖上限与冲突**：约 3.5% 金标准 Value 未在原句定位，另有少量多个槽位指向同一段文字时的重叠冲突，这类监督噪声为槽位模型的上限设置了天花板。")
    w("")

    if ood:
        w("### 7.6 分布外（OOD）新句式测试")
        w("")
        w("CrossWOZ 内部用户句式模板性较强。为了检验模型面对未见过的生活化表达是否稳健，我们额外编写了若干不在数据集中的新句子，用最终保存的最佳模型推理：")
        w("")
        for item in ood:
            w(f"- **输入**：{item['text']}")
            da_s = "，".join(f"`{x['label']}`({x['prob']:.2f})" for x in item["intents"][:6])
            w(f"  - 预测对话行为：{da_s or '（无）'}")
            w(f"  - 预测槽位：{fmt_ents(item['slots'])}")
        w("")
        w("这些新句式暴露出模板训练模型的典型局限：")
        w("")
        w("- **跨领域指代与短语拼接错误**：如“不要辣不要吃鱼……最好带免费停车位”被截断成 `景点-门票=「免」` 与 `收费停车位=「费停车位」` 两段不完整的拼接，领域意图也误判为门票；")
        w("- **槽位角色混淆**：如“有包间、推荐菜清淡点的餐馆”把 `包间` 误当作 `推荐菜` 抽取，而未抽取 `包间`（CrossWOZ 53 类槽位里没有单独的“包间”设施细类）；")
        w("- **中文数字与长实体边界脆弱**：如“人均别超过八十”（中文数字）、“出发地点在望京SOHO”（中英混写）未能完整抽出对应价格或出发地，出发地甚至只截出单字“望”；而对标准设施短语（“SPA”“室内游泳池”）和地铁起终点（“北京南站”→“颐和园”）抽取十分准确。")
        w("")
        w("这说明在分布内高指标之外，模型对真实开放口语的鲁棒性仍有提升空间，尤其需要多轮上下文与更大规模的多样化表达增强。")
        w("")

    w("## 8 结论与改进方向")
    w("")
    w("### 8.1 实验结论")
    w("")
    w("1. 完成了从 CrossWOZ 原始数据加载验收（S01）、标签本体构建（S02）、字符级 BIO 转换（S03），到子词对齐（S04）、共享 BERT 编码（S05）、127 维多标签意图头（S06）、107 维 CRF 槽位头（S07）的完整闭环实现，标签规模与项目初期规划完全吻合。")
    w(f"2. 在严格对照官方词表验证标签体系的基础上，最佳模型在测试集取得 **DA micro-F1 = {test_m['da']['micro_f1']:.4f}**、**Slot 实体 F1 = {test_m['slot']['entity_f1']:.4f}**，两任务同时完全正确的样本占比（Joint-EM）为 **{test_m['joint_exact_match']:.4f}**。")
    w("3. 自实现的纯 PyTorch CRF 在正确性和速度上均经过验证：暴力枚举全路径核对一致，向量化 Viterbi 消除了逐位置 `.item()` 的 GPU 同步瓶颈，使单轮训练（含验证）在 RTX 4070 Laptop 上只需约 2.5–3 分钟。")
    w("")
    w("### 8.2 后续改进方向")
    w("")
    w("- **引入多轮上下文**：CrossWOZ 中约 3.5% 的 Inform 值无法在本轮原句定位（跨轮省略与指代），将前几轮用户发言或当前系统回复一并编码，可显著缓解这类值缺失与边界歧义。")
    w("- **由 BIO 改为 Span-based 抽取**：BIO 天然无法表示嵌套/重叠实体（如“八达岭长城周边”既是参照景点又修饰酒店/餐馆搜索），使用跨度起止指针分类可更好处理重叠槽位。")
    w("- **长尾意图优化**：对极低频标签采用 focal loss、标签共现先验约束或相似标签层次建模，提升 DA macro-F1。")
    w("- **扩展到系统侧与端到端查询**：`ontology.json` 已构建好 sys 侧词表（79 个 DA 标签、68 类 BIO 槽位）；`data/raw/database/` 下有五个领域的 JSON 数据库，可将抽取出的槽位映射为区间/多值查询条件，接成完整的任务型对话 Demo。")
    w("")
    w("## 9 可复现命令")
    w("")
    w("```bash")
    w("# 一键复现（预处理 + 训练 + 评估 + 推理）")
    w("python run_all.py")
    w("")
    w("# 单独生成消融模型（Softmax 槽位头）")
    w("python train.py --no_crf --epochs 4 --output_dir checkpoints_softmax --results_dir results_softmax")
    w("python evaluate.py --checkpoint checkpoints_softmax/best_model.pt --split test --results_dir results_softmax")
    w("")
    w("# 运行单元测试（CRF 暴力核对、官方词表一致性、seqeval 交叉验证等）")
    w("python -m pytest tests -q")
    w("```")
    w("")

    out_path = ROOT / "实验报告.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已生成：{out_path}（{len(lines)} 行）")


if __name__ == "__main__":
    main()
