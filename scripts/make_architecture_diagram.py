# -*- coding: utf-8 -*-
"""生成 JointBERT-CRF 模型结构示意图 -> results/model_architecture.png"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "model_architecture.png"

for fname in ("msyh.ttc", "simhei.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        font_manager.fontManager.addfont(str(fp))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(fp)).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(14, 8.6), dpi=150)
ax.set_xlim(0, 14)
ax.set_ylim(0, 8.6)
ax.axis("off")


def box(x, y, w, h, title, sub="", fc="#EAF2FD", ec="#3B6FD4", title_size=11.5):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
        linewidth=1.6, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#1A2B4C", zorder=3)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=10, color="#334766", zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#1A2B4C", zorder=3)


def arrow(x1, y1, x2, y2, color="#3D4B63", style="-|>", connectionstyle="arc3,rad=0", dashed=False):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15,
        linewidth=1.6, linestyle="--" if dashed else "-",
        color=color, connectionstyle=connectionstyle, zorder=1,
    )
    ax.add_patch(a)


ax.text(7.0, 8.2, "JointBERT-CRF 联合模型结构（用户侧：对话行为识别 + 槽位填充）", ha="center", va="center", fontsize=16, fontweight="bold", color="#14213D")

# 底层输入与编码器
box(4.0, 0.35, 6.0, 0.85, "S04 输入编码：Tokenizer 子词对齐", "input_ids / attention_mask  (B, T)   批内动态补齐", fc="#F3F6FA", ec="#6C7A96")
box(4.0, 1.65, 6.0, 1.05, "S05 共享 BERT 编码器（bert-base-chinese，12 层）", "全序列上下文表示  h_all  (B, T, 768)", fc="#E3EEFF", ec="#2F66D0")
arrow(7.0, 1.20, 7.0, 1.65)

# 左支路：意图头
box(0.3, 3.35, 4.6, 0.95, "取 [CLS] 向量：h_CLS", "h_all[:, 0]  →  (B, 768)", fc="#EEF6FF", ec="#3B6FD4")
box(0.3, 4.85, 4.6, 0.95, "S06 意图头：Linear(768, 127)", "intent_logits (B, 127)，Sigmoid ≥ 阈值", fc="#EEF6FF", ec="#3B6FD4")
box(0.3, 6.35, 4.6, 0.95, "多标签对话行为输出（127 类）", "如 Inform+餐馆+推荐菜、Request+酒店+价格", fc="#DCEBFF", ec="#2F66D0")
arrow(5.5, 2.70, 2.6, 3.35)
arrow(2.6, 4.30, 2.6, 4.85)
arrow(2.6, 5.80, 2.6, 6.35)

# 右支路：槽位头 + CRF
box(9.1, 3.35, 4.6, 0.95, "保留全部 token 表示：h_all", "序列特征  (B, T, 768)", fc="#F2F9F1", ec="#3C8D4E")
box(9.1, 4.85, 4.6, 0.95, "S07 槽位头：Linear(768, 107)", "发射分数 (B, T, 107)（不做 Softmax）", fc="#F2F9F1", ec="#3C8D4E")
box(9.1, 6.35, 4.6, 0.95, "CRF 层（转移矩阵 + Viterbi）", "BIO 序列 (B, T)，107 标签（O + 53×B/I）", fc="#E2F3E4", ec="#2E7D3B")
arrow(8.5, 2.70, 11.4, 3.35)
arrow(11.4, 4.30, 11.4, 4.85)
arrow(11.4, 5.80, 11.4, 6.35)

# 中间联合损失框（放在两支路中间空白区，虚线连接表示监督信号）
box(5.15, 3.95, 3.7, 1.5, "联合损失 L", "w_da·BCEWithLogits\n+ w_slot·CRF_NLL", fc="#FFF6E5", ec="#D98C00", title_size=12)
arrow(5.15, 4.70, 4.90, 5.15, color="#D98C00", dashed=True)
arrow(8.85, 4.70, 9.10, 5.15, color="#D98C00", dashed=True)
ax.text(7.0, 3.45, "误差反向传播共同更新\n共享 BERT 与两个任务头", ha="center", va="center", fontsize=9.5, color="#8A5A00")

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"saved: {OUT}")
