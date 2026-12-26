from pathlib import Path 
import json
#{
#     "dialogue_id": "8267",
#     "goal": [...],
#     "turns": [
#         {
#             "turn_id": 0,
#             "role": "usr",
#             "text": "您好，我老妈想吃干炸素丸子……",
#             "dialog_acts": [...],
#             "user_state": [...]
#         },
#         {
#             "turn_id": 1,
#             "role": "sys",
#             "text": "为您推荐贵源柒彩酒楼……",
#             "dialog_acts": [...],
#             "sys_state_init": {...},
#             "sys_state": {...}
#         }
#         # 后面还可能有更多轮
#     ],
#     "final_goal": [...],
#     "type": "单领域"
# }
#train 集里 5012 条数据 × 各自带几轮 usr 发言 = 42346 个训练样本
#\(\mathcal{L} = \frac{1}{N}\sum_{\text{每个轮}}\big(\mathcal{L}_{\text{意图}} + \mathcal{L}_{\text{槽位}}\big)\)
#`type` 也不训练 —— 它只是个 “分组标签”
#输入构造（S04 你要写的）                                    形状
# ─────────────────────────────────────────────────────────
# 16 句话各自 tokenizer 切成 token 序列，短句补齐到本批最长
# input_ids        每个token的字典编号                        (16, T)
# attention_mask   1=真token, 0=凑数补位                      (16, T)
# intent_labels    答案A，每句127格                           (16, 127)
# slot_labels      答案B，每个token一个标签号，补位=-100       (16, T)

# BERT 内部（S05）
# ─────────────────────────────────────────────────────────
# 嵌入层:          每个编号查表变成768维向量                  (16, T, 768)
# 12层自注意力:    每个字的向量吸收全句上下文，反复精炼12次     (16, T, 768)
# 取出两个东西:
#   h_CLS          第0个token([CLS])的向量=整句摘要           (16, 768)
#   h_all          所有token的向量                            (16, T, 768)

# 意图头（S06）                槽位头（S07）
# ────────────────────        ────────────────────────────
# h_CLS (16,768)              h_all (16,T,768)
#   ↓ 一个线性层                ↓ 同一个线性层套在每个token上
# logits (16,127)             logits (16, T, 107)
#   ↓ Sigmoid(概率0~1)          ↓ (先不激活，交给CRF)
# 输出: 每句127个概率          输出: 每字107个分数
#      ≥阈值记1，<阈值记0           (发射分数, CRF的原料)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
# 官方公布的数量标准，S01 的"验收合格线"
SPLIT_STATS = {
    "train": {"dialogues": 5012, "utterances": 84692},
    "val":   {"dialogues": 500,  "utterances": 8458},
    "test":  {"dialogues": 500,  "utterances": 8476},
}
def load_raw_json(split):
     if split not in ['train','val','test']:
            raise ValueError(f"Invalid split: {split}. Must be one of ['train', 'val', 'test']")
     path = RAW_DATA_DIR / f"{split}.json"
     with open(path, 'r',encoding = 'utf-8') as f:
           return json.load(f)
def _parse_message(turn_id, message):
    """把一条发言字典，转成我们统一格式的字典。"""
    role = message.get("role", "")          # .get("键", 默认值)：键不存在就给默认值，不报错
    result = {
        "turn_id": turn_id,                 # 第几句（0 开始数）
        "role": role,
        "text": message.get("content", ""), # 原话
        "dialog_acts": message.get("dialog_act", []),
    }
    # ★4 role == "usr" 时，加 "user_state"；role == "sys" 时，加
    #    "sys_state_init" 和 "sys_state"。全部用 .get() 取，防止缺失报错

    if role == "usr":
        result["user_state"] = message.get("user_state", [])
    elif role == "sys":
        result["sys_state_init"] = message.get("sys_state_init", {})
        result["sys_state"] = message.get("sys_state", {})
    return result

def parse_dialogues(raw):
    """两层遍历：外层逐组对话，内层逐条发言。"""
    dialogues = []
    for dialogue_id, dialogue in raw.items():   # .items()：同时拿到键和值
        dialogues.append({
            "dialogue_id": dialogue_id,
            "goal": dialogue.get("goal", []),
            "turns": [ _parse_message(i, msg)              # ★5 填遍历逻辑
                       for i, msg in enumerate(dialogue.get("messages", [])) ],
            "final_goal": dialogue.get("final_goal", []),
            "type": dialogue.get("type", ""),
        })
    return dialogues

def load_dataset(split):
    """对外主入口：读 + 解析 + 验收。"""
    raw = load_raw_json(split)              # ★6 调上面两个函数拼起来
    dialogues = parse_dialogues(raw)
    n_dialogues = len(dialogues)
    n_utterances = sum(len(d["turns"]) for d in dialogues)
    # ★7 对照 SPLIT_STATS 验收：两个数都相等才 return dialogues，
    #    否则 raise AssertionError（数据错了后面全白干，必须在这里拦住）
    expected = SPLIT_STATS[split]
    if (n_dialogues != expected["dialogues"]
            or n_utterances != expected["utterances"]):
        raise AssertionError(
            f"{split} split 数据验收失败："
            f"dialogues 期望 {expected['dialogues']}，实际 {n_dialogues}；"
            f"utterances 期望 {expected['utterances']}，实际 {n_utterances}"
        )

    return dialogues


def load_all(splits=("train", "val", "test")):
    """加载全部（或指定）数据划分，返回 {"train": [...], "val": [...], "test": [...]}。"""
    return {split: load_dataset(split) for split in splits}


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        ds = load_dataset(split)            # ★8 打印: split名 + 对话数 + 发言数
        print(split, len(ds), sum(len(d["turns"]) for d in ds))