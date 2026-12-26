# -*- coding: utf-8 -*-
"""面向聊天框的 NLU + CrossWOZ 数据库查询助手。

链路：用户输入 -> JointBERT-CRF（意图 + 槽位）-> 数值/设施/实体归一化与上下文继承
      -> CrossWOZ 数据库检索 -> 自然语言回复 + 商家卡片 + 模型原始解析详情。
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from transformers import BertTokenizerFast

from predict import predict_text
from src.labels import LabelVocab
from src.model import build_model_from_checkpoint

DB_FILE_MAP = {
    "餐馆": "restaurant_db.json",
    "酒店": "hotel_db.json",
    "景点": "attraction_db.json",
    "地铁": "metro_db.json",
}

# 常见口语设施说法 -> 数据库“酒店设施”列表中的匹配关键字（组内任一命中即可）
FACILITY_RULES: list[tuple[str, list[str], str]] = [
    ("室内游泳池", ["室内游泳池", "室内泳池"], "室内泳池"),
    ("室外游泳池", ["室外游泳池", "室外泳池"], "室外泳池"),
    ("游泳池", ["游泳池", "泳池"], "游泳池"),
    ("健身房", ["健身房", "健身"], "健身房"),
    ("免费停车", ["停车位"], "停车位（库内标记为收费停车位）"),
    ("停车", ["停车位", "停车场"], "停车位"),
    ("早餐", ["早餐"], "早餐"),
    ("wifi", ["wifi"], "WiFi"),
    ("WiFi", ["wifi"], "WiFi"),
    ("上网", ["宽带", "wifi"], "上网/WiFi"),
    ("温泉", ["温泉"], "温泉"),
    ("SPA", ["SPA", "spa"], "SPA"),
    ("桑拿", ["桑拿"], "桑拿"),
    ("接机", ["接机"], "接机服务"),
    ("接站", ["接站"], "接站服务"),
    ("棋牌", ["棋牌"], "棋牌室"),
    ("酒吧", ["酒吧"], "酒吧"),
    ("会议室", ["会议"], "会议室"),
    ("洗衣", ["洗衣"], "洗衣服务"),
    ("叫醒", ["叫醒"], "叫醒服务"),
    ("行李寄存", ["行李"], "行李寄存"),
    ("无烟", ["无烟"], "无烟房"),
    ("暖气", ["暖气"], "暖气"),
    ("24小时热水", ["热水"], "24小时热水"),
    ("吹风机", ["吹风机"], "吹风机"),
    ("西餐厅", ["西式餐厅"], "西式餐厅"),
    ("中餐厅", ["中式餐厅"], "中式餐厅"),
    ("接待外宾", ["外宾"], "接待外宾"),
]

GENERAL_REPLY_HINT = (
    "我是基于 JointBERT-CRF 的北京生活查询助手。你可以直接告诉我需求，我会先识别你的意图和条件，再去数据库帮你查。\n"
    "试试这些问法：\n"
    "· 帮我找一家人均消费100元以内、评分4.5分以上的烤鸭店\n"
    "· 有没有带健身房和游泳池的酒店，预算300到500元\n"
    "· 颐和园门票多少钱？周边有什么好玩的景点？\n"
    "· 从西直门到南锣鼓巷坐地铁怎么去？"
)


def _num(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def parse_numeric_range(text: str, kind: str) -> tuple[Optional[float], Optional[float], str]:
    """解析价格或评分约束，返回 (下限, 上限, 人类可读描述)。

    score 只匹配带“分”或“评分/打分”语境的数字；price 只匹配带“元/块/钱”或价格语境的数字，
    避免同句中“人均100元以内、评分4.5分以上”互相串扰。
    """
    if kind == "score":
        # 1. 明确的分数表达
        m = re.search(r"(\d+(?:\.\d+)?)\s*分\s*(?:到|至|~|～)\s*(\d+(?:\.\d+)?)\s*分?", text)
        if not m:
            m = re.search(r"(?:评分|打分)[^\d]{0,4}(\d+(?:\.\d+)?)\s*(?:到|至|~|～)\s*(\d+(?:\.\d+)?)", text)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            return lo, hi, f"{lo:g}–{hi:g} 分"
        v = _num(r"(\d+(?:\.\d+)?)\s*分以上", text)
        if v is not None:
            return v, None, f"≥ {v:g} 分"
        v = _num(r"(?:评分|打分)\D{0,5}(?:高于|超过|不低于)\D{0,2}(\d+(?:\.\d+)?)", text)
        if v is not None:
            return v, None, f"≥ {v:g} 分"
        v = _num(r"(\d+(?:\.\d+)?)\s*分\s*(?:左右|上下)", text)
        if v is not None:
            return max(0.0, v - 0.2), min(5.0, v + 0.2), f"约 {v:g} 分"
        # 裸“评分4.5”且后面不跟“元/块/以上”
        m = re.search(r"(?:评分|打分)\D{0,3}(\d+(?:\.\d+)?)(?!\s*(?:元|块|以上))", text)
        if m:
            return float(m.group(1)), None, f"≥ {float(m.group(1)):g} 分"
        return None, None, ""

    # price 分支
    unit = r"(?:元|块|块钱|人民币)"
    m = re.search(rf"(\d+(?:\.\d+)?)\s*{unit}\s*(?:到|至|~|～|-)\s*(\d+(?:\.\d+)?)", text)
    if not m:
        m = re.search(r"(?:预算|价格|人均|消费)\D{0,4}(\d+(?:\.\d+)?)\s*(?:到|至)\s*(\d+(?:\.\d+)?)", text)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return lo, hi, f"{lo:g}–{hi:g} 元"

    v = _num(rf"(\d+(?:\.\d+)?)\s*{unit}\s*(?:以内|以下|之内)", text)
    if v is not None:
        return None, v, f"≤ {v:g} 元"
    v = _num(r"(?:不超过|不高于|低于|小于)\D{0,3}(\d+(?:\.\d+)?)", text)
    if v is not None:
        return None, v, f"≤ {v:g} 元"
    v = _num(rf"(\d+(?:\.\d+)?)\s*{unit}\s*(?:以上|起)", text)
    if v is not None:
        return v, None, f"≥ {v:g} 元"
    v = _num(rf"(\d+(?:\.\d+)?)\s*{unit}\s*(?:左右|上下)", text)
    if v is not None:
        return v * 0.8, v * 1.2, f"约 {v:g} 元（{v*0.8:g}–{v*1.2:g} 元）"
    # 带价格语境前缀的裸数值：“预算300左右” / “门票50”
    v = _num(r"(?:预算|人均消费|价格|票价|门票)\D{0,3}(\d+(?:\.\d+)?)", text)
    if v is not None:
        if "左右" in text or "上下" in text:
            return v * 0.85, v * 1.15, f"约 {v:g} 元"
        return None, v, f"≤ {v:g} 元"
    return None, None, ""


def clean_entity_text(val: str) -> str:
    """清理 CRF 抽出的名称/菜品碎片，去掉尾随语气助词、动词前缀和单位碎片。"""
    v = val.strip(" ，。、的了着吧呢吗啊呀～~")
    for bad in ("多少钱", "怎么", "我想", "请问", "一下"):
        v = v.replace(bad, "")
    for pre in ("想吃", "要吃", "找家", "找个", "吃", "找", "去"):
        if v.startswith(pre) and len(v) - len(pre) >= 2:
            v = v[len(pre):]
            break
    if v in ("元", "块", "块钱", "钱", "分", "一个", "一家"):
        return ""
    return v.strip()


def card_from_record(domain: str, name: str, info: dict[str, Any]) -> dict[str, Any]:
    """统一不同领域记录为前端卡片结构。"""
    if domain == "餐馆":
        tags = [str(t) for t in (info.get("推荐菜") or [])[:4]]
        return {
            "domain": domain,
            "name": name,
            "headline": f"¥{info['人均消费']}/人" if info.get("人均消费") is not None else "人均未知",
            "score": info.get("评分"),
            "lines": [
                {"label": "营业时间", "value": info.get("营业时间") or "-"},
                {"label": "地址", "value": info.get("地址") or "-"},
                {"label": "电话", "value": info.get("电话") or "-"},
            ],
            "tags": tags,
        }
    if domain == "酒店":
        facilities = info.get("酒店设施") or []
        return {
            "domain": domain,
            "name": name,
            "headline": f"¥{info['价格']}/晚" if info.get("价格") is not None else "价格待定",
            "score": info.get("评分"),
            "lines": [
                {"label": "类型", "value": info.get("酒店类型") or "-"},
                {"label": "地址", "value": info.get("地址") or "-"},
                {"label": "电话", "value": info.get("电话") or "-"},
            ],
            "tags": [str(t) for t in facilities[:5]],
        }
    if domain == "景点":
        ticket = info.get("门票")
        return {
            "domain": domain,
            "name": name,
            "headline": f"门票 ¥{ticket}" if ticket is not None else "门票待定",
            "score": info.get("评分"),
            "lines": [
                {"label": "建议游玩", "value": info.get("游玩时间") or "-"},
                {"label": "地址", "value": info.get("地址") or "-"},
                {"label": "电话", "value": info.get("电话") or "-"},
            ],
            "tags": [str(t) for t in (info.get("周边景点") or [])[:3]],
        }
    # 地铁
    return {
        "domain": domain,
        "name": name,
        "headline": "地铁信息",
        "score": None,
        "lines": [{"label": "相关站点", "value": info.get("地铁") or "数据库未收录站点"}],
        "tags": [],
    }


class CrossWOZAssistant:
    """封装模型与会话状态、数据库检索的助手。"""

    def __init__(self, checkpoint_path: str | Path, db_dir: str | Path, max_len: int = 128):
        self.project_root = Path(__file__).resolve().parent.parent
        self.ckpt_path = Path(checkpoint_path)
        self.db_dir = Path(db_dir)
        self.max_len = max_len
        self._lock = threading.Lock()

        t0 = time.time()
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.vocab: LabelVocab = LabelVocab.from_dict(ckpt["label_vocab"])
        self.model = build_model_from_checkpoint(ckpt)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.tokenizer = BertTokenizerFast.from_pretrained(str(self.ckpt_path.parent))
        self.threshold = float(ckpt.get("threshold", 0.45))
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        self.dbs: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self.name_index: dict[str, list[str]] = {}
        for dom, fname in DB_FILE_MAP.items():
            raw = json.loads((self.db_dir / fname).read_text(encoding="utf-8"))
            self.dbs[dom] = [(rec[0], rec[1]) for rec in raw]
            self.name_index[dom] = sorted({rec[0] for rec in raw}, key=len, reverse=True)
        # 名称 -> 记录的快速索引
        self.by_name: dict[str, dict[str, dict[str, Any]]] = {
            dom: {name: info for name, info in pairs} for dom, pairs in self.dbs.items()
        }
        self.dishes: list[str] = sorted(
            {dish for _, info in self.dbs["餐馆"] for dish in (info.get("推荐菜") or []) if 2 <= len(dish) <= 12},
            key=len, reverse=True,
        )
        self.sessions: dict[str, dict[str, Any]] = {}
        self.load_seconds = round(time.time() - t0, 2)

    # ---------------- 基础工具 ----------------

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self.sessions.pop(session_id, None)

    def _get_session(self, session_id: str) -> dict[str, Any]:
        return self.sessions.setdefault(session_id, {})

    def _detect_domain_by_keywords(self, text: str) -> Optional[str]:
        scores = {"酒店": 0, "餐馆": 0, "景点": 0, "地铁": 0, "出租": 0}
        rules = {
            "酒店": ["酒店", "宾馆", "住宿", "旅馆", "房间", "入住", "星级", "大床", "标间"],
            "餐馆": ["餐馆", "餐厅", "饭店", "美食", "吃饭", "烤鸭", "火锅", "菜馆", "小吃", "吃", "口味", "推荐菜"],
            "景点": ["景点", "公园", "门票", "票价", "好玩", "旅游", "游玩", "逛", "门票", "风景"],
            "地铁": ["地铁", "怎么去", "怎么走", "路线", "换乘", "坐车", "城铁"],
            "出租": ["打车", "出租车", "打车去", "打的", "网约车"],
        }
        for dom, kws in rules.items():
            for kw in kws:
                if kw in text:
                    scores[dom] += len(kw)
        # 地铁优先级特殊：明确说“从A到B怎么去”且没说餐馆酒店时归为地铁
        best = max(scores, key=lambda k: scores[k])
        return best if scores[best] > 0 else None

    def _extract_domain(self, text: str, intents: list[dict], crf_slots: list[dict], sess: dict) -> tuple[Optional[str], bool]:
        # 指代省略句（如“它电话多少？”“这家怎么走”）：若无新领域关键词且会话有上一轮实体，优先继承实体所属领域
        has_pronoun = any(w in text for w in ("它", "他家", "他们家", "这家", "那家", "这个店", "那家店", "它们"))
        if has_pronoun and sess.get("last_entity_name") and sess.get("last_entity_domain") in DB_FILE_MAP:
            explicit_new_dom = any(k in text for k in ("酒店", "宾馆", "地铁", "景点", "公园", "出租车", "打车"))
            if not explicit_new_dom:
                # “它家周边有什么酒店”这种目标明确为其他领域的除外
                if "周边" not in text and "附近" not in text:
                    return sess["last_entity_domain"], True

        dom_kw = self._detect_domain_by_keywords(text)
        slot_doms = {}
        for s in crf_slots:
            d = s["slot_type"].split("-", 1)[0]
            slot_doms[d] = slot_doms.get(d, 0) + 1
        intent_doms: dict[str, float] = {}
        for it in intents:
            parts = it["label"].split("+")
            if len(parts) >= 2 and parts[0] != "General" and parts[1] in ("餐馆", "酒店", "景点", "地铁", "出租"):
                intent_doms[parts[1]] = intent_doms.get(parts[1], 0.0) + it["prob"]

        # 关键词明确且分数较高时优先；否则看 CRF 槽位领域与意图领域
        chosen = dom_kw
        if slot_doms:
            top_slot_dom = max(slot_doms, key=lambda k: slot_doms[k])
            if chosen is None or chosen not in slot_doms and chosen == "地铁":
                # “颐和园周边有什么酒店”：有“周边”且酒店槽位少时仍以关键词为准；若关键词是泛词“吃”而槽位指向明确则看情况
                if chosen == "餐馆" and "周边酒店" in text:
                    chosen = "酒店"
            if chosen is None:
                chosen = top_slot_dom
        if chosen is None and intent_doms:
            chosen = max(intent_doms, key=lambda k: intent_doms[k])

        # “周边酒店/周边餐馆”强制以目标查询领域为准
        if "周边酒店" in text or ("附近" in text and "酒店" in text):
            chosen = "酒店"
        elif "周边餐馆" in text or "周边美食" in text or ("附近" in text and ("餐馆" in text or "吃" in text)):
            chosen = "餐馆"

        used_ctx = False
        if chosen is None and sess.get("last_domain") in DB_FILE_MAP:
            chosen = sess["last_domain"]
            used_ctx = True
        return chosen, used_ctx

    def _find_dict_entities(self, text: str, domain: str) -> list[str]:
        """在原文中匹配数据库完整实体名（最长优先，剔除重叠的短名）。"""
        found: list[tuple[int, int, str]] = []
        for name in self.name_index.get(domain, []):
            if len(name) < 2:
                continue
            pos = text.find(name)
            if pos >= 0:
                if any(not (pos + len(name) <= s or pos >= e) for s, e, _ in found):
                    continue
                found.append((pos, pos + len(name), name))
        return [n for _, _, n in sorted(found, key=lambda x: x[0])]

    def _find_facility_needs(self, text: str, crf_slots: list[dict]) -> list[tuple[str, list[str], str]]:
        needs: list[tuple[str, list[str], str]] = []
        seen_labels: set[str] = set()
        for s in crf_slots:
            st = s["slot_type"]
            if st.startswith("酒店-酒店设施-"):
                fac = st[len("酒店-酒店设施-"):]
                if fac not in seen_labels:
                    seen_labels.add(fac)
                    needs.append((fac, [fac], fac))
        for label, keys, desc in FACILITY_RULES:
            if label == "免费停车" and "免费" not in text:
                continue
            if label == "停车" and "免费" in text:
                continue
            if any(k in text for k in keys) and label not in seen_labels:
                # 若已识别室内/室外泳池，就不重复加通用“游泳池”
                if label == "游泳池" and ("室内游泳池" in seen_labels or "室外游泳池" in seen_labels):
                    continue
                seen_labels.add(label)
                needs.append((label, keys, desc))
        return needs

    def _fuzzy_search_by_name(self, domain: str, keyword: str, extra_match: Optional[Callable[[dict], bool]] = None) -> list[tuple[str, dict]]:
        out = []
        for name, info in self.dbs[domain]:
            if keyword in name and (extra_match is None or extra_match(info)):
                out.append((name, info))
        return out

    # ---------------- 主入口 ----------------

    def chat(self, session_id: str, text: str) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            return {"reply": "请输入你的需求～", "domain": "通用", "intents": [], "crf_slots": [], "filters": [], "cards": [], "total_hits": 0}
        with self._lock:
            t0 = time.time()
            raw = predict_text(
                self.model, self.tokenizer, self.vocab, text, self.device,
                max_len=self.max_len, threshold=self.threshold, use_bf16=self.use_bf16,
            )
            sess = self._get_session(session_id)
            result = self._dispatch(text, raw, sess)
            result["nlu_ms"] = round((time.time() - t0) * 1000, 1)
            return result

    def _base_result(self, text: str, raw: dict, domain: str) -> dict[str, Any]:
        return {
            "reply": "",
            "domain": domain,
            "threshold": round(self.threshold, 3),
            "intents": raw["intents"][:8],
            "crf_slots": [{"slot_type": s["slot_type"], "value": s["value"]} for s in raw["slots"]],
            "filters": [],
            "cards": [],
            "total_hits": 0,
        }

    def _dispatch(self, text: str, raw: dict, sess: dict) -> dict[str, Any]:
        crf_slots = raw["slots"]
        # 寒暄/感谢且无业务领域时直接友好回复
        has_general = any(it["label"].startswith("General+") for it in raw["intents"] if it["prob"] >= 0.8)
        domain, used_ctx = self._extract_domain(text, raw["intents"], crf_slots, sess)

        if domain is None:
            out = self._base_result(text, raw, "通用")
            out["reply"] = GENERAL_REPLY_HINT
            return out

        # 更新会话领域（业务查询才算）
        sess["last_domain"] = domain
        out = self._base_result(text, raw, domain)

        if domain in ("餐馆", "酒店", "景点"):
            out = self._handle_place_query(domain, text, raw, sess, out, used_ctx)
        elif domain == "地铁":
            out = self._handle_metro(text, crf_slots, sess, out)
        else:
            out = self._handle_taxi(text, crf_slots, sess, out)

        out["context_used"] = used_ctx or out.get("context_used", False)
        sess["history"] = (sess.get("history") or [])[-6:]
        return out

    def _handle_place_query(
        self, domain: str, text: str, raw: dict, sess: dict,
        out: dict, used_ctx: bool,
    ) -> dict[str, Any]:
        crf_slots = raw["slots"]
        filters: list[str] = []
        names_in_text = self._find_dict_entities(text, domain)

        # 1. 周边查询（优先处理，直接利用数据库的“周边XX”字段）
        nearby_target: Optional[str] = None
        if "酒店" in text and ("周边" in text or "附近" in text):
            nearby_target = "周边酒店"
        elif ("餐馆" in text or "吃" in text or "美食" in text) and ("周边" in text or "附近" in text) and domain != "餐馆":
            nearby_target = "周边餐馆"
        elif "景点" in text and ("周边" in text or "附近" in text) and domain != "景点":
            nearby_target = "周边景点"
        elif ("周边" in text or "附近" in text) and sess.get("last_entity_name") and domain != sess.get("last_entity_domain"):
            # 在 A 领域语境下问“附近有什么玩的/酒店”等泛表达
            nearby_target = {"酒店": "周边酒店", "餐馆": "周边餐馆", "景点": "周边景点"}.get(domain)

        anchor_names = list(names_in_text)
        if not anchor_names:
            # 检查其他领域的实体词典（如问“颐和园周边酒店”，当前 domain 已是酒店，颐和园在景点库）
            for other_dom in DB_FILE_MAP:
                if other_dom == domain:
                    continue
                anchor_names.extend(self._find_dict_entities(text, other_dom))
        # 也检查 CRF 抽出的名称槽位
        for s in crf_slots:
            if s["slot_type"].endswith("-名称"):
                v = clean_entity_text(s["value"])
                if v and len(v) >= 2 and v not in anchor_names and v in text:
                    anchor_names.append(v)

        if nearby_target and (anchor_names or sess.get("last_entity_name")):
            anchor_name = anchor_names[0] if anchor_names else sess["last_entity_name"]
            anchor_from_ctx = not bool(anchor_names)
            # 在三个库里找到该实体记录：优先所属库精确同名，其次其他库精确同名，最后才子串模糊匹配
            anchor_info = None
            anchor_dom = domain
            raw_order = [sess.get("last_entity_domain"), domain, "景点", "餐馆", "酒店"]
            search_order: list[str] = []
            for d in raw_order:
                if d in self.dbs and d not in search_order:
                    search_order.append(d)
            for d in search_order:
                if anchor_name in self.by_name[d]:
                    anchor_info = self.by_name[d][anchor_name]
                    anchor_dom = d
                    break
            if anchor_info is None:
                for d in search_order:
                    cands = [(n, i) for n, i in self.dbs[d] if anchor_name in n]
                    if cands:
                        anchor_info = cands[0][1]
                        anchor_dom = d
                        anchor_name = cands[0][0]
                        break
            if anchor_info is not None:
                related_names = anchor_info.get(nearby_target) or []
                target_dom = {"周边酒店": "酒店", "周边餐馆": "餐馆", "周边景点": "景点"}[nearby_target]
                cards = []
                for rn in related_names:
                    info = self.by_name[target_dom].get(rn)
                    if info is None:
                        # 名字做归一化模糊找（如全角括号差异）
                        cands = [(n, i) for n, i in self.dbs[target_dom] if rn[:6] in n or n[:6] in rn]
                        if cands:
                            info = cands[0][1]
                            rn = cands[0][0]
                    if info is not None:
                        cards.append(card_from_record(target_dom, rn, info))
                out["domain"] = target_dom
                out["cards"] = cards[:8]
                out["total_hits"] = len(cards)
                out["filters"] = [f"参照地点：{anchor_name}", f"条件：{nearby_target}"]
                out["context_used"] = anchor_from_ctx or used_ctx
                sess["last_entity_name"] = anchor_name
                sess["last_entity_domain"] = anchor_dom
                if cards:
                    out["reply"] = (
                        f"根据 CrossWOZ 数据，{anchor_name} 的{nearby_target}收录了 {len(cards)} 处，"
                        f"下面列出前 {min(len(cards), 8)} 个供你参考："
                    )
                else:
                    out["reply"] = f"数据库中暂时没有找到 {anchor_name} 对应的{nearby_target}记录。"
                return out

        # 2. 名称定位（词典精确名 + CRF 名称槽位 + 上文指代）
        specific_names = list(names_in_text)
        for s in crf_slots:
            if s["slot_type"] in (f"{domain}-名称", f"{domain}-出发地", f"{domain}-目的地"):
                v = clean_entity_text(s["value"])
                if len(v) >= 2 and v not in specific_names:
                    specific_names.append(v)

        # 追问指代：“它电话多少 / 地址在哪 / 门票多少”
        pronoun = any(w in text for w in ("它", "他家", "他们家", "这家", "那家")) and domain != "出租"
        last_name = sess.get("last_entity_name") if sess.get("last_entity_domain") == domain else None
        if not specific_names and last_name and (pronoun or "电话" in text or "地址" in text):
            specific_names = [last_name]

        # 3. 名称候选检索（用于具体实体问答，或名称子串模糊推荐）
        candidates: list[tuple[str, dict]] = []
        if specific_names:
            key = specific_names[0]
            exact = [(n, i) for n, i in self.dbs[domain] if n == key]
            fuzzy = [(n, i) for n, i in self.dbs[domain] if key in n]
            # 如果精确名有多个关键词里的全名，优先精确名
            candidates = exact if exact else fuzzy

        # 4. 数值、菜品、设施约束解析（hard 为价格/评分，无结果时可放宽；soft 为菜品/设施/类型等核心诉求）
        hard_conds: list[Callable[[dict], bool]] = []
        soft_conds: list[Callable[[dict], bool]] = []

        if domain == "餐馆":
            lo, hi, desc = parse_numeric_range(text, "price")
            if desc and re.search(r"(人均|消费|价格|价钱|预算|块|元)", text):
                filters.append(f"人均消费 {desc}")
                def price_ok(info: dict, lo=lo, hi=hi) -> bool:
                    v = info.get("人均消费")
                    if v is None:
                        return False
                    return (lo is None or v >= lo) and (hi is None or v <= hi)
                hard_conds.append(price_ok)

            slo, shi, sdesc = parse_numeric_range(text, "score")
            if sdesc:
                filters.append(f"评分 {sdesc}")
                def score_ok(info: dict, lo=slo, hi=shi) -> bool:
                    v = info.get("评分")
                    if v is None:
                        return False
                    return (lo is None or float(v) >= lo) and (hi is None or float(v) <= hi)
                hard_conds.append(score_ok)

            # 推荐菜：CRF 槽位 + 菜名词典匹配
            dish_kws: list[str] = []
            for s in crf_slots:
                if s["slot_type"] == "餐馆-推荐菜":
                    v = clean_entity_text(s["value"])
                    if len(v) >= 2 and "以上" not in v and "以内" not in v:
                        dish_kws.append(v)
            for d in self.dishes:
                if d in text and not any(d in k for k in dish_kws):
                    dish_kws.append(d)
            # 去除被更长关键词包含的冗余短词
            uniq_dish = []
            for k in sorted(dish_kws, key=len, reverse=True):
                if not any(k in o for o in uniq_dish):
                    uniq_dish.append(k)
            dish_kws = uniq_dish
            if dish_kws:
                kw_txt = "、".join(dish_kws[:3])
                filters.append(f"推荐菜含「{kw_txt}」")

                def dish_ok(info: dict, kws=tuple(dish_kws)) -> bool:
                    dishes = [str(x) for x in (info.get("推荐菜") or [])]
                    return all(any(k in d or d in k for d in dishes) for k in kws)

                soft_conds.append(dish_ok)

        elif domain == "酒店":
            lo, hi, desc = parse_numeric_range(text, "price")
            if desc and re.search(r"(价格|价钱|预算|房|元|块|晚|便宜|消费)", text):
                filters.append(f"价格 {desc}")
                def hotel_price_ok(info: dict, lo=lo, hi=hi) -> bool:
                    v = info.get("价格")
                    if v is None:
                        return False
                    return (lo is None or v >= lo) and (hi is None or v <= hi)
                hard_conds.append(hotel_price_ok)

            slo, shi, sdesc = parse_numeric_range(text, "score")
            if sdesc:
                filters.append(f"评分 {sdesc}")
                def h_score_ok(info: dict, lo=slo, hi=shi) -> bool:
                    v = info.get("评分")
                    if v is None:
                        return False
                    return (lo is None or float(v) >= lo) and (hi is None or float(v) <= hi)
                hard_conds.append(h_score_ok)

            # 酒店类型
            for t in ("五星", "豪华", "高档", "舒适", "经济", "快捷"):
                if t in text:
                    filters.append(f"酒店类型含「{t}」")
                    soft_conds.append(lambda info, t=t: t in str(info.get("酒店类型") or "") or (t == "五星" and "豪华" in str(info.get("酒店类型") or "")))
                    break

            fac_needs = self._find_facility_needs(text, crf_slots)
            if fac_needs:
                desc_list = []
                for _, keys, d in fac_needs:
                    desc_list.append(d)
                    soft_conds.append(lambda info, keys=keys: any(k.lower() in f.lower() for f in (info.get("酒店设施") or []) for k in keys))
                filters.append("设施：" + "、".join(desc_list))

        elif domain == "景点":
            # 门票价格区间筛选（区分“门票多少钱”的询问与“门票50以内”的筛选）
            lo, hi, desc = parse_numeric_range(text, "price")
            if desc and re.search(r"(门票|票价)", text) and not re.search(r"(多少钱|多少|几钱)", text):
                filters.append(f"门票 {desc}")
                hard_conds.append(lambda info, lo=lo, hi=hi: info.get("门票") is not None and (lo is None or info["门票"] >= lo) and (hi is None or info["门票"] <= hi))
            slo, shi, sdesc = parse_numeric_range(text, "score")
            if "评分" in text and sdesc:
                filters.append(f"评分 {sdesc}")
                hard_conds.append(lambda info, lo=slo, hi=shi: info.get("评分") is not None and (lo is None or float(info["评分"]) >= lo) and (hi is None or float(info["评分"]) <= hi))

        constraints_ok = hard_conds + soft_conds

        # 5. 具体属性询问（门票多少钱 / 电话 / 地址 / 营业时间）→ 直接作答
        asked_ticket = bool(re.search(r"(门票|票价)", text) and re.search(r"(多少钱|多少|贵不贵|价格)", text) or "门票多少" in text)
        asked_phone = "电话" in text or "联系方式" in text
        asked_addr = any(k in text for k in ("地址", "在哪", "在哪里", "怎么走", "位置"))
        asked_time = any(k in text for k in ("营业时间", "几点开门", "几点关门", "什么时候开门"))

        if candidates and (asked_ticket or asked_phone or asked_addr or asked_time) and not any(filters):
            # 检查是否复合查询（如门票+周边已提前返回）
            n, info = candidates[0]
            sess["last_entity_name"] = n
            sess["last_entity_domain"] = domain
            parts = []
            if asked_ticket and domain == "景点":
                parts.append(f"{n} 的门票价格是 **{info.get('门票')} 元**（参考评分 {info.get('评分') or '-'}，建议游玩 {info.get('游玩时间') or '-'}）")
            if asked_phone:
                parts.append(f"{n} 的联系电话是 **{info.get('电话') or '未收录'}**")
            if asked_addr:
                parts.append(f"{n} 的地址是 **{info.get('地址') or '未收录'}**（地铁：{info.get('地铁') or '未收录'}）")
            if asked_time and domain == "餐馆":
                parts.append(f"{n} 的营业时间是 **{info.get('营业时间') or '未收录'}**")
            if not parts:
                parts.append(f"为你找到 **{n}** 的详细信息：")
            out["reply"] = "\n".join(parts)
            out["filters"] = [f"名称：{n}"]
            out["cards"] = [card_from_record(domain, n, info) for n, info in candidates[:3]]
            out["total_hits"] = len(candidates)
            return out

        # 6. 常规列表检索（推荐/筛选）
        pool = candidates if candidates else self.dbs[domain]
        if candidates:
            filters.append(f"名称含「{specific_names[0]}」")

        matched = [pair for pair in pool if all(cond(pair[1]) for cond in constraints_ok)]
        # 便宜排序偏好
        sort_by_price = any(w in text for w in ("便宜", "实惠", "性价比高", "省钱")) and not filters
        if not sort_by_price and domain == "餐馆" and any("人均消费" in f for f in filters) and not re.search(r"(以上|高于|超过)", text):
            pass

        def rank_key(pair: tuple[str, dict]):
            info = pair[1]
            score = float(info.get("评分") or 0.0)
            price = info.get("价格") if domain == "酒店" else info.get("人均消费")
            price_v = float(price) if price is not None else 99999.0
            return (price_v, -score) if sort_by_price else (-score, price_v)

        matched.sort(key=rank_key)
        out["total_hits"] = len(matched)
        out["filters"] = filters

        if matched:
            unit = "家" if domain in ("餐馆", "酒店") else "个"
            # 无任何筛选条件的泛推荐：从高分候选池中随机抽取 8 个，避免每次打开都固定同几家造成“写死”观感
            if not filters:
                import random
                pool_top = matched[:min(len(matched), 150)]
                sample_pool = random.sample(pool_top, min(8, len(pool_top)))
                cards = [card_from_record(domain, n, i) for n, i in sample_pool]
                out["cards"] = cards
                top_desc = "、".join(f"{n}（评分 {i.get('评分') or '-'}）" for n, i in sample_pool[:3])
                out["reply"] = (
                    f"数据库中共有 **{len(matched)}** {unit}{domain}，我从评分较高的候选里为你随机挑选了 8 {unit}（每次提问都会换一批）：\n"
                    f"比如 {top_desc}，其余见下方卡片："
                )
            else:
                cards = [card_from_record(domain, n, i) for n, i in matched[:8]]
                out["cards"] = cards
                top_desc = "、".join(f"{n}（评分 {i.get('评分') or '-'}）" for n, i in matched[:3])
                out["reply"] = (
                    f"共找到 **{len(matched)}** {unit}符合【{'；'.join(filters)}】的{domain}。综合评分靠前的是：{top_desc}。\n"
                    f"下方卡片展示前 {min(len(matched), 8)} 个结果（共 {len(matched)} 个命中，含地址、电话等信息）："
                )
            if matched:
                sess["last_entity_name"] = matched[0][0]
                sess["last_entity_domain"] = domain
            return out

        # 7. 无结果时保留核心诉求（名称/菜品/设施），仅放宽价格与评分数值条件再试一次
        if hard_conds and soft_conds:
            relaxed_pool = candidates if candidates else self.dbs[domain]
            fallback = [p for p in relaxed_pool if all(c(p[1]) for c in soft_conds)]
            fallback.sort(key=rank_key)
            if fallback:
                out["cards"] = [card_from_record(domain, n, i) for n, i in fallback[:8]]
                out["total_hits"] = len(fallback)
                out["reply"] = (
                    f"严格按当前条件（{'；'.join(filters)}）没有找到完全匹配的{domain}。\n"
                    f"我保留了你要求的名称/菜品/设施，放宽了价格或评分限制，为你找到 {len(fallback)} 个较接近的结果供参考："
                )
                return out

        out["reply"] = f"抱歉，没有找到符合条件的{domain}。你可以试试放宽价格、评分或减少设施要求，比如：“推荐几家评分4.5分以上的餐馆”。"
        out["cards"] = []
        return out

    def _handle_metro(self, text: str, crf_slots: list[dict], sess: dict, out: dict) -> dict[str, Any]:
        # 优先用 CRF 出发地/目的地，再用“从A到B”正则和地名词典补充
        starts = [clean_entity_text(s["value"]) for s in crf_slots if s["slot_type"] == "地铁-出发地"]
        ends = [clean_entity_text(s["value"]) for s in crf_slots if s["slot_type"] == "地铁-目的地"]
        m = re.search(r"从(.{2,12}?)(?:到|至|去)(.{2,12}?)(?:怎么|坐|乘|地|$|，|。|\?|？)", text)
        if m:
            starts = starts or [clean_entity_text(m.group(1))]
            ends = ends or [clean_entity_text(m.group(2))]

        # 地铁词典匹配地名（metro_db 名称是地点，地铁字段是站点）
        places = self._find_dict_entities(text, "地铁")
        clean_places = []
        for p in places:
            if not any(p in q for q in clean_places):
                clean_places.append(p)
        # 过滤掉太泛的词（如“北京”）
        clean_places = [p for p in clean_places if len(p) >= 2]

        queries: list[str] = []
        for x in starts + ends:
            if x and len(x) >= 2 and x not in queries:
                queries.append(x)
        for p in clean_places:
            if p not in queries and not any(p in q or q in p for q in queries):
                queries.append(p)

        # 在 metro_db 中按名称包含查询对应站点
        lines = []
        cards = []
        seen_names = set()
        for q in queries[:4]:
            hits = [(n, i) for n, i in self.dbs["地铁"] if q in n or (i.get("地铁") and q in i["地铁"])]
            exact_hits = [(n, i) for n, i in hits if n == q]
            use_hits = exact_hits if exact_hits else hits
            if use_hits:
                station_strs = []
                for n, i in use_hits[:3]:
                    if i.get("地铁"):
                        station_strs.append(f"{n} → {i['地铁']}")
                    if n not in seen_names and len(cards) < 6:
                        cards.append(card_from_record("地铁", n, i))
                        seen_names.add(n)
                lines.append(f"关于「{q}」：附近相关站点记录为 " + "；".join(station_strs[:3]))
            else:
                lines.append(f"关于「{q}」：地铁数据库中暂未收录对应站点信息")

        out["total_hits"] = len(cards)
        out["cards"] = cards
        out["filters"] = [f"查询地点：{q}" for q in queries[:4]]
        if lines:
            out["reply"] = "我为你查询了 CrossWOZ 地铁站点数据：\n" + "\n".join(lines) + "\n（注：站点信息来自 CrossWOZ 静态数据库记录，实际换乘请以实时地图为准。）"
        else:
            out["reply"] = "没太看明白你要从哪里到哪里。可以试试这样说：“请问从颐和园到西直门坐地铁怎么去？”"
        return out

    def _handle_taxi(self, text: str, crf_slots: list[dict], sess: dict, out: dict) -> dict[str, Any]:
        start = next((clean_entity_text(s["value"]) for s in crf_slots if s["slot_type"] == "出租-出发地"), "")
        end = next((clean_entity_text(s["value"]) for s in crf_slots if s["slot_type"] == "出租-目的地"), "")
        m = re.search(r"从(.{2,12}?)(?:到|至|去)(.{2,12}?)(?:打车|$|，|。|\?|？)", text)
        if m:
            start = start or clean_entity_text(m.group(1))
            end = end or clean_entity_text(m.group(2))
        out["filters"] = [x for x in (f"出发地：{start}" if start else "", f"目的地：{end}" if end else "") if x]
        if start and end:
            out["reply"] = f"已识别你的打车需求：从 **{start}** 出发，前往 **{end}**。CrossWOZ 中的出租车库仅包含示意数据，未接入实时车辆调度接口。"
        else:
            out["reply"] = "请告诉我打车的出发地和目的地，例如：“打车从故宫去颐和园”。"
        return out
