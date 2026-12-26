# -*- coding: utf-8 -*-
"""对话式查询助手与后端数值解析逻辑的单元测试。"""

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from webapp.nlu_service import CrossWOZAssistant, clean_entity_text, parse_numeric_range
from webapp.server import PROJECT_ROOT, create_app

ROOT = Path(__file__).resolve().parent.parent


def test_parse_price_does_not_confuse_score():
    lo, hi, desc = parse_numeric_range("帮我找人均消费100元以内、评分4.5分以上的烤鸭店", "price")
    assert lo is None and hi == 100.0


def test_parse_score_does_not_confuse_price():
    lo, hi, desc = parse_numeric_range("帮我找人均消费100元以内、评分4.5分以上的烤鸭店", "score")
    assert lo == 4.5 and hi is None and "4.5" in desc


def test_parse_price_interval_and_left_right():
    lo, hi, _ = parse_numeric_range("预算300到500元的酒店", "price")
    assert (lo, hi) == (300.0, 500.0)
    lo, hi, _ = parse_numeric_range("价格在80元左右的餐馆", "price")
    assert lo == pytest.approx(64.0) and hi == pytest.approx(96.0)


def test_clean_entity_text():
    assert clean_entity_text("想吃烤鸭") == "烤鸭"
    assert clean_entity_text("元") == ""
    assert clean_entity_text("颐和园") == "颐和园"


@pytest.fixture(scope="module")
def assistant() -> CrossWOZAssistant:
    ckpt = ROOT / "checkpoints" / "best_model.pt"
    if not ckpt.exists():
        pytest.skip("需要训练或放置模型权重到 checkpoints/best_model.pt 后再运行 Web 集成测试")
    return CrossWOZAssistant(ckpt, ROOT / "data" / "raw" / "database")


def test_restaurant_filter_and_cards(assistant: CrossWOZAssistant):
    r = assistant.chat("t_rest", "帮我找一家人均消费100元以内、评分4.5分以上的餐馆")
    assert r["domain"] == "餐馆"
    assert r["total_hits"] > 0 and r["cards"]
    for c in r["cards"]:
        assert "人均消费" not in c["name"]  # 卡片结构正常
    assert any("人均消费" in f for f in r["filters"])
    assert any("评分" in f for f in r["filters"])


def test_hotel_facilities_and_price(assistant: CrossWOZAssistant):
    r = assistant.chat("t_hotel", "有没有带健身房和游泳池的酒店，预算300到500元")
    assert r["domain"] == "酒店"
    assert r["total_hits"] > 0
    for _, info in [(c["name"], None) for c in r["cards"]]:
        pass
    # 校验返回的每张卡片确实含对应设施（对照数据库）
    for c in r["cards"]:
        info = assistant.by_name["酒店"][c["name"]]
        assert 300 <= info["价格"] <= 500
        assert "健身房" in info["酒店设施"]
        assert any("泳池" in f or "游泳池" in f for f in info["酒店设施"])


def test_attraction_ticket_and_context_followup(assistant: CrossWOZAssistant):
    r1 = assistant.chat("t_ctx", "颐和园门票多少钱？")
    assert r1["domain"] == "景点" and r1["cards"][0]["name"] == "颐和园"
    assert "20" in r1["reply"]

    # 指代追问电话（继承上一轮的颐和园）
    r2 = assistant.chat("t_ctx", "它电话多少？")
    assert "颐和园" in r2["reply"] and "电话" in r2["reply"]

    # 追问周边酒店（继承颐和园作为参照锚点，而不是匹配名字含颐和园的酒店）
    r3 = assistant.chat("t_ctx", "周边有什么酒店？")
    assert r3["domain"] == "酒店" and r3["total_hits"] > 0
    assert "颐和园" in r3["reply"] and "富驿时尚" in r3["reply"] or "周边" in r3["reply"]
    assert any(c["name"] == "富驿时尚酒店(北京中关村店)" for c in r3["cards"])


def test_dish_search_and_greeting(assistant: CrossWOZAssistant):
    r = assistant.chat("t_dish", "我想吃干炸素丸子，推荐几家餐馆")
    assert r["total_hits"] > 0 and "干炸素丸子" in r["filters"][0]
    g = assistant.chat("t_greet", "你好")
    assert g["domain"] == "通用" and not g["cards"]


def test_pronoun_followup_after_recommendation(assistant: CrossWOZAssistant):
    r1 = assistant.chat("t_pron", "帮我找一家人均消费100元以内、评分4.5分以上的烤鸭店")
    assert r1["domain"] == "餐馆" and r1["cards"]
    first_name = r1["cards"][0]["name"]
    r2 = assistant.chat("t_pron", "它电话多少？")
    assert r2["domain"] == "餐馆"
    assert first_name in r2["reply"] and "电话" in r2["reply"]


def test_starlette_routes_exist():
    app = create_app()
    paths = {r.path for r in app.routes if hasattr(r, "path")}
    assert {"/", "/api/health", "/api/chat", "/api/reset"}.issubset(paths)
