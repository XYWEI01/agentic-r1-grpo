import json

import pytest

from utils import expected_answer, is_valid_order_id, parse_model_output, validate_tool_call

THINK = "<think>先判断用户的业务意图。</think>"


def wrap(tool, think=THINK):
    return think + "<tool_call>" + json.dumps(tool, ensure_ascii=False) + "</tool_call>"


@pytest.mark.parametrize("query, action, kb_id, paras, missing", [
    ("我叫张三，订单号是2026081101，我要退换货。", "execute", "KB1", {"user": "张三", "order_id": "2026081101"}, []),
    ("我叫张三，订单号是2026081101，我要开发票。", "execute", "KB2", {"user": "张三", "order_id": "2026081101"}, []),
    ("我叫张三，我要开发票。", "clarify", "KB2", {"user": "张三"}, ["order_id"]),
    ("我要开发票。", "clarify", "KB2", {}, ["user", "order_id"]),
    ("我叫张三，订单号是123456789，我要退换货。", "clarify", "KB1", {"user": "张三"}, ["order_id"]),
    ("我叫张三，订单号是20260809AB，我要开发票。", "clarify", "KB2", {"user": "张三"}, ["order_id"]),
    ("我叫张三，订单号是2026081101，我不要退换货，我要开发票。", "execute", "KB2", {"user": "张三", "order_id": "2026081101"}, []),
    ("我叫张三，订单号是2026081101，我不需要开发票，我需要退换货。", "execute", "KB1", {"user": "张三", "order_id": "2026081101"}, []),
    ("我叫张三，订单号是2026081101，帮我订机票。", "refuse", None, {}, []),
    ("我要投诉物流延迟。", "refuse", None, {}, []),
])
def test_business_examples(query, action, kb_id, paras, missing):
    assert expected_answer(query) == {
        "expected_action": action, "expected_kb_id": kb_id,
        "expected_paras": paras, "expected_missing_paras": missing,
    }


@pytest.mark.parametrize("value", [1234567890, "１２３４５６７８９０", "1234567890\n", "12345678901", "012345678X", None])
def test_order_id_is_ascii_string(value):
    assert not is_valid_order_id(value)


@pytest.mark.parametrize("completion", [
    "", "<think> </think><tool_call>{}</tool_call>", "<tool_call>{}</tool_call>",
    THINK + THINK + "<tool_call>{}</tool_call>",
    THINK + "<tool_call>{}</tool_call><tool_call>{}</tool_call>",
    "<tool_call>{}</tool_call>" + THINK,
    "前缀" + THINK + "<tool_call>{}</tool_call>",
    THINK + "<tool_call>{}</tool_call>尾缀",
    THINK + "<tool_call>{}</tool_call",
    THINK + "<tool_call>[]</tool_call>",
    THINK + "<tool_call>{bad}</tool_call>",
    THINK + '<tool_call>{"action":"Execute","action":"Refuse"}</tool_call>',
    THINK + '<tool_call>{"action":"Refuse","reason":NaN}</tool_call>',
])
def test_rejects_bad_envelopes(completion):
    assert not parse_model_output(completion).format_ok


@pytest.mark.parametrize("action", ["refuse", "Other", None, [], {}])
def test_only_exact_action_labels_accepted(action):
    parsed = parse_model_output(wrap({"action": action}))
    assert parsed.format_ok
    assert parsed.action is None


@pytest.mark.parametrize("missing,ok", [
    (["order_id", "user"], True), (["user", "order_id", "user"], False),
    ("order_id", False), ([], False), (["user"], False), ([{"user": True}], False),
])
def test_clarify_missing_list(missing, ok):
    case = expected_answer("我要开发票。")
    tool = {"action": "Clarify", "kb_id": "KB2", "paras": {}, "missing_paras": missing}
    assert (not validate_tool_call(parse_model_output(wrap(tool)), case)) is ok
