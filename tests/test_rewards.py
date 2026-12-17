import json
import math
import os
from pathlib import Path

import pytest

from rewards import (
    action_reward_func, anti_looping_reward_func, configure_reward_tokenizer,
    cot_reward_func, format_reward_func, fulfillment_reward_func, penalty_reward_func, repeat_ratio,
)
from train import TRAIN_REWARD_WEIGHTS, check_prompt_lengths
from utils import expected_answer, expected_tool_call
from dataset import generate_all_splits


class FixedLengthTokenizer:
    def __init__(self, count):
        self.count = count

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(range(self.count))


@pytest.mark.parametrize("thought,length,action,score", [
    ("", 8, "execute", 0.0),
    ("参数完整", 7, "execute", 0.2),
    ("接下来请阅读这条新的请求", 8, "execute", 0.5),
    ("仔细查看用户意图与真实请求", 8, "execute", 0.8),
    ("所有参数已经完整，可以执行", 8, "execute", 1.0),
    ("缺少订单号，需要追问", 8, "clarify", 1.0),
    ("用户诉求超出支持范围，应当拒绝", 8, "refuse", 1.0),
    ("仔细查看用户意图，可执行", 8, "refuse", 0.8),
    ("执行" * 30, 8, "execute", -1.0),
])
def test_cot_ladder(monkeypatch, thought, length, action, score):
    import rewards

    monkeypatch.setattr(rewards, "_COT_TOKENIZER", FixedLengthTokenizer(length))
    assert cot_reward_func([], [f"<think>{thought}</think>"], expected_action=[action]) == [score]


def test_repetition_strict_boundary():
    boundary = "abababa"
    assert repeat_ratio(boundary) == 0.6
    assert anti_looping_reward_func([], [f"<think>{boundary}</think>", "<think>abababab</think>"]) == [0.0, -1.0]


@pytest.mark.parametrize("length,score", [(299, 1.0), (300, 1.0), (301, 299/300), (450, 0.5), (600, 0.0), (601, 0.0)])
def test_efficiency_boundaries(monkeypatch, length, score):
    import rewards

    monkeypatch.setattr(rewards, "_COT_TOKENIZER", FixedLengthTokenizer(length))
    assert penalty_reward_func([], ["<think>简短说明</think>", "<think> </think>", ""]) == [score, 0.0, 0.0]


def test_format_and_action_rewards():
    out = '<think>业务超出范围。</think><tool_call>{"action":"Refuse"}</tool_call>'
    duplicate = out.replace('"Refuse"', '"Execute","action":"Refuse"')
    assert format_reward_func([], [out, duplicate, out.replace("</think>", "")]) == [1.0, 0.0, 0.0]
    assert action_reward_func([], [out, out, duplicate], expected_action=["refuse", "execute", "refuse"]) == [1.0, 0.0, 0.0]
    assert math.isclose(sum(TRAIN_REWARD_WEIGHTS), 1.0)
    assert TRAIN_REWARD_WEIGHTS == [0.15, 0.30, 0.25, 0.20, 0.10, 0.0]


@pytest.mark.parametrize("query,changes,score", [
    ("我叫张三，订单号是0123456789，我要退换货。", {}, 1.0),
    ("我叫张三，订单号是0123456789，我要退换货。", {"paras": {"user": "张三", "order_id": 123456789}}, 0.0),
    ("我叫张三，订单号是0123456789，我要退换货。", {"paras": {"user": "李四", "order_id": "0123456789"}}, 0.0),
    ("我叫张三，订单号是0123456789，我要退换货。", {"paras": {"user": "张三", "order_id": "0123456789", "note": "x"}}, 0.0),
    ("我叫张三，订单号是ABC123，我要开发票。", {"paras": {"user": "张三", "order_id": "ABC123"}}, 0.0),
    ("我叫张三，订单号是ABC123，我要开发票。", {"paras": {}}, 0.0),
    ("我叫张三，订单号是ABC123，我要开发票。", {"action": "Execute"}, 0.0),
    ("帮我订机票。", {"reason": None}, 0.0),
    ("帮我订机票。", {"reason": "稍后再试"}, 0.0),
    ("帮我订机票。", {"reason": "抱歉，业务超出支持范围！"}, 1.0),
])
def test_structure_scoring_matches_evaluation(query, changes, score):
    from test import evaluate_single

    case = expected_answer(query)
    tool = {**expected_tool_call(case), **changes}
    out = f"<think>业务判断。</think><tool_call>{json.dumps(tool, ensure_ascii=False)}</tool_call>"
    metadata = {key: [value] for key, value in case.items()}
    assert fulfillment_reward_func([], [out], **metadata) == [score]
    result = evaluate_single(case, generated_response=out)
    assert result["structure_ok"] is bool(score)
    assert result["passed"] is bool(score)


def test_real_qwen_tokenizer_and_prompt_lengths():
    tokenizer_path = Path(os.environ.get("QWEN_TOKENIZER_TEST_PATH", "Qwen2.5-3B-Instruct-Local"))
    if not (tokenizer_path / "tokenizer_config.json").is_file():
        pytest.skip("需要本地 Qwen2.5-3B-Instruct tokenizer")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    splits, _ = generate_all_splits()
    text = '<think>用户意图超出业务范围。</think><tool_call>{"action":"Refuse"}</tool_call>'
    assert tokenizer.decode(tokenizer.encode(text, add_special_tokens=False), skip_special_tokens=True) == text
    lengths = check_prompt_lengths(tokenizer, splits)
    assert max(lengths["max_prompt_tokens"].values()) <= lengths["prompt_token_budget"]
    configure_reward_tokenizer(tokenizer)
    try:
        assert penalty_reward_func([], ["<think>用户希望办理退换货。</think>"]) == [1.0]
    finally:
        configure_reward_tokenizer(None)
