import re

from utils import extract_think_text, parse_model_output, record_parse_error, validate_tool_call

_COT_TOKENIZER = None
_ACTION_KEYWORDS = {
    "execute": ("执行", "完整", "参数"),
    "clarify": ("追问", "缺少", "参数"),
    "refuse": ("拒绝", "超出"),
}


def configure_reward_tokenizer(tokenizer):
    global _COT_TOKENIZER
    _COT_TOKENIZER = tokenizer


def cot_token_count(text, tokenizer=None):
    if not text:
        return 0
    tokenizer = tokenizer if tokenizer is not None else _COT_TOKENIZER
    if tokenizer is None:
        raise RuntimeError("统计思考长度前需绑定 Qwen tokenizer")
    return len(tokenizer.encode(text, add_special_tokens=False))


def _trigram_counts(text):
    text = re.sub(r"\s+", "", text)
    total = max(0, len(text) - 2)
    return total, len({text[i:i + 3] for i in range(total)})


def repeat_ratio(text):
    total, unique = _trigram_counts(text)
    return 1 - unique / total if total else 0.0


def _is_repetitive(text):
    total, unique = _trigram_counts(text)
    # 精确比较 (total - unique) / total > 0.6，避免边界浮点误差。
    return 5 * (total - unique) > 3 * total


def format_reward_func(prompts, completions, **kwargs):
    rewards = []
    for completion in completions:
        parsed = parse_model_output(completion)
        record_parse_error(parsed)
        rewards.append(float(parsed.format_ok))
    return rewards


def action_reward_func(prompts, completions, expected_action, **kwargs):
    return [
        float(parse_model_output(completion).action == action)
        for completion, action in zip(completions, expected_action, strict=True)
    ]


def fulfillment_reward_func(
    prompts, completions, expected_action, expected_kb_id, expected_paras, expected_missing_paras, **kwargs
):
    rewards = []
    for completion, action, kb_id, paras, missing in zip(
        completions, expected_action, expected_kb_id, expected_paras, expected_missing_paras, strict=True,
    ):
        case = {
            "expected_action": action, "expected_kb_id": kb_id,
            "expected_paras": paras, "expected_missing_paras": missing,
        }
        rewards.append(float(not validate_tool_call(parse_model_output(completion), case)))
    return rewards


def anti_looping_reward_func(prompts, completions, **kwargs):
    return [-1.0 if _is_repetitive(extract_think_text(item)) else 0.0 for item in completions]


def cot_reward_func(prompts, completions, expected_action, **kwargs):
    rewards = []
    for completion, action in zip(completions, expected_action, strict=True):
        thought = extract_think_text(completion)
        if not thought:
            score = 0.0
        elif _is_repetitive(thought):
            score = -1.0
        elif cot_token_count(thought) < 8:
            score = 0.2
        elif any(word in thought for word in _ACTION_KEYWORDS[action]):
            score = 1.0
        elif any(word in thought for word in ("意图", "业务")):
            score = 0.8
        else:
            score = 0.5
        rewards.append(score)
    return rewards


def penalty_reward_func(prompts, completions, **kwargs):
    rewards = []
    for completion in completions:
        length = cot_token_count(extract_think_text(completion))
        rewards.append(max(0.0, min(1.0, (600 - length) / 300)) if length else 0.0)
    return rewards
