from collections import Counter

import pytest

from config import KNOWLEDGE_BASE, SYSTEM_PROMPT
from dataset import generate_all_splits, generate_split, generate_training_data, normalize_query
from utils import is_valid_order_id, parse_model_output, validate_tool_call


@pytest.fixture(scope="module")
def data():
    return generate_all_splits()


def test_split_quotas_and_isolation(data):
    splits, stats = data
    assert {name: len(cases) for name, cases in splits.items()} == {"train": 1200, "validation": 150, "test": 150}
    assert stats["train"]["action_counts"] == {"execute": 400, "clarify": 400, "refuse": 400}
    assert stats["train"]["sample_type_counts"] == {
        "execute": 400, "clarify_missing": 300, "clarify_invalid": 100,
        "refuse_plain": 300, "refuse_with_params": 100,
    }
    assert stats["train"]["missing_parameter_counts"] == {"user": 100, "order_id": 100, "user+order_id": 100}
    assert stats["train"]["invalid_format_counts"] == {"letters": 34, "short": 33, "long": 33}
    assert stats["train"]["three_state_coverage_rate"] >= 0.8

    for split in ("validation", "test"):
        assert stats[split]["action_counts"] == {"execute": 50, "clarify": 50, "refuse": 50}
        assert stats[split]["sample_type_counts"] == {
            "execute": 50, "clarify_missing": 25, "clarify_invalid": 25,
            "refuse_plain": 25, "refuse_with_params": 25,
        }
        assert stats[split]["kb_counts"]["execute"] == {"KB1": 25, "KB2": 25}
        assert stats[split]["kb_counts"]["clarify"] == {"KB1": 25, "KB2": 25}
    assert stats["train"]["kb_counts"]["execute"] == {"KB1": 200, "KB2": 200}
    queries = [normalize_query(case["query"]) for cases in splits.values() for case in cases]
    assert len(set(queries)) == len(queries)
    assert {name: stat["seed"] for name, stat in stats.items()} == {"train": 42, "validation": 43, "test": 44}


def test_cases_reproducible_and_consistent(data):
    splits, _ = data
    assert generate_split("train") == splits["train"]
    assert generate_split("test") == splits["test"]
    assert generate_split("test", seed=12) != splits["test"]

    for cases in splits.values():
        for case in cases:
            assert case["prompt"][0] == {"role": "system", "content": SYSTEM_PROMPT}
            assert case["prompt"][1]["content"] == case["query"]
            kb_id = case["expected_kb_id"]
            assert kb_id is None or kb_id in KNOWLEDGE_BASE
            assert set(case["expected_paras"]) <= {"user", "order_id"}
            assert set(case["expected_missing_paras"]) <= {"user", "order_id"}
            parsed = parse_model_output(case["expected_output"])
            assert parsed.format_ok
            assert validate_tool_call(parsed, case) == []
            if case["dirty_order_id"]:
                assert "order_id" in case["expected_missing_paras"]
                assert "order_id" not in case["expected_paras"]

    assert any("我不要退换货，我需要开发票" in case["query"] and case["expected_kb_id"] == "KB2"
               for case in splits["train"])
    assert is_valid_order_id("0123456789")


def test_arrow_does_not_add_null_parameters(data):
    pytest.importorskip("datasets")
    cases = data[0]["train"]
    arrow = generate_training_data(cases)
    assert len(arrow) == len(cases)
    assert Counter(arrow["expected_action"]) == {"execute": 400, "clarify": 400, "refuse": 400}
    for row, source in zip(arrow, cases, strict=True):
        assert validate_tool_call(parse_model_output(source["expected_output"]), row) == []
