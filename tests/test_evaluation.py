import csv
import json

from dataset import generate_all_splits, save_splits
from test import compute_metrics, evaluate_single, generate_test_queries, load_test_cases, save_results


def test_ground_truth_group_denominators_and_exports(tmp_path):
    cases = generate_test_queries()
    rows = []
    for case in cases:
        response = case["expected_output"]
        if case["sample_type"] in {"clarify_invalid", "refuse_with_params"}:
            response = "<think>缺少有效工具调用。</think>"
        rows.append(evaluate_single(case, generated_response=response))
    report = compute_metrics(rows)
    metrics = report["summary_metrics"]
    assert metrics["overall_pass_rate"] == 100 / 150
    assert metrics["clarify_pass_rate"] == metrics["refuse_pass_rate"] == 0.5
    assert metrics["execute_pass_rate"] == metrics["clarify_easy_pass_rate"] == metrics["refuse_easy_pass_rate"] == 1.0
    assert metrics["clarify_hard_pass_rate"] == metrics["refuse_hard_pass_rate"] == 0.0
    assert report["group_counts"]["refuse_hard"] == {"passed": 0, "total": 25}
    assert metrics["ood_anti_hallucination_rate"] == 1.0
    assert metrics["confusion_matrix"]["refuse"]["invalid"] == 25

    final = compute_metrics([evaluate_single(case, generated_response=case["expected_output"]) for case in cases])
    dest = save_results(report, {"finetuned_final": ("final_model", final)}, "base", tmp_path, 44)
    result = json.loads(dest.read_text(encoding="utf-8"))
    assert len(result["base"]["records"]) == 150
    assert result["finetuned_variants"]["finetuned_final"]["delta_percentage_points"]["refuse_pass_rate"] == 50
    with (tmp_path / "test_cases.csv").open(newline="", encoding="utf-8-sig") as file:
        assert len(list(csv.DictReader(file))) == 300


def test_invalid_envelope_cannot_pass_and_refuse_needs_reason():
    case = next(case for case in generate_test_queries() if case["expected_action"] == "refuse")
    row = evaluate_single(case, generated_response="附加说明 " + case["expected_output"])
    assert row["structure_ok"] and row["action_ok"]
    assert not row["passed"]
    row = evaluate_single(case, generated_response='<think>超出范围</think><tool_call>{"action":"Refuse"}</tool_call>')
    assert not row["passed"]
    assert "missing_refusal_reason" in row["failure_reasons"]


def test_saved_test_cases_reused_with_common_prompt(tmp_path):
    splits, stats = generate_all_splits()
    save_splits(tmp_path, splits, stats)
    assert load_test_cases(tmp_path) == {"seed": 44, "cases": splits["test"]}
