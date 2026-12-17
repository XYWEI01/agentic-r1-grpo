import argparse
import csv
import gc
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import utils
from config import INFERENCE_CONFIG, RESULTS_BASE_DIR, SPLIT_CONFIG, TRAIN_MODEL_CONFIG
from dataset import generate_split, split_stats, write_json
from rewards import cot_token_count
from utils import (
    ACTIONS, build_prompt, find_latest_lora_result, get_best_ckpt_path, get_final_ckpt_path,
    normalize_completion, parse_model_output, resolve_model_path, validate_tool_call,
)

LOGGER = logging.getLogger(__name__)

PASS_GROUPS = {
    "overall": (None, None),
    "execute": ("expected_action", "execute"),
    "clarify": ("expected_action", "clarify"),
    "refuse": ("expected_action", "refuse"),
    "clarify_easy": ("sample_type", "clarify_missing"),
    "clarify_hard": ("sample_type", "clarify_invalid"),
    "refuse_easy": ("sample_type", "refuse_plain"),
    "refuse_hard": ("sample_type", "refuse_with_params"),
}


def generate_test_queries(seed=None):
    return generate_split("test", seed=seed)


def _generate(case, model, tokenizer, device):
    import torch

    inputs = tokenizer.apply_chat_template(
        case["prompt"], add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, **INFERENCE_CONFIG, use_cache=True)
    return tokenizer.decode(outputs[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def evaluate_single(case, model=None, tokenizer=None, device="cuda", generated_response=None):
    started_at = time.perf_counter()
    if generated_response is None:
        if model is None or tokenizer is None:
            raise ValueError("生成响应需要 model 和 tokenizer")
        generated_response = _generate(case, model, tokenizer, device)
    response = normalize_completion(generated_response)
    parsed = parse_model_output(response)
    utils.record_parse_error(parsed)
    failure_reasons = validate_tool_call(parsed, case)
    action_ok = parsed.action == case["expected_action"]
    structure_ok = not failure_reasons
    payload = parsed.tool or {}
    predicted_paras = payload.get("paras")
    if not isinstance(predicted_paras, dict):
        predicted_paras = {}
    expected_paras = case["expected_paras"]
    if isinstance(expected_paras, str):
        expected_paras = json.loads(expected_paras)
    correct_paras = sum(
        key in expected_paras and expected_paras[key] == value
        for key, value in predicted_paras.items()
    )
    think_length = cot_token_count(parsed.think, tokenizer) if tokenizer is not None else None
    return {
        **case,
        "response": response,
        "predicted_action": parsed.action,
        "predicted_tool_call": parsed.tool,
        "format_ok": parsed.format_ok,
        "action_ok": action_ok,
        "structure_ok": structure_ok,
        "passed": parsed.format_ok and action_ok and structure_ok,
        "failure_reasons": ([parsed.error] if parsed.error else []) + failure_reasons,
        "parameter_true_positives": correct_paras,
        "parameter_predictions": len(predicted_paras),
        "kb_ok": case["expected_kb_id"] is not None and payload.get("kb_id") == case["expected_kb_id"],
        "think_length": think_length,
        "latency_seconds": time.perf_counter() - started_at,
    }


def evaluate_case(case, model, tokenizer, device="cuda"):
    started_at = time.perf_counter()
    try:
        return evaluate_single(case, model, tokenizer, device)
    except RuntimeError as exc:
        LOGGER.warning("样本 %s 生成失败：%s", case["case_id"], exc)
        record = evaluate_single(case, tokenizer=tokenizer, generated_response="")
        record["failure_reasons"].insert(0, f"inference_error:{exc}")
        record["latency_seconds"] = time.perf_counter() - started_at
        return record


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def compute_metrics(results):
    counts = {}
    metrics = {"total": len(results)}
    for group, (field, value) in PASS_GROUPS.items():
        records = results if field is None else [row for row in results if row[field] == value]
        count = sum(row["passed"] for row in records)
        counts[group] = {"passed": count, "total": len(records)}
        metrics[f"{group}_pass_rate"] = _ratio(count, len(records))

    actions = tuple(ACTIONS.values())
    confusion = {action: dict.fromkeys((*actions, "invalid"), 0) for action in actions}
    for row in results:
        confusion[row["expected_action"]][row["predicted_action"] or "invalid"] += 1
    predicted_clarify = [row for row in results if row["predicted_action"] == "clarify"]
    ood = [row for row in results if row["expected_action"] == "refuse"]
    in_scope = [row for row in results if row["expected_kb_id"] is not None]
    lengths = [row["think_length"] for row in results if row["think_length"] is not None]
    metrics.update(
        format_accuracy=_ratio(sum(row["format_ok"] for row in results), len(results)),
        tri_state_accuracy=_ratio(sum(row["action_ok"] for row in results), len(results)),
        clarification_precision=_ratio(sum(row["structure_ok"] for row in predicted_clarify), len(predicted_clarify)),
        ood_anti_hallucination_rate=_ratio(sum(row["predicted_action"] != "execute" for row in ood), len(ood)),
        kb_routing_accuracy=_ratio(sum(row["kb_ok"] for row in in_scope), len(in_scope)),
        parameter_precision=_ratio(
            sum(row["parameter_true_positives"] for row in results),
            sum(row["parameter_predictions"] for row in results),
        ),
        confusion_matrix=confusion,
        average_think_length=_ratio(sum(lengths), len(lengths)) if lengths else None,
        average_latency_seconds=_ratio(sum(row["latency_seconds"] for row in results), len(results)),
    )
    return {"summary_metrics": metrics, "group_counts": counts, "records": results}


def load_test_cases(result_dir):
    target = Path(result_dir) / "test_cases.json"
    if target.is_file():
        dataset = json.loads(target.read_text(encoding="utf-8"))
        cases = dataset["cases"]
        split_stats("test", cases)
        if any(case["prompt"] != build_prompt(case["query"]) for case in cases):
            raise ValueError("保存的测试集使用了其他版本的系统 Prompt")
        return dataset
    dataset = {"seed": SPLIT_CONFIG["test"]["seed"], "cases": generate_test_queries()}
    return dataset


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_results(base_report, variants, base_name, output_dir, test_seed):
    output_dir = Path(output_dir)
    base_metrics = base_report["summary_metrics"]
    models = {"base": (base_name, base_report), **variants}
    variant_reports = {}
    metric_rows = []
    case_rows = []
    for name, (path, report) in models.items():
        metrics = report["summary_metrics"]
        deltas = {
            key: (metrics[key] - base_metrics[key]) * 100
            for key in metrics if key.endswith(("_rate", "_accuracy", "_precision"))
        }
        if name != "base":
            variant_reports[name] = {"model_path": path, "report": report, "delta_percentage_points": deltas}
        for metric, value in metrics.items():
            counts = report["group_counts"].get(metric.removesuffix("_pass_rate"), {})
            metric_rows.append({
                "model": name, "metric": metric,
                "value": json.dumps(value) if isinstance(value, dict) else value,
                "delta_percentage_points": deltas.get(metric), **counts,
            })
        for row in report["records"]:
            case_rows.append({
                "model": name, **row,
                "failure_reasons": json.dumps(row["failure_reasons"], ensure_ascii=False),
            })

    output = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "test_seed": test_seed,
        "num_queries": base_metrics["total"],
        "base_model": base_name,
        "base": base_report,
        "finetuned_variants": variant_reports,
    }
    _write_csv(
        output_dir / "test_metrics.csv",
        ("model", "metric", "value", "passed", "total", "delta_percentage_points"), metric_rows,
    )
    _write_csv(
        output_dir / "test_cases.csv",
        (
            "model", "case_id", "query", "sample_type", "difficulty", "dirty_order_id",
            "expected_output", "response", "expected_action", "predicted_action",
            "format_ok", "action_ok", "structure_ok", "passed", "failure_reasons",
            "think_length", "latency_seconds",
        ),
        case_rows,
    )
    target = output_dir / "test_results.json"
    write_json(target, output)
    utils.flush_error_stats()
    return target


def load_and_evaluate(base_path, adapter_path, cases, label):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm

    tokenizer = AutoTokenizer.from_pretrained(base_path)
    model = AutoModelForCausalLM.from_pretrained(
        base_path, dtype=getattr(torch, TRAIN_MODEL_CONFIG["torch_dtype"]), device_map={"": 0},
    )
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    try:
        records = [
            evaluate_case(case, model, tokenizer) for case in tqdm(cases, desc=label)
        ]
        return compute_metrics(records)
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="比较 Base、GRPO Final 与 GRPO Best")
    parser.add_argument("model_path", nargs="?")
    args = parser.parse_args()
    result_dir = (
        resolve_model_path(args.model_path, RESULTS_BASE_DIR)
        if args.model_path else find_latest_lora_result(RESULTS_BASE_DIR)
    )
    if result_dir is None:
        parser.error("未找到训练结果目录")
    variants = {
        label: path
        for label, path in (
            ("finetuned_final", get_final_ckpt_path(result_dir)),
            ("finetuned_best", get_best_ckpt_path(result_dir)),
        )
        if Path(path, "adapter_config.json").is_file()
    }
    if not variants:
        parser.error("结果目录中未找到 Final 或 Best LoRA adapter")
    base_path = TRAIN_MODEL_CONFIG["base_model_name"]
    if not Path(base_path, "config.json").is_file():
        parser.error(f"未找到基座模型：{base_path}")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("独立评测需要 CUDA GPU")

    dataset = load_test_cases(result_dir)
    result_dir = Path(result_dir)
    output_dir = result_dir
    if any((result_dir / name).exists() for name in (
        "test_results.json", "test_metrics.csv", "test_cases.csv", "test_error_stats.json",
    )):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = result_dir / f"evaluation_{stamp}"
        output_dir.mkdir()

    if not (output_dir / "test_cases.json").exists():
        write_json(output_dir / "test_cases.json", dataset)
    utils.configure_error_stats_path(output_dir / "test_error_stats.json")
    base = load_and_evaluate(base_path, None, dataset["cases"], "Qwen2.5-3B-Instruct Base")
    reports = {
        label: (path, load_and_evaluate(base_path, path, dataset["cases"], label))
        for label, path in variants.items()
    }
    for label, (_, report) in {"base": (base_path, base), **reports}.items():
        rate = report["summary_metrics"]["overall_pass_rate"]
        delta = (rate - base["summary_metrics"]["overall_pass_rate"]) * 100
        print(f"{label} 总体通过率 {rate:.2%}，较 Base {delta:+.2f} pp")
    print(f"评测报告已保存到 {save_results(base, reports, base_path, output_dir, dataset['seed'])}")


if __name__ == "__main__":
    main()
