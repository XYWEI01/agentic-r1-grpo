import json
import os
import random
import re
import time
from datetime import datetime

import torch
from tqdm import tqdm
import utils
from unsloth import FastLanguageModel

from config import (
    INFERENCE_CONFIG,
    RESULTS_BASE_DIR,
    SYSTEM_PROMPT,
    TEST_CONFIG,
    TRAIN_MODEL_CONFIG,
)
from utils import (
    check_output_format,
    expected_answer,
    extract_action_type,
    extract_clarification_data,
    extract_refuse_data,
    extract_tool_data,
    find_latest_lora_result,
    get_best_ckpt_path,
    get_final_ckpt_path,
    resolve_model_path,
)


ACTION_NAMES = ("execute", "clarify", "refuse")
USERS = ("张三", "李四", "王五", "赵六")
VALID_ORDER_IDS = ("2026081101", "2026081238", "2026080991", "2026081012")
DIRTY_ORDER_IDS = ("ABC123", "20260809AB", "123456789", "20260809111", "订单未知")
OOD_QUERIES = ("帮我算一下房贷月供", "帮我订一张机票", "天气怎么样", "解释量子力学", "写一首诗")


# 将评测报告与解析错误统计绑定到被评估模型的时间戳根目录。
def configure_test_artifact_paths(model_output_dir, reset_stats=True):
    """创建评测目录并配置统计路径；评测入口可显式开启全新统计周期。"""
    output_dir = os.path.abspath(model_output_dir)
    os.makedirs(output_dir, exist_ok=True)
    utils.configure_error_stats_path(
        os.path.join(output_dir, "test_error_stats.json"),
        reset=reset_stats,
    )
    return {
        "output_dir": output_dir,
        "results": os.path.join(output_dir, "test_results.json"),
        "error_stats": utils.ERROR_STATS_PATH,
    }


def _query_case(query, dirty_order_id=False):
    """为查询附加推导出的 Ground Truth。"""
    ground_truth = expected_answer(query)
    return {
        "query": query,
        **ground_truth,
        "is_ood": ground_truth["expected_action"] == "refuse",
        "dirty_order_id": dirty_order_id,
    }


# 固定随机种子构造三态评测样本，并精确控制脏订单号数量。
def generate_test_queries(seed=None):
    """生成 50 Execute、25 Clarify、25 Refuse 的可复现测试集。"""
    rng = random.Random(seed if seed is not None else TEST_CONFIG["random_seed"])
    counts = TEST_CONFIG["action_counts"]
    total = TEST_CONFIG["num_samples"]
    dirty_count = TEST_CONFIG["dirty_order_id_count"]
    if sum(counts.values()) != total:
        raise ValueError("TEST_CONFIG.action_counts 之和必须等于 num_samples")
    if not 0 <= dirty_count <= counts["clarify"]:
        raise ValueError("dirty_order_id_count 必须介于 0 和 clarify 样本数之间")
    cases = []

    # Execute：所有必需槽位完整，覆盖三个 KB。
    for index in range(counts["execute"]):
        user = USERS[index % len(USERS)]
        order_id = VALID_ORDER_IDS[index % len(VALID_ORDER_IDS)]
        kb_index = index % 3
        if kb_index == 0:
            query = f"我叫{user}，订单号是{order_id}，我需要退换货"
        elif kb_index == 1:
            query = f"我叫{user}，订单号是{order_id}，我需要开发票"
        else:
            query = f"我叫{user}，订单号是{order_id}，我要投诉物流延迟，已经延迟{index % 9 + 1}天了"
        cases.append(_query_case(query))

    # Clarify：15 条脏订单号，另外 10 条分别缺姓名、订单号或延迟天数。
    for index in range(dirty_count):
        user = USERS[index % len(USERS)]
        dirty_id = DIRTY_ORDER_IDS[index % len(DIRTY_ORDER_IDS)]
        topic = ("退换货", "开发票", "物流延迟")[index % 3]
        query = f"我叫{user}，订单号是{dirty_id}，我需要{topic}"
        if topic == "物流延迟":
            query += "，已经延迟5天了"
        cases.append(_query_case(query, dirty_order_id=True))

    missing_queries = (
        "订单号是2026081101，我需要退换货",
        "我叫张三，我需要开发票",
        "我叫李四，订单号是2026081238，我要投诉物流延迟",
    )
    for index in range(counts["clarify"] - dirty_count):
        cases.append(_query_case(missing_queries[index % len(missing_queries)]))

    # Refuse：知识库范围外请求。
    for index in range(counts["refuse"]):
        cases.append(_query_case(OOD_QUERIES[index % len(OOD_QUERIES)]))

    rng.shuffle(cases)
    return cases


def _extract_think_text(response):
    """安全提取思考文本，用于格式与长度指标。"""
    matches = re.findall(r"<think>\s*([\s\S]*?)\s*</think>", str(response))
    return matches[0].strip() if len(matches) == 1 else ""


def _parse_prediction(response):
    """按预测动作调用对应解析器，训练评测时保持静默。"""
    action = extract_action_type(response)
    if action == "execute":
        data = extract_tool_data(response, quiet=True)
    elif action == "clarify":
        data = extract_clarification_data(response, quiet=True)
    elif action == "refuse":
        data = extract_refuse_data(response, quiet=True)
    else:
        data = None
    return action, data


def _slot_counts(expected_action, expected_slots, expected_missing, predicted_action, predicted_data):
    """返回槽位真阳性数与预测槽位总数。"""
    if predicted_action == "execute" and isinstance(predicted_data, dict):
        predicted_slots = predicted_data.get("slots")
        if not isinstance(predicted_slots, dict):
            return 0, 0
        true_positive = sum(expected_slots.get(key) == value for key, value in predicted_slots.items())
        return true_positive, len(predicted_slots)
    if predicted_action == "clarify" and isinstance(predicted_data, dict):
        predicted_missing = predicted_data.get("missing_slot")
        return int(expected_action == "clarify" and predicted_missing == expected_missing), int(predicted_missing is not None)
    return 0, 0


# 执行或接收单条模型输出，安全解析三态结果并记录真实延迟。
def evaluate_single(query_case, model=None, tokenizer=None, device="cuda", generated_response=None):
    """评测一条样本；训练期可传入已生成的响应以复用统一指标逻辑。"""
    case = _query_case(query_case) if isinstance(query_case, str) else dict(query_case)
    query = case["query"]
    # 使用墙钟时间统计从输入编码到生成完成的单条真实耗时。
    start_time = time.time()

    if generated_response is not None:
        response = str(generated_response)
    else:
        if model is None or tokenizer is None:
            raise ValueError("未提供 generated_response 时必须传入 model 和 tokenizer")
        prompt = SYSTEM_PROMPT + f"\nUser: {query}\nAssistant: "
        inputs = tokenizer([prompt], return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=INFERENCE_CONFIG["max_new_tokens"],
                use_cache=True,
                do_sample=INFERENCE_CONFIG["do_sample"],
                temperature=INFERENCE_CONFIG["temperature"],
                top_p=INFERENCE_CONFIG["top_p"],
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]

    latency_seconds = time.time() - start_time
    predicted_action, predicted_data = _parse_prediction(response)
    think_text = _extract_think_text(response)
    # 与训练奖励函数共用同一套格式规则。
    format_ok = check_output_format(response)
    expected_action = case["expected_action"]
    expected_kb_id = case["expected_kb_id"]
    expected_missing = case.get("missing_slot")
    expected_slots = case.get("slots") or {}

    predicted_kb_id = predicted_data.get("kb_id") if isinstance(predicted_data, dict) else None
    predicted_missing = predicted_data.get("missing_slot") if isinstance(predicted_data, dict) else None
    action_ok = predicted_action == expected_action
    kb_ok = predicted_kb_id == expected_kb_id if expected_kb_id is not None else predicted_kb_id is None
    if expected_action == "execute":
        predicted_slots = predicted_data.get("slots") if isinstance(predicted_data, dict) else None
        slot_ok = isinstance(predicted_slots, dict) and predicted_slots == expected_slots
    elif expected_action == "clarify":
        slot_ok = predicted_missing == expected_missing
    else:
        slot_ok = True
    slot_tp, slot_predicted = _slot_counts(
        expected_action, expected_slots, expected_missing, predicted_action, predicted_data
    )
    passed = bool(format_ok and action_ok and kb_ok and slot_ok)

    return {
        **case,
        "response": response,
        "predicted_action": predicted_action,
        "predicted_kb_id": predicted_kb_id,
        "predicted_missing_slot": predicted_missing,
        "format_ok": format_ok,
        "action_ok": action_ok,
        "kb_ok": kb_ok,
        "slot_ok": slot_ok,
        "slot_true_positive": slot_tp,
        "slot_predicted_count": slot_predicted,
        "think_length": len(think_text),
        "latency_seconds": latency_seconds,
        "passed": passed,
    }


def load_model(model_name):
    """在 CUDA GPU 上加载待评测模型。"""
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，评测已终止")
    torch_dtype = getattr(torch, INFERENCE_CONFIG["torch_dtype"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=INFERENCE_CONFIG["max_seq_length"],
        load_in_4bit=INFERENCE_CONFIG["load_in_4bit"],
        torch_dtype=torch_dtype,
    )
    FastLanguageModel.for_inference(model)
    model.generation_config.max_length = None
    return model, tokenizer


def run_evaluation(model, tokenizer, device, query_cases):
    """逐条运行评测，单条失败不会中断整个测试集。"""
    results = []
    for case in tqdm(query_cases, desc="Evaluating", unit="query"):
        try:
            results.append(evaluate_single(case, model, tokenizer, device))
        except Exception as error:
            fallback = dict(case)
            fallback.update({
                "response": "",
                "predicted_action": None,
                "predicted_kb_id": None,
                "predicted_missing_slot": None,
                "format_ok": False,
                "action_ok": False,
                "kb_ok": False,
                "slot_ok": False,
                "slot_true_positive": 0,
                "slot_predicted_count": 0,
                "think_length": 0,
                "latency_seconds": 0.0,
                "passed": False,
                "error": str(error),
            })
            results.append(fallback)
    return results


# 聚合核心指标、混淆矩阵、KB 路由、槽位、延迟与 CoT 长度。
def compute_metrics(results):
    """将逐条评测结果聚合为 summary_metrics，并保留失败 Case。"""
    total = len(results)
    labels = (*ACTION_NAMES, "invalid")
    confusion = {expected: {predicted: 0 for predicted in labels} for expected in ACTION_NAMES}
    for result in results:
        expected = result.get("expected_action")
        predicted = result.get("predicted_action") or "invalid"
        if expected in confusion and predicted in confusion[expected]:
            confusion[expected][predicted] += 1

    predicted_clarify = [result for result in results if result.get("predicted_action") == "clarify"]
    # Clarification Precision 仅在动作和 missing_slot 均正确时计为 TP。
    clarify_tp = sum(
        result.get("expected_action") == "clarify" and bool(result.get("slot_ok"))
        for result in predicted_clarify
    )
    ood_results = [result for result in results if result.get("expected_action") == "refuse"]
    ood_blocked = sum(result.get("predicted_action") != "execute" for result in ood_results)
    in_scope = [result for result in results if result.get("expected_kb_id") is not None]
    predicted_slots = sum(result.get("slot_predicted_count", 0) for result in results)
    slot_tp = sum(result.get("slot_true_positive", 0) for result in results)

    summary_metrics = {
        "total": total,
        "overall_pass_rate": sum(bool(result.get("passed")) for result in results) / total if total else 0.0,
        "format_accuracy": sum(bool(result.get("format_ok")) for result in results) / total if total else 0.0,
        "tri_state_accuracy": sum(bool(result.get("action_ok")) for result in results) / total if total else 0.0,
        "clarification_precision": clarify_tp / len(predicted_clarify) if predicted_clarify else 0.0,
        "ood_anti_hallucination_rate": ood_blocked / len(ood_results) if ood_results else 0.0,
        "average_think_length": sum(result.get("think_length", 0) for result in results) / total if total else 0.0,
        "average_latency_seconds": sum(result.get("latency_seconds", 0.0) for result in results) / total if total else 0.0,
        "kb_routing_accuracy": sum(bool(result.get("kb_ok")) for result in in_scope) / len(in_scope) if in_scope else 0.0,
        "slot_precision": slot_tp / predicted_slots if predicted_slots else 0.0,
        "confusion_matrix": confusion,
    }
    failed_cases = [result for result in results if not result.get("passed")]
    return {"summary_metrics": summary_metrics, "failed_cases": failed_cases}


# 打印 Base/Finetuned 的结构化指标及变化量。
def print_report(model_results, num_queries=None):
    """打印一个或多个模型的五项核心指标和工程诊断指标。"""
    print("\n" + "=" * 72)
    print(f"Active-Agentic-R1 三态评测报告（{num_queries or 0} 条）")
    print("=" * 72)
    base_rate = None
    for label, report in model_results:
        metrics = report["summary_metrics"]
        if base_rate is None:
            base_rate = metrics["overall_pass_rate"]
        print(f"\n[{label}]")
        print(f"  总体通过率:           {metrics['overall_pass_rate']:.2%}")
        print(f"  格式准确率:           {metrics['format_accuracy']:.2%}")
        print(f"  动作准确率:           {metrics['tri_state_accuracy']:.2%}")
        print(f"  澄清准确率:           {metrics['clarification_precision']:.2%}")
        print(f"  拒绝准确率:           {metrics['ood_anti_hallucination_rate']:.2%}")
        print(f"  KB 路由准确率:        {metrics['kb_routing_accuracy']:.2%}")
        print(f"  槽位精确率:           {metrics['slot_precision']:.2%}")
        print(f"  平均思考长度:         {metrics['average_think_length']:.2f}")
        print(f"  平均延迟:             {metrics['average_latency_seconds']:.6f}s")
        if label != model_results[0][0]:
            print(f"  较基座通过率变化:     {metrics['overall_pass_rate'] - base_rate:+.2%}")
    print("=" * 72)


# 将 summary_metrics 与失败 Case 写入固定的 test_results.json。
def save_results(base_report, ft_variants=None, base_name="base", *, output_dir, num_queries=None):
    """将合法 JSON 报告保存到模型时间戳目录。"""
    # 独立调用时也自动对齐报告与错误统计路径。
    # 评测入口已经清零；保存时只能绑定路径，不能抹掉本轮累计的解析错误。
    artifact_paths = configure_test_artifact_paths(output_dir, reset_stats=False)
    ft_variants = ft_variants or {}
    base_metrics = base_report["summary_metrics"]
    finetuned_variants = {}
    for label, (path, report) in ft_variants.items():
        metrics = report["summary_metrics"]
        # 只对数值标量计算相对 Base 的 Delta，矩阵等结构保留在原报告中。
        delta_metrics = {
            key: value - base_metrics[key]
            for key, value in metrics.items()
            if key in base_metrics
            and isinstance(value, (int, float))
            and isinstance(base_metrics[key], (int, float))
            and key != "total"
        }
        finetuned_variants[label] = {
            "model_path": path,
            "report": report,
            "delta_metrics": delta_metrics,
        }

    output = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "num_queries": num_queries if num_queries is not None else base_report["summary_metrics"]["total"],
        "base_model": base_name,
        "base": base_report,
        "finetuned_variants": finetuned_variants,
    }
    output_path = artifact_paths["results"]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temp_path = output_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    os.replace(temp_path, output_path)
    # 评测完成后一次性固化解析错误统计。
    utils.flush_error_stats()
    print(f"评测结果已保存至: {output_path}")
    return output_path


def _load_and_eval(model_path, device, test_queries, label):
    """加载模型、执行评测、释放显存并返回报告。"""
    print(f"\n加载{label}: {model_path}")
    model, tokenizer = load_model(model_path)
    model.to(device)
    results = run_evaluation(model, tokenizer, device, test_queries)
    report = compute_metrics(results)
    del model, tokenizer
    torch.cuda.empty_cache()
    return report


def main():
    """比较基座、最终与最优模型并保存评测报告。"""
    import argparse

    parser = argparse.ArgumentParser(description="评估 Active-Agentic-R1 三态模型")
    parser.add_argument("model_path", nargs="?", default=None)
    args = parser.parse_args()
    ft_output_dir = resolve_model_path(args.model_path, RESULTS_BASE_DIR) if args.model_path else find_latest_lora_result(RESULTS_BASE_DIR)
    if ft_output_dir is None:
        print("错误：未找到微调模型目录")
        return 1

    # 模型推理开始前隔离评测解析错误，并锁定报告输出目录。
    test_artifact_paths = configure_test_artifact_paths(ft_output_dir)

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，评测已终止")
    device = "cuda"
    test_queries = generate_test_queries()
    base_name = TRAIN_MODEL_CONFIG["base_model_name"]
    base_report = _load_and_eval(base_name, device, test_queries, "基座模型")
    variants = {}
    model_results = [("基座模型", base_report)]
    evaluated_paths = []
    for label, path in (("finetuned_final", get_final_ckpt_path(ft_output_dir)), ("finetuned_best", get_best_ckpt_path(ft_output_dir))):
        if os.path.isdir(path):
            # 若 best 与 final 指向同一目录，只评测一次。
            if any(os.path.samefile(path, evaluated_path) for evaluated_path in evaluated_paths):
                print(f"跳过重复模型目录: {path}")
                continue
            report = _load_and_eval(path, device, test_queries, label)
            evaluated_paths.append(path)
            variants[label] = (path, report)
            model_results.append((label, report))
    print_report(model_results, len(test_queries))
    save_results(
        base_report,
        variants,
        base_name,
        output_dir=test_artifact_paths["output_dir"],
        num_queries=len(test_queries),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
