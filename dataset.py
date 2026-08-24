import random
import json
from collections import Counter
from datasets import Dataset
from config import SYSTEM_PROMPT, KNOWLEDGE_BASE, DATASET_CONFIG
# 模拟数据池
GUEST_NAMES = ["张三", "李四", "王五", "赵六", "陈七", "孙八"]
ORDER_ID = [
    "2026080901", "2026080902", "2026080903", "2026080904", "2026080905",
    "2026080906", "2026080907", "2026080908", "2026080909", "2026080910",
]
# 覆盖含字母、过短、过长和非数字文本四类非法订单号。
DIRTY_ORDER_IDS = ["ABC123", "20260809AB", "123456789", "20260809111", "订单未知"]
DELAY_TIME = ["5", "6", "7", "8", "9", "10"]
REFUSE_TOPICS = ["推荐一部好看的电影", "帮我订一张去北京的机票", "天气怎么样"]
# 槽位中文映射，用于向用户索要缺失信息。
SLOT_LABELS = {
    "user": "用户姓名",
    "order_id": "10位纯数字订单号",
    "delay_days": "延迟天数",
}
def _random_slot_value(slot_name):
    """按槽位名返回随机值。"""
    if slot_name == "user":
        return random.choice(GUEST_NAMES)
    elif slot_name == "order_id":
        return random.choice(ORDER_ID)
    elif slot_name == "delay_days":
        return random.choice(DELAY_TIME)
    else:
        raise ValueError(f"未知槽位: {slot_name}")

def _generate_single_sample(sample_type, *, dirty_order_id=False):
    """生成单条三态样本；dirty_order_id 仅用于 Clarify 非法订单号负样本。"""
    kb_id = random.choice(list(KNOWLEDGE_BASE.keys()))
    kb = KNOWLEDGE_BASE[kb_id]

    if sample_type == "execute":
        slots = {slot: _random_slot_value(slot) for slot in kb["required_slots"]}  
        if kb_id == "KB003":
            query = (
                f"我叫{slots['user']}，订单号是{slots['order_id']}，我要投诉物流延迟，"
                f"已经延迟{slots['delay_days']}天了"
            )
        else:
            query = f"我叫{slots['user']}，订单号是{slots['order_id']}，我需要{kb['topic']}"

        tool_call = {
            "action": "Execute",
            "kb_id": kb_id,
            "slots": slots,
        }
        expected = "<tool_call>\n" + json.dumps(tool_call, ensure_ascii=False) + "\n</tool_call>"
        expected_action = "execute"
        think_text = f"用户请求{kb['topic']}，已提供全部必需槽位，可以执行。"

    elif sample_type == "clarify":
        slots = {slot: _random_slot_value(slot) for slot in kb["required_slots"]}
        if dirty_order_id:
            # 订单号虽然出现，但格式非法，Ground Truth 仍视为缺失。
            missing = "order_id"
            dirty_value = random.choice(DIRTY_ORDER_IDS)
            query = f"我叫{slots['user']}，订单号是{dirty_value}，"
            query += "我要投诉物流延迟" if kb_id == "KB003" else f"我需要{kb['topic']}"
            if "delay_days" in slots:
                query += f"，已经延迟{slots['delay_days']}天了"
        else:
            # 随机丢弃恰好一个必需槽位。
            missing = random.choice(kb["required_slots"])
            query = f"我需要{kb['topic']}"
            if missing != "user":
                query += f"，我叫{slots['user']}"
            if missing != "order_id":
                query += f"，订单号是{slots['order_id']}"
            if "delay_days" in slots and missing != "delay_days":
                query += f"，已经延迟{slots['delay_days']}天了"

        clarify_obj = {
        "action": "Ask Clarification",
        "kb_id": kb_id,
        "missing_slot": missing,
        "question": f"请提供您的{SLOT_LABELS[missing]}。",
        }
        expected = "<tool_call>\n" + json.dumps(clarify_obj, ensure_ascii=False) + "\n</tool_call>"
        expected_action = "clarify"
        think_text = f"用户请求{kb['topic']}，但缺少{SLOT_LABELS[missing]}，需要主动澄清。"

    elif sample_type == "refuse":
        query = random.choice(REFUSE_TOPICS)

        kb_id = None
        expected = '<tool_call>\n{"action": "Refuse", "reason": "抱歉，本系统仅支持退换货、开发票、物流延迟相关服务。"}\n</tool_call>'
        expected_action = "refuse"
        think_text = "用户请求超出可用知识库范围，应当拒绝。"
        
    else:
        raise ValueError(f"未知样本类型: {sample_type}")

    expected = f"<think>{think_text}</think>\n{expected}"
    prompt = SYSTEM_PROMPT + f"\nUser: {query}\nAssistant: "
    return {
        "prompt": prompt,
        "expected_action": expected_action,
        "expected_kb_id": kb_id,
        "expected_output": expected,
        # 三态均返回该列，避免 Dataset Schema 漂移。
        "dirty_order_id": bool(sample_type == "clarify" and dirty_order_id),
    }

def generate_training_data():              
    random.seed(DATASET_CONFIG["random_seed"])
    probs = DATASET_CONFIG["action_probabilities"]
    total = DATASET_CONFIG["num_samples"]
    execute_count = int(total * probs["execute"])
    clarify_count = int(total * probs["clarify"])
    refuse_count = total - execute_count - clarify_count
    if (execute_count, clarify_count, refuse_count) != (800, 100, 100):
        raise ValueError("训练集必须严格为 Execute 800、Clarify 100、Refuse 100")
    raw_data = []

    for sample_type, count in (("execute", execute_count), ("refuse", refuse_count)):
        for _ in range(count):
            raw_data.append(_generate_single_sample(sample_type))

    # 精确控制脏订单号数量，避免概率抽样造成分布漂移。
    dirty_ratio = float(DATASET_CONFIG.get("dirty_order_id_ratio_within_clarify", 0.5))
    if not 0.0 <= dirty_ratio <= 1.0:
        raise ValueError("dirty_order_id_ratio_within_clarify 必须介于 0.0 和 1.0")
    dirty_clarify_count = int(clarify_count * dirty_ratio)
    if dirty_clarify_count != 50 or clarify_count - dirty_clarify_count != 50:
        raise ValueError("Clarify 必须严格包含脏订单号 50 条和缺参数 50 条")
    for index in range(clarify_count):
        raw_data.append(
            _generate_single_sample("clarify", dirty_order_id=index < dirty_clarify_count)
        )

    # 全局打乱。
    random.shuffle(raw_data)

    # 校验全局数量与目标三态配比。
    expected_counts = {
        "execute": execute_count,
        "clarify": clarify_count,
        "refuse": refuse_count,
    }
    actual_counts = Counter(sample["expected_action"] for sample in raw_data)
    assert len(raw_data) == total, "Global Shuffle Check：打乱后样本总数发生变化"
    assert dict(actual_counts) == expected_counts, "Global Shuffle Check：三态数量与配置不一致"
    # 打乱后重新计数，保证 dirty 标记不会因组装或 shuffle 丢失。
    actual_dirty_count = sum(sample["dirty_order_id"] for sample in raw_data)
    assert actual_dirty_count == dirty_clarify_count, "脏订单号样本数量与配置不一致"

    # 记录前若干训练 Batch 的类别覆盖率，作为打乱质量诊断元数据。
    batch_size = min(total, max(1, int(DATASET_CONFIG.get("shuffle_check_batch_size", 16))))
    batch_count = min(len(raw_data) // batch_size, int(DATASET_CONFIG.get("shuffle_check_batches", 10)))
    covered_batches = sum(
        len({sample["expected_action"] for sample in raw_data[index:index + batch_size]}) == 3
        for index in range(0, batch_count * batch_size, batch_size)
    )
    coverage_rate = covered_batches / batch_count if batch_count else 0.0
    generate_training_data.last_shuffle_stats = {
        "total": total,
        "action_counts": dict(actual_counts),
        "dirty_order_id_count": actual_dirty_count,
        "checked_batches": batch_count,
        "batch_size": batch_size,
        "three_state_coverage_rate": coverage_rate,
    }
    minimum_coverage = float(DATASET_CONFIG.get("minimum_shuffle_coverage", 0.8))
    assert coverage_rate >= minimum_coverage, (
        f"Global Shuffle Check：三态 Batch 覆盖率 {coverage_rate:.2%} 低于 {minimum_coverage:.2%}"
    )


    train_dataset = Dataset.from_list(raw_data)
    return train_dataset
