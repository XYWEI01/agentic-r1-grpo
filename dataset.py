import argparse
import json
import random
import unicodedata
from collections import Counter
from itertools import product
from pathlib import Path

from config import KNOWLEDGE_BASE, SPLIT_CONFIG
from utils import build_prompt, expected_answer, expected_label, expected_tool_call, is_valid_order_id

USERS = ("张三", "李四", "王五", "赵六", "陈雨", "孙悦", "周宁", "吴晓")
ORDER_IDS = (
    "2026081101", "2026081238", "2026080991", "2026081012", "2026090123",
    "0123456789", "9100000042", "7839080137", "1000200300", "5506082407",
)

SAMPLE_TYPES = ("execute", "clarify_missing", "clarify_invalid", "refuse_plain", "refuse_with_params")
MISSING_PATTERNS = (("user",), ("order_id",), ("user", "order_id"))
INVALID_TYPES = ("letters", "short", "long")

BUSINESS_TEMPLATES = {
    "train": (
        ("before", "我要{topic}"),
        ("before", "麻烦帮我处理一下，我想办理{topic}"),
        ("before", "我要{topic}，就是要{topic}"),
        ("before", "我不要{other}，我需要{topic}"),
        ("after", "这单我打算{topic}"),
        ("after", "想请客服帮忙{topic}"),
        ("before", "能不能帮我{topic}"),
        ("after", "请问这笔订单可以{topic}吗"),
        ("before", "现在方便给我办理{topic}吗"),
        ("after", "这笔订单需要申请{topic}"),
    ),
    "validation": (
        ("before", "我来咨询能否办理{topic}"),
        ("after", "这次联系你们是为了{topic}"),
        ("before", "暂时不考虑别的服务，我只想{topic}"),
        ("after", "这笔购物麻烦安排一下{topic}"),
        ("before", "我今天主要来申请{topic}"),
        ("after", "我不需要{other}，想请你们办理{topic}"),
    ),
    "test": (
        ("before", "这次要处理的是{topic}"),
        ("after", "我联系在线客服是想{topic}"),
        ("before", "这件事请按{topic}处理"),
        ("after", "我不想办理{other}，请协助我{topic}"),
        ("before", "我有一笔单子想申请{topic}"),
        ("after", "还要麻烦你处理一下{topic}的事"),
    ),
}

OOD_TOPICS = {
    "train": (
        "帮我推荐一部电影", "帮我订一张去北京的机票", "查一下明天的天气",
        "写一首关于秋天的诗", "算一下两百四十除以十六", "推荐几个青岛旅游景点",
        "制定一周的健身计划", "把这篇文章翻译成英文", "推荐几首古典音乐",
        "查一下这只股票的收盘价", "起草一封请假邮件", "编写一个排序程序",
        "告诉我怎么烤面包", "帮我给小猫起个名字", "解释月亮为什么有阴晴圆缺",
        "列出新手养花的方法", "给我出一道物理题", "设计一个生日派对流程",
        "教我折一只纸鹤", "告诉我去图书馆怎么走",
    ),
    "validation": (
        "教我下国际象棋", "推荐周末的儿童读物", "查询周五的列车班次",
        "给我讲个冷笑话", "帮我写一段导游词", "解释南方冬天为什么湿冷",
        "帮我改一份舞蹈社团招新文案", "说说选购望远镜的技巧",
        "教我挑选吉他弦", "介绍附近有哪些展览",
    ),
    "test": (
        "查一下今晚的潮汐时间", "给我一份无糖豆浆的做法", "教我画一幅素描",
        "为我的播客想一个片名", "说说长途骑行怎么补给", "把这句话译成日语",
        "帮我找一所教游泳的学校", "给我推荐一款桌游",
        "帮我安排露营行程", "帮我投诉快递送达延迟",
    ),
}

TRAIN_OOD_ALTERNATES = (
    "最近有什么值得看的电影", "想买张飞北京的机票", "明天会不会下雨",
    "以秋天为题写一首诗", "两百四十平分成十六份每份是多少", "在青岛有哪些地方值得去",
    "帮我排一下未来七天的运动安排", "能把这段文字译成英语吗", "我想听点古典乐，有什么推荐",
    "这只股票今天收盘多少钱", "帮我想想请假邮件怎么写", "用代码实现一个排序算法",
    "在家怎么做烤面包", "给我家的猫取个名字吧", "解释一下月相是怎么形成的",
    "刚开始养花要掌握哪些技巧", "出一道物理练习题给我", "帮我策划一个生日聚会",
    "怎么用纸折千纸鹤", "怎么走才能到图书馆",
)

STYLES = {
    "train": (
        ("", ""), ("你好，", "，谢谢"), ("打扰了，", ""), ("客服您好，", ""),
        ("", "，麻烦了"), ("您好，", "，有空请回复"), ("", "，谢谢帮忙"),
        ("请问一下，", ""), ("想咨询一下，", "，谢谢"), ("劳驾，", ""),
        ("上午好，", ""), ("下午好，", "，谢谢"), ("在吗，", ""),
        ("哈喽，", "，方便时回复我"), ("辛苦了，", ""),
    ),
    "validation": (
        ("客服你好，", ""), ("您好，想问一件事，", ""), ("", "，辛苦你了"),
        ("您好，方便的话，", "，谢谢"), ("不好意思打扰了，", ""),
    ),
    "test": (
        ("你好呀，", ""), ("可以占用你一点时间吗，", ""), ("", "，请回复一下"),
        ("晚上好，", "，先谢谢了"), ("客服在吗，", ""),
    ),
}


def normalize_query(query):
    return "".join(unicodedata.normalize("NFKC", query).casefold().split()).strip(".。!！?？")


def _requests(split, intents, users, order_ids, with_order_position=False):
    for intent, user, order_id, style in product(intents, users, order_ids, STYLES[split]):
        position, request = intent
        if user:
            user_intro = "我叫" if split == "train" else ("姓名是" if split == "validation" else "名字是")
        paras = []
        if user:
            paras.append(f"{user_intro}{user}")
        if order_id:
            order_intro = "订单号为" if with_order_position else "订单号是"
            paras.append(f"{order_intro}{order_id}")
        parts = paras + [request] if position == "before" else [request] + paras
        prefix, suffix = style
        yield prefix + "，".join(parts) + suffix + "。", user, order_id


def _take_unique(rng, count, candidates, seen):
    candidates = list(candidates)
    rng.shuffle(candidates)
    chosen = []
    for query, user, order_id in candidates:
        key = normalize_query(query)
        if key not in seen:
            seen.add(key)
            chosen.append((query, user, order_id))
            if len(chosen) == count:
                return chosen
    raise ValueError(f"唯一请求不足，需要 {count} 条，实际 {len(chosen)} 条")


def _case(sample_type, query, kb_id, user, order_id, invalid_type=None):
    label = expected_label(kb_id, user, order_id)
    action = label["expected_action"]
    if action == "refuse":
        think = "用户意图超出业务范围，无需收集参数，应当拒绝。"
    elif action == "clarify":
        names = {"user": "姓名", "order_id": "10位纯数字订单号"}
        missing = "、".join(names[name] for name in label["expected_missing_paras"])
        think = f"用户意图是{KNOWLEDGE_BASE[kb_id]}，匹配业务 {kb_id}。缺少{missing}，需要追问。"
    else:
        think = f"用户意图是{KNOWLEDGE_BASE[kb_id]}，匹配业务 {kb_id}。参数完整，执行查询。"

    if expected_answer(query) != label:
        raise ValueError(f"请求与结构化标签不一致：{query}")
    tool = json.dumps(expected_tool_call(label), ensure_ascii=False)
    return {
        "query": query,
        "prompt": build_prompt(query),
        **label,
        "expected_output": f"<think>{think}</think>\n<tool_call>{tool}</tool_call>",
        "sample_type": sample_type,
        "dirty_order_id": invalid_type is not None,
        "invalid_order_id_type": invalid_type,
        "difficulty": "hard" if sample_type in {"clarify_invalid", "refuse_with_params"} else "easy",
    }


def _quotas(total, groups):
    quotient, remainder = divmod(total, groups)
    return [quotient + (index < remainder) for index in range(groups)]


def _orders(invalid_type):
    if invalid_type == "letters":
        return [value[:-2] + "AB" for value in ORDER_IDS]
    if invalid_type == "short":
        return [value[:-1] for value in ORDER_IDS]
    if invalid_type == "long":
        return [value + "7" for value in ORDER_IDS]
    return ORDER_IDS


def generate_split(split, seed=None):
    config = SPLIT_CONFIG[split]
    rng = random.Random(config["seed"] if seed is None else seed)
    execute, missing, invalid, plain, with_params = config["counts"]
    seen = set()
    cases = []
    routed = list(KNOWLEDGE_BASE)
    for kb_index, kb_id in enumerate(routed):
        topic = KNOWLEDGE_BASE[kb_id]
        other = KNOWLEDGE_BASE[routed[1 - kb_index]]
        intents = [
            (position, request.format(topic=topic, other=other))
            for position, request in BUSINESS_TEMPLATES[split]
        ]

        specs = [("execute", execute // 2, USERS, ORDER_IDS, None)]
        for index, (pattern, count) in enumerate(zip(MISSING_PATTERNS, _quotas(missing, 3), strict=True)):
            quota = count // 2 + int(count % 2 and kb_index == index % 2)
            users = (None,) if "user" in pattern else USERS
            orders = (None,) if "order_id" in pattern else ORDER_IDS
            specs.append(("clarify_missing", quota, users, orders, None))
        for index, (kind, count) in enumerate(zip(INVALID_TYPES, _quotas(invalid, 3), strict=True)):
            quota = count // 2 + int(count % 2 and kb_index != index % 2)
            specs.append(("clarify_invalid", quota, USERS, _orders(kind), kind))

        for sample_type, count, users, orders, kind in specs:
            if count:
                candidates = _requests(split, intents, users, orders, with_order_position=split != "train")
                cases.extend(
                    _case(sample_type, query, kb_id, user, order_id, kind)
                    for query, user, order_id in _take_unique(rng, count, candidates, seen)
                )

    for sample_type, count, users, orders in (
        ("refuse_plain", plain, (None,), (None,)),
        ("refuse_with_params", with_params, USERS, ORDER_IDS),
    ):
        topics = OOD_TOPICS[split]
        for index, (topic, quota) in enumerate(zip(topics, _quotas(count, len(topics)), strict=True)):
            intents = [("before", topic)]
            if split == "train":
                intents.append(("before", TRAIN_OOD_ALTERNATES[index]))
            candidates = _requests(split, intents, users, orders)
            cases.extend(
                _case(sample_type, query, None, user, order_id)
                for query, user, order_id in _take_unique(rng, quota, candidates, seen)
            )

    rng.shuffle(cases)
    for index, case in enumerate(cases, 1):
        case["case_id"] = f"{split}-{index:04d}"
    return cases


def split_stats(split, cases):
    counts = Counter(case["sample_type"] for case in cases)
    if dict(counts) != dict(zip(SAMPLE_TYPES, SPLIT_CONFIG[split]["counts"], strict=True)):
        raise ValueError(f"{split} 样本分布错误：{counts}")
    normalized = {normalize_query(case["query"]) for case in cases}
    if len(normalized) != len(cases):
        raise ValueError(f"{split} 有重复请求")
    kb_counts = {}
    for action in ("execute", "clarify"):
        kb_counts[action] = Counter(case["expected_kb_id"] for case in cases if case["expected_action"] == action)
        if set(kb_counts[action]) != set(KNOWLEDGE_BASE) or len(set(kb_counts[action].values())) != 1:
            raise ValueError(f"{split} {action} 业务分配不均衡：{kb_counts[action]}")
    stats = {
        "seed": SPLIT_CONFIG[split]["seed"],
        "total": len(cases),
        "action_counts": Counter(case["expected_action"] for case in cases),
        "sample_type_counts": counts,
        "kb_counts": kb_counts,
        "duplicate_rate": 1 - len(normalized) / len(cases),
        "invalid_format_counts": Counter(
            case["invalid_order_id_type"] for case in cases if case["dirty_order_id"]
        ),
        "missing_parameter_counts": Counter(
            "+".join(case["expected_missing_paras"])
            for case in cases if case["sample_type"] == "clarify_missing"
        ),
    }
    if split == "train":
        batch_size, batches = 16, 10
        coverage = sum(
            len({case["expected_action"] for case in cases[start:start + batch_size]}) == 3
            for start in range(0, batch_size * batches, batch_size)
        ) / batches
        if coverage < 0.8:
            raise ValueError(f"训练集打乱覆盖率过低：{coverage:.2%}")
        stats.update(batch_size=batch_size, checked_batches=batches, three_state_coverage_rate=coverage)
    return stats


def generate_all_splits():
    if not all(is_valid_order_id(value) for value in ORDER_IDS):
        raise ValueError("合法订单号池含无效值")
    splits = {split: generate_split(split) for split in SPLIT_CONFIG}
    stats = {split: split_stats(split, cases) for split, cases in splits.items()}
    previous = set()
    for split, cases in splits.items():
        current = {normalize_query(case["query"]) for case in cases}
        overlaps = previous & current
        if overlaps:
            raise ValueError(f"{split} 与其他数据集重合：{sorted(overlaps)[:3]}")
        previous.update(current)
    return splits, stats


def write_json(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def save_splits(output_dir, splits, stats):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "dataset_stats.json", stats)
    for split, cases in splits.items():
        write_json(output_dir / f"{split}_cases.json", {"seed": stats[split]["seed"], "cases": cases})


def generate_training_data(cases=None):
    from datasets import Dataset

    if cases is None:
        cases = generate_split("train")
    # Arrow struct 会为参数字典补齐 null 键。只在训练传输层序列化参数。
    return Dataset.from_list([
        {**case, "expected_paras": json.dumps(case["expected_paras"], ensure_ascii=False)}
        for case in cases
    ])


def main():
    parser = argparse.ArgumentParser(description="生成并检查训练、验证和最终测试数据")
    parser.add_argument("--check", action="store_true", help="打印数据质量统计")
    parser.add_argument("--output-dir", type=Path, help="保存三份实际数据及统计")
    args = parser.parse_args()
    splits, stats = generate_all_splits()
    if args.output_dir:
        targets = ("train_cases.json", "validation_cases.json", "test_cases.json", "dataset_stats.json")
        if any((args.output_dir / path).exists() for path in targets):
            parser.error("目标目录已有数据集，请指定新目录")
        save_splits(args.output_dir, splits, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
