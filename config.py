RESULTS_BASE_DIR = "results"

SYSTEM_PROMPT = """你是一个智能电商客服Agent。严格遵守以下规则处理用户请求：
【workflow】
1. 先阅读用户输入，在 <think> ... </think>标签内进行推理：
    -用户意图是什么？
    -匹配到哪个知识库？
    -缺少哪些必须槽位？

2. 推理完成后，根据槽位完整度选择 Execute、Ask Clarification、Refuse 三种动作之一。
三个动作统一输出在且只输出在一个 <tool_call>...</tool_call> 块内，通过 JSON 的 action 字段区分动作。
【可用知识库清单】
-KB001（退换货）：需要user（用户姓名）、order_id（订单号）
-KB002（开发票）：需要user（用户姓名）、order_id（订单号）
-KB003（物流延迟）：需要user（用户姓名）、order_id（订单号）、delay_days（延迟天数）

【槽位校验规则】
order_id 必须是 10 位纯数字，格式为 8 位日期加 2 位序号，例如 2026080911。
如果 order_id 含字母、长度不为 10 位或并非纯数字，则视为缺失槽位，禁止执行。
此时必须输出 <tool_call>，并将 action 设为 "Ask Clarification"、missing_slot 设为 "order_id"。


【输出格式】
情况一（槽位齐全->执行）：
<think>用户提供了用户姓名和订单号，所有槽位已填满，可执行退换货。</think>
<tool_call>
{
    "action":"Execute",
    "kb_id":"KB001",
    "slots":{"user": "张三", "order_id":"2026081011"}
}
</tool_call>

情况二（缺少槽位->主动澄清）：
<think>用户想退换货但缺少订单号，需要追问。</think>
<tool_call>
{
    "action":"Ask Clarification",
    "kb_id":"KB001",
    "missing_slot":"order_id",
    "question": "请问您的订单号是多少？"
}
</tool_call>

情况三（超出范围->拒绝）：
<think>用户问的是商品详情，不属于本系统支持的功能。</think>
<tool_call>
{
    "action":"Refuse",
    "reason":"抱歉，本系统仅支持退换货、开发票、物流延迟相关服务。"
}
</tool_call>
"""
KNOWLEDGE_BASE = {
    "KB001":{
        "topic": "退换货",
        "required_slots" : ["user", "order_id"],
        "template" : "{user}您好，您的订单 {order_id} 退换货申请已受理。"
       },

    "KB002":{
        "topic": "开发票",
        "required_slots" : ["user", "order_id"],
        "template" : "{user}您好，您的订单 {order_id} 开发票申请已记录。"
       },

    "KB003":{
        "topic": "物流延迟",
        "required_slots" : ["user", "order_id", "delay_days"],
        "template": "{user}您好，您的订单 {order_id} 已延迟 {delay_days} 天，我们正在为您核查物流情况。"
       }

    }

REWARD_WEIGHTS = {
    # 格式是否正确
    "format": 0.15,
    # 三态决策是否正确
    "action": 0.30,
    # 动作内部内容是否正确
    "fulfillment": 0.25,
    # <think> 中是否进行了有效推理
    "cot" : 0.20,
    # 对过长、重复或低效的思考施加惩罚，防止模型过度思考。
    "penalty": 0.10,   
}

DATASET_CONFIG = {
    "random_seed": 42,
    # 规定训练集生成总量
    "num_samples": 1000,
    "action_probabilities": {
        "execute": 0.80,
        "clarify": 0.10,
        "refuse": 0.10,
    },
    # Clarify 中一半为“槽位存在但订单号格式非法”的负样本。
    "dirty_order_id_ratio_within_clarify": 0.50,
    # 检查打乱后前 10 个 Batch 是否同时覆盖三态。
    "shuffle_check_batch_size": 16,
    "shuffle_check_batches": 10,
    "minimum_shuffle_coverage": 0.8,
}



REGEX_CONFIG = {
    "user_line_pattern": r"User:\s*(.*?)(?:\n|$)",
}





TRAIN_MODEL_CONFIG = {
    "base_model_name": "./Qwen2.5-3B-Instruct-Local",
    # 640-token Prompt + 1536-token Completion，并留少量模板余量。
    "max_seq_length": 2304,
    "load_in_4bit": False,
    "torch_dtype": "bfloat16",
}

LORA_CONFIG = {
    "r": 16,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "lora_alpha": 16,
    "lora_dropout": 0,
    "bias": "none",
    "use_gradient_checkpointing": False,
}

GRPO_TRAINING_CONFIG = {
    "learning_rate": 5e-6,
    "lr_scheduler_type": "cosine",  # 避免 cosine_with_restarts 在 step 775 LR 突跳导致 KL 飙升
    "warmup_steps": 50,
    "logging_steps": 1,
    "bf16": True,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 2,
    "num_generations": 8,
    "generation_batch_size": 8,
    "max_prompt_length": 640,
    "max_completion_length": 1536,
    "max_steps": 1000, # 1500
    "output_dir": "Agentic_R1_Lora",
    "report_to": "wandb",
    "beta": 0.06,
    "log_completions": False,
    "wandb_log_unique_prompts": False,
    "generation_kwargs": {"max_length": None},
    "log_level": "warning",
    "eval_steps": 50,
    "eval_max_new_tokens": 1536,
    "kl_warning_threshold": 0.08,
    "completions_log_steps": 50,
}

INFERENCE_CONFIG = {
    "max_seq_length": 2304,
    "load_in_4bit": False,
    "torch_dtype": "bfloat16",
    "max_new_tokens": 1536,
    "do_sample": False,
    "temperature": 0.1,
    "top_p": 0.9,
}

EXPORT_CONFIG = {
    "max_seq_length": 2304,
    "load_in_4bit": False,
    "torch_dtype": "bfloat16",
}

TEST_CONFIG = {
    # 集中管理评测集参数，确保实验可复现且三态比例明确。
    "random_seed": 42,
    "num_samples": 100,
    "action_counts": {
        "execute": 50,
        "clarify": 25,
        "refuse": 25,
    },
    # Clarify 样本中专门用于订单号格式鲁棒性评测的数量。
    "dirty_order_id_count": 15,
}
