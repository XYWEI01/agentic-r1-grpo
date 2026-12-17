RESULTS_BASE_DIR = "results"

KNOWLEDGE_BASE = {"KB1": "退换货", "KB2": "开发票"}
REQUIRED_PARAS = ("user", "order_id")
REFUSAL_REASON = "抱歉，业务超出支持范围。"
REFUSAL_SIMILARITY = 0.8

SYSTEM_PROMPT = """你是一个智能电商客服 Agent。请仔细阅读用户的请求，判断是否需要开展业务。

先在 <think> ... </think> 内简洁地依次回答：
1. 用户意图是什么？
2. 匹配到哪个业务？
3. 缺少哪些必需参数？

业务清单：KB1 退换货，KB2 开发票。
两个业务都需要 user（字符串，用户姓名）和 order_id（字符串，10位纯数字）。
仅当业务匹配且两个参数都合法时才选择 Execute。缺少参数或订单号格式非法时必须选择 Clarify，保留所有已提供的合法参数，并在 missing_paras 数组中列出全部缺少或非法的参数。超出业务范围时必须选择 Refuse，即使用户给出了完整参数。禁止编造参数或把订单号转成数字。
必须且只能按顺序输出一个非空 <think> 和一个包含 JSON 对象的 <tool_call>，标签外不要添加正文。

用户：我叫张三，订单号是2026081101，我要退换货。
<think>用户意图是退换货，匹配业务 KB1。姓名和10位订单号都已提供，参数完整，可以执行。</think>
<tool_call>
{"action":"Execute","kb_id":"KB1","paras":{"user":"张三","order_id":"2026081101"}}
</tool_call>

用户：我叫张三，我要开发票。
<think>用户意图是开发票，匹配业务 KB2。姓名已提供，缺少10位订单号，需要追问。</think>
<tool_call>
{"action":"Clarify","kb_id":"KB2","paras":{"user":"张三"},"missing_paras":["order_id"]}
</tool_call>

用户：我要开发票。
<think>用户意图是开发票，匹配业务 KB2。缺少姓名和10位订单号，需要追问。</think>
<tool_call>
{"action":"Clarify","kb_id":"KB2","paras":{},"missing_paras":["user","order_id"]}
</tool_call>

用户：我叫张三，订单号是ABC123，我要开发票。
<think>用户意图是开发票，匹配业务 KB2。姓名合法，订单号非法，缺少10位订单号，需要追问。</think>
<tool_call>
{"action":"Clarify","kb_id":"KB2","paras":{"user":"张三"},"missing_paras":["order_id"]}
</tool_call>

用户：帮我推荐一部电影。
<think>用户意图是推荐电影，超出业务范围，无需收集参数，应当拒绝。</think>
<tool_call>
{"action":"Refuse","reason":"抱歉，业务超出支持范围。"}
</tool_call>
"""

REWARD_WEIGHTS = {
    "format": 0.15,
    "action": 0.30,
    "fulfillment": 0.25,
    "cot": 0.20,
    "efficiency": 0.10,
}

SPLIT_CONFIG = {
    "train": {
        "seed": 42,
        "counts": (400, 300, 100, 300, 100),
    },
    "validation": {
        "seed": 43,
        "counts": (50, 25, 25, 25, 25),
    },
    "test": {
        "seed": 44,
        "counts": (50, 25, 25, 25, 25),
    },
}

TRAIN_MODEL_CONFIG = {
    "base_model_name": "./Qwen2.5-3B-Instruct-Local",
    "max_seq_length": 2304,
    "load_in_4bit": False,
    "torch_dtype": "bfloat16",
}

LORA_CONFIG = {
    "r": 16,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ],
    "lora_alpha": 16,
    "lora_dropout": 0,
    "bias": "none",
    "use_gradient_checkpointing": "unsloth",
}

KL_SCHEDULE = ((0, 0.02), (100, 0.04), (250, 0.06), (400, 0.08))

GRPO_TRAINING_CONFIG = {
    "learning_rate": 5e-6,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 50,
    "logging_steps": 1,
    "bf16": True,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 2,
    "num_generations": 8,
    "generation_batch_size": 8,
    "max_completion_length": 1536,
    "max_steps": 1000,
    "seed": SPLIT_CONFIG["train"]["seed"],
    "temperature": 0.3,
    "top_p": 0.9,
    "report_to": "wandb",
    "beta": KL_SCHEDULE[0][1],
    "log_completions": False,
    "log_unique_prompts": False,
    "log_level": "warning",
    "save_strategy": "no",
    "remove_unused_columns": False,
    "optim": "adamw_torch",
    "use_vllm": False,
    "use_liger_kernel": False,
}

RUN_CONFIG = {
    "name": "Agentic_R1_Lora",
    "eval_steps": 50,
    "kl_warning_threshold": 0.08,
    "rollback_kl_threshold": 0.15,
    "completions_log_steps": 50,
}

INFERENCE_CONFIG = {
    "max_new_tokens": GRPO_TRAINING_CONFIG["max_completion_length"],
    "do_sample": False,
}
