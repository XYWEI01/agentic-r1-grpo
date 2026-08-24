import os
import csv
import json
import torch
import re
import logging
import sys
import time
from collections import Counter
from datetime import datetime


# 抑制 transformers generation/config 模块中 logger.warning_once 的无害告警
logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)
from unsloth import FastLanguageModel

from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from transformers import is_wandb_available
from transformers.trainer_callback import ProgressCallback
from dataset import generate_training_data
from test import compute_metrics, evaluate_single, generate_test_queries
import utils
from config import (
    REWARD_WEIGHTS,
    TRAIN_MODEL_CONFIG,
    LORA_CONFIG,
    GRPO_TRAINING_CONFIG,
    RESULTS_BASE_DIR,
    SYSTEM_PROMPT,
)
from utils import (
    _normalize_completion,
    check_output_format,
    extract_tool_data,
    extract_clarification_data,
    extract_refuse_data,
    extract_action_type,
    levenshtein_ratio,
    save_code_snapshot,
    KLLogger,
    get_best_ckpt_path,
    get_final_ckpt_path,
    save_peft_checkpoint,
)




if is_wandb_available():
    import wandb

FORMAT_REWARD_WEIGHT = REWARD_WEIGHTS["format"]
ACTION_REWARD_WEIGHT = REWARD_WEIGHTS["action"]
FULFILLMENT_REWARD_WEIGHT = REWARD_WEIGHTS["fulfillment"]
COT_REWARD_WEIGHT = REWARD_WEIGHTS["cot"]
PENALTY_REWARD_WEIGHT = REWARD_WEIGHTS["penalty"]


# 创建唯一的绝对时间戳目录，作为单次训练的产物根目录。
def create_training_output_dir(results_base_dir=RESULTS_BASE_DIR, base_name=None, now=None):
    """创建 results/Agentic_R1_Lora_YYYYMMDD_HHMMSS；重名时追加序号。"""
    base_name = base_name or GRPO_TRAINING_CONFIG["output_dir"]
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    root = os.path.abspath(results_base_dir)
    candidate = os.path.join(root, f"{base_name}_{timestamp}")
    output_dir = candidate
    suffix = 1
    while os.path.exists(output_dir):
        output_dir = f"{candidate}_{suffix:02d}"
        suffix += 1
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=False)
    return output_dir


# 将训练指标、推演快照和解析错误统一绑定到本次时间戳目录。
def configure_training_artifact_paths(output_dir):
    """创建并返回训练产物绝对路径，同时动态覆盖 utils.ERROR_STATS_PATH。"""
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    completions_dir = os.path.join(output_dir, "completions_samples")
    os.makedirs(completions_dir, exist_ok=True)
    utils.configure_error_stats_path(os.path.join(output_dir, "error_stats.json"))
    return {
        "output_dir": output_dir,
        "metrics_csv": os.path.join(output_dir, "training_metrics.csv"),
        "completions_dir": completions_dir,
        "error_stats": utils.ERROR_STATS_PATH,
        "eval_metrics": os.path.join(output_dir, "eval_metrics.jsonl"),
    }


# 将单次训练的 GPU 峰值显存写入时间戳目录。
def write_peak_vram(output_dir):
    """写入 peak_vram.log，并返回绝对路径。"""
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，无法记录显存峰值")
    peak_bytes = torch.cuda.max_memory_allocated()
    peak_bytes = int(peak_bytes)
    path = os.path.abspath(os.path.join(output_dir, "peak_vram.log"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(f"peak_vram_bytes={peak_bytes}\n")
        file.write(f"peak_vram_gib={peak_bytes / (1024 ** 3):.6f}\n")
    return path


# 为每个 checkpoint 记录文件数量、总大小、生成时间与业务元数据。
def write_checkpoint_manifest(checkpoint_path, **metadata):
    """递归统计 checkpoint 文件并写入旁置 manifest，便于验证权重是否完整。"""
    checkpoint_path = os.path.abspath(checkpoint_path)
    files = []
    if os.path.isdir(checkpoint_path):
        for root, _, names in os.walk(checkpoint_path):
            for name in names:
                path = os.path.join(root, name)
                files.append({
                    "path": os.path.relpath(path, checkpoint_path),
                    "size_bytes": os.path.getsize(path),
                })
    manifest = {
        "checkpoint_path": checkpoint_path,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "file_count": len(files),
        "total_size_bytes": sum(item["size_bytes"] for item in files),
        "files": files,
        **metadata,
    }
    manifest_path = checkpoint_path + "_manifest.json"
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    return manifest_path

# 集中定义奖励阈值，便于实验时统一调整。
COT_SOFT_LIMIT = 300
COT_HARD_LIMIT = 600
ANTI_LOOP_NGRAM_SIZE = 3
ANTI_LOOP_UNIQUE_RATIO = 0.40
_COT_TOKENIZER = None

# 兼容既有内部名称；训练 Reward 与独立评测共用同一套格式判定。
_check_tag_closed = check_output_format



# 输出格式奖励。
def format_reward_func(prompts, completions, **kwargs):
    '''
    遍历 completions，逐条检查标签闭合
    闭合 → 1.0，不闭合 → 0.0
    try-except 兜底，异常给 0.0
    '''
    rewards = []
    logger = logging.getLogger(__name__)

    # prompt 内容不参与格式评分；直接遍历 completions，保证返回长度严格一致。
    for comp in completions:
        try:
            # 闭合给满分，不闭合给零分
            rewards.append(1.0 if _check_tag_closed(comp) else 0.0)
        except Exception as e:
            # 任何意外都兜底为零分，绝不让 Reward 函数崩溃
            logger.warning(f"format_reward_func error: {e}")
            rewards.append(0.0)

    return rewards


# 将可选的逐样本元数据规范为与 completions 等长的列表。
def _metadata_values(kwargs, key, size, default=None):
    value = kwargs.get(key, default)
    if isinstance(value, (list, tuple)):
        values = list(value)
        return (values + [default] * size)[:size]
    return [value] * size


def _extract_think_text(completion):
    """提取唯一闭合的 <think> 内容；格式错误时返回空字符串。"""
    text = _normalize_completion(completion)
    matches = re.findall(r"<think>\s*([\s\S]*?)\s*</think>", text)
    # len(matches) == 1，强制模型只有一个think块
    return matches[0].strip() if len(matches) == 1 else ""


def configure_reward_tokenizer(tokenizer):
    """绑定训练使用的真实 tokenizer，供 CoT token 阈值评分复用。"""
    global _COT_TOKENIZER
    _COT_TOKENIZER = tokenizer


def _cot_token_count(text):
    if _COT_TOKENIZER is None:
        raise RuntimeError("CoT Reward 尚未绑定 tokenizer")
    return len(_COT_TOKENIZER.encode(text, add_special_tokens=False))


def _ngram_unique_ratio(text, n=ANTI_LOOP_NGRAM_SIZE):
    """计算字符 n-gram 的唯一比例，1.0 表示没有重复。"""
    compact = re.sub(r"\s+", "", text)
    if len(compact) < n:
        return 1.0
    # 切成n字符片段，片段重复率小于0.4
    ngrams = [compact[index:index + n] for index in range(len(compact) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


# 奖励预测动作与 Ground Truth 一致的输出。
def action_reward_func(prompts, completions, **kwargs):
    """动作匹配得 1.0；动作错误、含糊或缺失时得 0.0。"""
    expected_actions = _metadata_values(kwargs, "expected_action", len(completions))
    rewards = []
    for completion, expected in zip(completions, expected_actions):
        predicted = extract_action_type(completion)
        expected_map = {"execute": "execute", "ask clarification": "clarify", "clarify": "clarify", "refuse": "refuse"}
        normalized_expected = expected_map.get(str(expected).strip().lower()) if expected is not None else None
        rewards.append(1.0 if predicted is not None and predicted == normalized_expected else 0.0)
    return rewards


# 检查 KB 路由、Execute 槽位、Clarify 缺失槽位及 Refuse 内容。
def fulfillment_reward_func(prompts, completions, **kwargs):
    """动作内部业务内容完全满足 Ground Truth 时得 1.0，否则得 0.0。"""
    size = len(completions)
    actions = _metadata_values(kwargs, "expected_action", size)
    kb_ids = _metadata_values(kwargs, "expected_kb_id", size)
    expected_outputs = _metadata_values(kwargs, "expected_output", size)
    missing_slots = _metadata_values(kwargs, "missing_slot", size)
    expected_slots = _metadata_values(kwargs, "slots", size, {})
    rewards = []

    for completion, action, kb_id, expected_output, missing_slot, slots in zip(
        completions, actions, kb_ids, expected_outputs, missing_slots, expected_slots
    ):
        action_map = {"execute": "execute", "ask clarification": "clarify", "clarify": "clarify", "refuse": "refuse"}
        action = action_map.get(str(action).strip().lower()) if action is not None else None
        score = 0.0
        # 动作错误属于决策错误，不计为解析失败。
        if extract_action_type(completion) != action:
            rewards.append(score)
            continue
        if action == "execute":
            data = extract_tool_data(completion, quiet=True)
            if isinstance(data, dict) and data.get("kb_id") == kb_id and isinstance(data.get("slots"), dict):
                reference_slots = slots if slots else None
                if reference_slots is None and expected_output:
                    expected_data = extract_tool_data(expected_output, quiet=True)
                    reference_slots = expected_data.get("slots") if expected_data else None
                score = 1.0 if isinstance(reference_slots, dict) and data["slots"] == reference_slots else 0.0
        elif action == "clarify":
            data = extract_clarification_data(completion, quiet=True)
            target_missing = missing_slot
            if target_missing is None and expected_output:
                expected_data = extract_clarification_data(expected_output, quiet=True)
                target_missing = expected_data.get("missing_slot") if expected_data else None
            if isinstance(data, dict) and data.get("kb_id") == kb_id and data.get("missing_slot") == target_missing:
                score = 1.0
        elif action == "refuse":
            data = extract_refuse_data(completion, quiet=True)
            if isinstance(data, dict) and isinstance(data.get("reason"), str) and data["reason"].strip():
                expected_data = extract_refuse_data(expected_output, quiet=True) if expected_output else None
                expected_reason = expected_data.get("reason") if expected_data else None
                score = 1.0 if expected_reason is None or levenshtein_ratio(data["reason"], expected_reason) >= 0.8 else 0.0
        rewards.append(score)
    return rewards


# 对高重复思考链施加硬惩罚，并返回独立监控分项。
def anti_looping_reward_func(prompts, completions, **kwargs):
    """唯一 3-gram 比例低于阈值时返回 -1.0，否则返回 0.0。"""
    rewards = []
    for completion in completions:
        thought = _extract_think_text(completion)
        ratio = _ngram_unique_ratio(thought)
        rewards.append(-1.0 if thought and ratio <= ANTI_LOOP_UNIQUE_RATIO else 0.0)
    return rewards


# 阶梯评估思考链，并应用防复读硬约束。
def cot_reward_func(prompts, completions, **kwargs):
    """空洞思考得 0.2，有效推演最高得 1.0，复读思考得 -1.0。"""
    expected_actions = _metadata_values(kwargs, "expected_action", len(completions))
    rewards = []
    for completion, expected_action in zip(completions, expected_actions):
        text = _normalize_completion(completion)
        think_match = re.search(r"<think>\s*([\s\S]*?)\s*</think>", text)
        if think_match is None:
            rewards.append(0.0)
            continue
        thought = think_match.group(1).strip()
        if not thought:
            rewards.append(0.2)
            continue
        if _ngram_unique_ratio(thought) <= ANTI_LOOP_UNIQUE_RATIO:
            rewards.append(-1.0)
            continue
        if _cot_token_count(thought) < 8:
            rewards.append(0.2)
            continue
        score = 0.5
        reasoning_markers = ("意图", "知识库", "KB", "槽位", "缺少", "完整", "执行", "澄清", "拒绝", "超出")
        if any(marker in thought for marker in reasoning_markers):
            score = 0.8
        expected_action = str(expected_action).lower() if expected_action is not None else ""
        action_markers = {
            "execute": ("执行", "完整"),
            "clarify": ("澄清", "缺少", "追问"),
            "refuse": ("拒绝", "超出"),
        }
        if expected_action in action_markers and any(marker in thought for marker in action_markers[expected_action]):
            score = 1.0
        rewards.append(score)
    return rewards


# 按思考链长度施加 0 至 -1 的连续惩罚。
def penalty_reward_func(prompts, completions, **kwargs):
    """不超过软上限不扣分；达到硬上限时扣至 -1.0。"""
    rewards = []
    span = max(1, COT_HARD_LIMIT - COT_SOFT_LIMIT)
    for completion in completions:
        length = len(_extract_think_text(completion))
        if length <= COT_SOFT_LIMIT:
            rewards.append(0.0)
        else:
            rewards.append(-min(1.0, (length - COT_SOFT_LIMIT) / span))
    return rewards


# 训练早期使用较低 KL 约束，随后阶梯收紧至 0.08。
class AdaptiveKLCallback(TrainerCallback):
    """按四级阶梯逐步收紧 KL 系数：0.02 → 0.04 → 0.06 → 0.08。"""

    def __init__(self, warmup_steps=100, final_beta=0.08):
        self.warmup_steps = warmup_steps
        self.final_beta = final_beta
        self._trainer = None

    def bind_trainer(self, trainer):
        self._trainer = trainer

    def on_step_begin(self, args, state, control, **kwargs):
        target = self._trainer.args if self._trainer is not None else args
        if target is None:
            return control
        step = getattr(state, "global_step", 0)
        if step < self.warmup_steps:
            target.beta = 0.02
        elif step < 250:
            target.beta = 0.04
        elif step < 400:
            target.beta = 0.06
        else:
            target.beta = self.final_beta
        return control


# 从当前生成结果计算三态比例及行为诊断指标。
def compute_batch_behavior_metrics(completions, advantages=None):
    """返回动作占比、平均 CoT 长度、3-gram 重复率及优势分布。"""
    texts = [_normalize_completion(completion) for completion in completions]
    actions = [extract_action_type(text) for text in texts]
    total = len(actions)
    metrics = {
        "action_execute_ratio": actions.count("execute") / total if total else 0.0,
        "action_clarify_ratio": actions.count("clarify") / total if total else 0.0,
        "action_refuse_ratio": actions.count("refuse") / total if total else 0.0,
        "cot_length": sum(len(_extract_think_text(text)) for text in texts) / total if total else 0.0,
        "ngram_repeat_ratio": (
            sum(1.0 - _ngram_unique_ratio(_extract_think_text(text)) for text in texts) / total
            if total else 0.0
        ),
    }
    if advantages is not None:
        values = advantages.detach().float().cpu().flatten().tolist() if torch.is_tensor(advantages) else list(advantages)
        if values:
            metrics.update({
                "advantage_mean": sum(values) / len(values),
                "advantage_min": min(values),
                "advantage_max": max(values),
            })
    return metrics






# 每步写入本地 CSV 的指标列
_METRIC_FIELDS = [
    "step",
    "reward",
    "reward_std",                 # 当前聚合样本总奖励的标准差（TRL 原生口径）
    "frac_reward_zero_std",       # 组内零方差比例
    "kl",                         # KL 散度
    "entropy",                    # 策略熵
    "learning_rate",              # 实时学习率（优化器）
    "completions/mean_length",    # 平均回答长度
    "completions/max_length",     # 最大回答长度
    "completions/min_length",     # 最小回答长度
    "completions/clipped_ratio",  # 被截断比例
    "truncation_hit_rate",        # 跨 TRL 版本使用的稳定截断率别名
    "clip_ratio/region_mean",     # clip 区域比例
    "clip_ratio/low_mean",        # 低 clip 比例
    "clip_ratio/high_mean",       # 高 clip 比例
    "grad_norm",                  # 梯度范数
    "loss",                       # 训练损失
    "advantage_mean",             # 优势函数均值
    "advantage_min",              # 优势函数最小值
    "advantage_max",              # 优势函数最大值
    # ── TRL 0.29.1 Reward 分项均值/标准差；anti-looping 只监控、不参与加权 ──
    "rewards/format_reward_func/mean",
    "rewards/format_reward_func/std",
    "rewards/action_reward_func/mean",
    "rewards/action_reward_func/std",
    "rewards/fulfillment_reward_func/mean",
    "rewards/fulfillment_reward_func/std",
    "rewards/cot_reward_func/mean",
    "rewards/cot_reward_func/std",
    "rewards/penalty_reward_func/mean",
    "rewards/penalty_reward_func/std",
    "rewards/anti_looping_reward_func/mean",
    "rewards/anti_looping_reward_func/std",
    # 行为统计。
    "cot_length",                 # 平均思考链字数
    "ngram_repeat_ratio",         # 3-gram 重复率
    "action_execute_ratio",       # Execute 生成占比
    "action_clarify_ratio",       # Clarify 生成占比
    "action_refuse_ratio",        # Refuse 生成占比
]


class LocalMetricsCallback(TrainerCallback):
    """每步将 GRPOTrainer 内置指标写入本地 CSV。

    GRPOTrainer 已计算好 reward、reward_std、kl、entropy、loss、grad_norm 等，
    本回调只做提取和持久化。
    """

    def __init__(self, csv_path: str):
        # 即使回调被独立实例化，也将指标文件归一化为绝对路径。
        self.csv_path = os.path.abspath(csv_path)
        self._header = None
        self._trainer = None

    def bind_trainer(self, trainer):
        """绑定 Trainer，以读取当前 Batch 的生成和优势值。"""
        self._trainer = trainer

    def _init_header(self, logs_keys):
        extra = sorted(k for k in logs_keys if k.startswith("rewards/") and k not in _METRIC_FIELDS)
        self._header = list(dict.fromkeys(_METRIC_FIELDS + extra))
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._header)
            writer.writeheader()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        logs = dict(logs)
        logs.setdefault("step", state.global_step)
        # 为 TRL 原生指标写入稳定的报告别名。
        clipped_ratio = logs.get("completions/clipped_ratio", logs.get("completions/clipped_frac"))
        if clipped_ratio is not None:
            logs["truncation_hit_rate"] = clipped_ratio
        if self._trainer is not None and hasattr(self._trainer, "_logs"):
            trainer_logs = self._trainer._logs
            completions = trainer_logs.get("completion", [])
            advantages = trainer_logs.get("advantages")
            logs.update(compute_batch_behavior_metrics(completions, advantages))
        if self._header is None:
            self._init_header(list(logs.keys()))
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._header)
            row = {k: logs.get(k) for k in self._header}
            writer.writerow(row)


class LocalCompletionsCallback(TrainerCallback):
    """每 N 步保存 completion 样本到本地 JSONL，替代 wandb.Table。"""

    def __init__(self, output_dir: str, log_steps: int = 50):
        # 推演快照目录始终使用绝对路径。
        self.output_dir = os.path.abspath(output_dir)
        self.log_steps = log_steps
        self._trainer = None
        self._sample_count = 0

    def bind_trainer(self, trainer):
        self._trainer = trainer

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self._trainer is None or not hasattr(self._trainer, "_logs"):
            return
        if state.global_step % self.log_steps != 0:
            return

        _logs = self._trainer._logs
        if len(_logs["prompt"]) == 0:
            return

        samples = []
        for i, (prompt, comp) in enumerate(zip(_logs["prompt"], _logs["completion"])):
            entry = {
                "step": state.global_step,
                "idx": i,
                "prompt": prompt,
                "completion": comp,
            }
            for name, rewards in _logs["rewards"].items():
                if i < len(rewards):
                    entry[f"reward_{name}"] = rewards[i]
            if i < len(_logs["advantages"]):
                entry["advantage"] = _logs["advantages"][i]
            samples.append(entry)

        # 每 N 步写一个独立文件，避免无限增长
        path = os.path.join(self.output_dir, f"completions_step{state.global_step:05d}.jsonl")
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")


class PeriodicEvalCallback(TrainerCallback):
    """每 eval_steps 步用固定测试集做贪婪解码评估。

    结果写入 wandb 和本地 JSONL，不在终端打印；测试集由评测模块统一生成。

    同时负责：跟踪最优 checkpoint，并在 KL 连续超标时恢复最近滚动 checkpoint。
    """

    def __init__(self, model, tokenizer, eval_queries, output_dir, eval_steps=50,
                 kl_warning_threshold=0.08, rollback_kl_threshold=0.15):
        self.model = model
        self.tokenizer = tokenizer
        self.eval_queries = eval_queries
        # 评估日志、最佳权重及 KL 日志共享同一绝对产物根目录。
        self.output_dir = os.path.abspath(output_dir)
        self.eval_steps = eval_steps
        self.results_path = os.path.join(self.output_dir, "eval_metrics.jsonl")
        self._device = None

        self._best_pass_rate = -1.0
        self._best_step = -1
        self._best_ckpt_path = get_best_ckpt_path(self.output_dir)
        # 连续两次超过阈值时恢复最近滚动 checkpoint；KL 恢复后允许再次触发。
        self._rollback_kl_threshold = rollback_kl_threshold
        self._consecutive_kl_breaches = 0
        self._last_kl_step = None
        self._rollback_ckpt_path = os.path.join(self.output_dir, "checkpoints", "rollback_checkpoint")
        self._rollback_events_path = os.path.join(self.output_dir, "kl_rollbacks.jsonl")
        self._rollback_checkpoint_step = None

        kl_log_path = os.path.join(self.output_dir, "kl_warnings.log")
        self._kl_logger = KLLogger(kl_log_path, threshold=kl_warning_threshold)
        self._trainer = None

    def bind_trainer(self, trainer):
        self._trainer = trainer

    def _save_rollback_checkpoint(self, step):
        """保存可恢复的 LoRA、优化器和调度器状态。"""
        if self._trainer is None:
            raise RuntimeError("保存 KL 回退点前必须绑定 trainer")
        save_peft_checkpoint(self._trainer, self._rollback_ckpt_path)
        state_path = os.path.join(self._rollback_ckpt_path, "rollback_training_state.pt")
        temporary = state_path + ".tmp"
        state = {
            "step": int(step),
            "optimizer": self._trainer.optimizer.state_dict() if self._trainer.optimizer is not None else None,
            "lr_scheduler": self._trainer.lr_scheduler.state_dict() if self._trainer.lr_scheduler is not None else None,
        }
        torch.save(state, temporary)
        os.replace(temporary, state_path)
        self._rollback_checkpoint_step = int(step)

    def _restore_rollback_checkpoint(self, current_step, kl):
        """恢复最近滚动 checkpoint；保留 global_step 以保证 Trainer 控制流一致。"""
        if self._trainer is None or not os.path.isdir(self._rollback_ckpt_path):
            raise RuntimeError("KL 超标但不存在可恢复的 rollback checkpoint")
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

        adapter_state = load_peft_weights(
            self._rollback_ckpt_path,
            device=str(self._get_device()),
        )
        set_peft_model_state_dict(self._trainer.model, adapter_state)

        state_path = os.path.join(self._rollback_ckpt_path, "rollback_training_state.pt")
        training_state = torch.load(
            state_path,
            map_location="cpu",
            weights_only=False,
        )
        if training_state.get("optimizer") is not None and self._trainer.optimizer is not None:
            self._trainer.optimizer.load_state_dict(training_state["optimizer"])
        if training_state.get("lr_scheduler") is not None and self._trainer.lr_scheduler is not None:
            self._trainer.lr_scheduler.load_state_dict(training_state["lr_scheduler"])

        event = {
            "trigger_step": int(current_step),
            "trigger_kl": float(kl),
            "restored_checkpoint_step": int(training_state["step"]),
        }
        with open(self._rollback_events_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._rollback_checkpoint_step = int(training_state["step"])

    def on_train_begin(self, args, state, control, **kwargs):
        """训练更新前保存 step 0 回退点，保证早期 KL 异常也可恢复。"""
        self._save_rollback_checkpoint(getattr(state, "global_step", 0))
        return control

    def close(self):
        """释放 KL 文件句柄。"""
        self._kl_logger.close()

    def _get_device(self):
        if self._device is not None:
            return self._device
        for param in self.model.parameters():
            self._device = param.device
            return self._device
        raise RuntimeError("模型没有可用于评测的 CUDA 参数")

    def _eval_one(self, query):
        """贪婪解码后复用统一的三态判定。"""
        # 端到端延迟从编码前开始，覆盖编码、生成、解码和解析。
        started_at = time.perf_counter()
        prompt = SYSTEM_PROMPT + f"\nUser: {query}\nAssistant: "
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self._get_device())

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=GRPO_TRAINING_CONFIG.get("eval_max_new_tokens", 1536),
                use_cache=True,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        response = self.tokenizer.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]

        # evaluate_single 负责 Ground Truth 与三态判定；随后覆写为真实端到端耗时。
        record = evaluate_single(query, generated_response=response)
        record["latency_seconds"] = time.perf_counter() - started_at
        return record


    def on_log(self, args, state, control, logs=None, **kwargs):
        """记录 KL，并在连续两个相邻 Step >0.15 时恢复最近 checkpoint。"""
        if logs is None:
            return control
        kl = logs.get("kl")
        if kl is not None:
            self._kl_logger.check(state.global_step, kl)
            step = state.global_step
            # 同一训练步可能多次触发 on_log，只把不同 global_step 计入连续性。
            if step != self._last_kl_step:
                if kl > self._rollback_kl_threshold:
                    self._consecutive_kl_breaches = (
                        self._consecutive_kl_breaches + 1
                        if self._last_kl_step is not None and step == self._last_kl_step + 1
                        else 1
                    )
                else:
                    self._consecutive_kl_breaches = 0
                self._last_kl_step = step

            if self._consecutive_kl_breaches >= 2:
                self._restore_rollback_checkpoint(state.global_step, kl)
                self._consecutive_kl_breaches = 0
        return control

    def on_step_end(self, args, state, control, **kwargs):
        # step 0 不是训练结果，禁止生成零步 best_model 基线快照。
        if state.global_step <= 0 or state.global_step % self.eval_steps != 0:
            return

        was_training = self.model.training
        self.model.eval()

        records = []
        for query in self.eval_queries:
            try:
                records.append(self._eval_one(query))
            except Exception as error:
                # 推理异常也进入失败 Case，避免跳过后虚高 pass_rate。
                failed_record = evaluate_single(query, generated_response="")
                failed_record["error"] = str(error)
                records.append(failed_record)

        if was_training:
            self.model.train()

        if not records:
            return

        # passed 使用统一的全量判定口径。
        report = compute_metrics(records)
        pass_rate = report["summary_metrics"]["overall_pass_rate"]
        eval_entry = {
            "step": state.global_step,
            "pass_rate": pass_rate,
            "num_records": len(records),
            "summary_metrics": report["summary_metrics"],
            "records": records,
        }
        os.makedirs(self.output_dir, exist_ok=True)
        with open(self.results_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(eval_entry, ensure_ascii=False) + "\n")
        # 每个评测周期结束后批量固化解析错误，避免逐样本写盘。
        utils.flush_error_stats()

        if is_wandb_available() and wandb.run is not None:
            wandb.log({"eval/pass_rate": pass_rate}, step=state.global_step)

        # 仅在严格改善时覆盖 best_model，避免同分结果反复写盘。
        if pass_rate > self._best_pass_rate:
            if self._trainer is None:
                raise RuntimeError("PeriodicEvalCallback 必须先通过 bind_trainer() 绑定 trainer")
            save_peft_checkpoint(self._trainer, self._best_ckpt_path)
            os.makedirs(os.path.dirname(self._best_ckpt_path), exist_ok=True)
            with open(self._best_ckpt_path + "_meta.json", "w", encoding="utf-8") as file:
                json.dump({"step": state.global_step, "pass_rate": pass_rate}, file, ensure_ascii=False, indent=2)
            write_checkpoint_manifest(
                self._best_ckpt_path,
                checkpoint_type="best",
                step=state.global_step,
                pass_rate=pass_rate,
            )
            self._best_pass_rate = pass_rate
            self._best_step = state.global_step

        # 当前评测周期完整结束后，将其作为下一次 KL 熔断的最近恢复点。
        self._save_rollback_checkpoint(state.global_step)

        return control




def main(dry_run=False):
    """训练入口；dry_run 仅创建并打印产物目录，不加载模型。"""
    if not dry_run and not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，训练已终止")

    # 脚本启动时创建唯一时间戳目录及 checkpoints 子目录。
    output_dir = create_training_output_dir()
    artifact_paths = configure_training_artifact_paths(output_dir)
    print(f"训练输出绝对路径: {output_dir}")
    if dry_run:
        print("dry_run：路径创建与归档配置验证完成，未加载模型、未启动训练。")
        return output_dir

    save_code_snapshot(output_dir)

    train_dataset = generate_training_data()

    print("正在加载 Qwen2.5-3B 模型与 LoRA 适配器...")
    max_seq_length = TRAIN_MODEL_CONFIG["max_seq_length"]

    torch_dtype = getattr(torch, TRAIN_MODEL_CONFIG["torch_dtype"])

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = TRAIN_MODEL_CONFIG["base_model_name"],
        max_seq_length = max_seq_length,
        load_in_4bit = TRAIN_MODEL_CONFIG["load_in_4bit"],
        torch_dtype = torch_dtype,
    )
    configure_reward_tokenizer(tokenizer)

    model = FastLanguageModel.get_peft_model(
        model,
        r = LORA_CONFIG["r"],
        target_modules = LORA_CONFIG["target_modules"],
        lora_alpha = LORA_CONFIG["lora_alpha"],
        lora_dropout = LORA_CONFIG["lora_dropout"],
        bias = LORA_CONFIG["bias"],
        use_gradient_checkpointing = LORA_CONFIG["use_gradient_checkpointing"],
    )

    training_args = GRPOConfig(
        learning_rate = GRPO_TRAINING_CONFIG["learning_rate"],
        lr_scheduler_type = GRPO_TRAINING_CONFIG["lr_scheduler_type"],
        warmup_steps = GRPO_TRAINING_CONFIG.get("warmup_steps", 0),
        logging_steps = GRPO_TRAINING_CONFIG["logging_steps"],
        bf16 = GRPO_TRAINING_CONFIG["bf16"],
        per_device_train_batch_size = GRPO_TRAINING_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps = GRPO_TRAINING_CONFIG["gradient_accumulation_steps"],
        num_generations = GRPO_TRAINING_CONFIG["num_generations"],
        generation_batch_size = GRPO_TRAINING_CONFIG["generation_batch_size"],
        max_prompt_length = GRPO_TRAINING_CONFIG["max_prompt_length"],
        max_completion_length = GRPO_TRAINING_CONFIG["max_completion_length"],
        max_steps = GRPO_TRAINING_CONFIG["max_steps"],
        output_dir = output_dir,
        report_to = GRPO_TRAINING_CONFIG["report_to"],
        beta = GRPO_TRAINING_CONFIG["beta"],
        # 五维权重由 TRL 统一应用；anti-loop 独立记录但权重为 0，避免与 CoT 重复计分。
        reward_weights = [
            FORMAT_REWARD_WEIGHT,
            ACTION_REWARD_WEIGHT,
            FULFILLMENT_REWARD_WEIGHT,
            COT_REWARD_WEIGHT,
            PENALTY_REWARD_WEIGHT,
            0.0,
        ],
        log_completions = GRPO_TRAINING_CONFIG["log_completions"],
        wandb_log_unique_prompts = GRPO_TRAINING_CONFIG["wandb_log_unique_prompts"],
        generation_kwargs = GRPO_TRAINING_CONFIG["generation_kwargs"],
        log_level = GRPO_TRAINING_CONFIG.get("log_level", "passive"),
        save_strategy = "no",
    )

    # trl 0.24.0 要求 warnings_issued 属性，transformers 5.5.0 尚未提供
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}
    model.generation_config.max_length = None  # 消除 max_new_tokens vs max_length 冲突告警

    trainer = GRPOTrainer(
        model = model,
        reward_funcs = [
            format_reward_func,
            action_reward_func,
            fulfillment_reward_func,
            cot_reward_func,
            penalty_reward_func,
            anti_looping_reward_func,
        ],
        args = training_args,
        train_dataset = train_dataset,
        processing_class = tokenizer,
    )

    # 禁用 ProgressCallback 的每步 metrics 打印，保留进度条
    for cb in trainer.callback_handler.callbacks:
        if isinstance(cb, ProgressCallback):
            cb.on_log = lambda *args, **kwargs: None
            break

    # 所有 Callback 均使用当前时间戳目录下的绝对路径。
    completions_dir = artifact_paths["completions_dir"]
    completion_callback = LocalCompletionsCallback(
        completions_dir, log_steps=GRPO_TRAINING_CONFIG.get("completions_log_steps", 50)
    )
    completion_callback.bind_trainer(trainer)
    trainer.add_callback(completion_callback)

    metrics_csv = artifact_paths["metrics_csv"]
    metrics_callback = LocalMetricsCallback(metrics_csv)
    metrics_callback.bind_trainer(trainer)
    trainer.add_callback(metrics_callback)

    adaptive_kl_callback = AdaptiveKLCallback(warmup_steps=100, final_beta=0.08)
    adaptive_kl_callback.bind_trainer(trainer)
    trainer.add_callback(adaptive_kl_callback)

    # 训练期与独立评测共用同一份固定三态 Query 集。
    eval_queries = [case["query"] for case in generate_test_queries()]
    eval_steps = GRPO_TRAINING_CONFIG.get("eval_steps", 50)
    kl_threshold = GRPO_TRAINING_CONFIG.get("kl_warning_threshold", 0.08)
    eval_callback = PeriodicEvalCallback(model, tokenizer, eval_queries, output_dir,
                                         eval_steps=eval_steps,
                                         kl_warning_threshold=kl_threshold)
    eval_callback.bind_trainer(trainer)
    trainer.add_callback(eval_callback)

    print("准备就绪，开始 GRPO 训练。")
    print(f"  本地指标 CSV → {metrics_csv}")
    print(f"  本地样本 JSONL → {completions_dir}/")
    print(f"  KL 超标日志 → {os.path.join(output_dir, 'kl_warnings.log')}")
    trainer.train()

    final_ckpt_path = get_final_ckpt_path(output_dir)
    save_peft_checkpoint(trainer, final_ckpt_path)
    with open(final_ckpt_path + "_meta.json", "w") as f:
        json.dump({"step": GRPO_TRAINING_CONFIG["max_steps"]}, f)
    write_checkpoint_manifest(
        final_ckpt_path,
        checkpoint_type="final",
        step=GRPO_TRAINING_CONFIG["max_steps"],
    )

    # 训练结束后将 CUDA 峰值显存归档到同一目录。
    peak_vram_path = write_peak_vram(output_dir)
    utils.flush_error_stats()
    eval_callback.close()

    print(f"训练完成，模型已保存至: {output_dir}")
    print(f"  最优 checkpoint → {get_best_ckpt_path(output_dir)} "
          f"(pass_rate={eval_callback._best_pass_rate:.4f} @ step {eval_callback._best_step})" if eval_callback._best_step > 0
          else f"  最优 checkpoint → 无（评估未触发或未改善）")
    print(f"  最终 checkpoint → {final_ckpt_path}")
    print(f"  GPU 显存峰值 → {peak_vram_path}")

if __name__ == "__main__":
    if "--dry_run" in sys.argv or "--dry-run" in sys.argv:
        main(dry_run=True)
    elif "--train" in sys.argv:
        main(dry_run=False)
    else:
        raise SystemExit("请使用 --train 启动训练，或使用 --dry-run 检查输出路径")
