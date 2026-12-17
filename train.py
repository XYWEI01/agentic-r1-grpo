import argparse
import csv
import inspect
import json
import logging
import math
import os
from collections import Counter
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import utils
from config import GRPO_TRAINING_CONFIG, LORA_CONFIG, RESULTS_BASE_DIR, REWARD_WEIGHTS, RUN_CONFIG, TRAIN_MODEL_CONFIG
from dataset import generate_all_splits, generate_training_data, save_splits, write_json
from kl_schedule import AdaptiveKLCallback
from rewards import (
    action_reward_func, anti_looping_reward_func, configure_reward_tokenizer, cot_reward_func,
    cot_token_count, format_reward_func, fulfillment_reward_func, penalty_reward_func, repeat_ratio,
)
from test import compute_metrics, evaluate_case
from utils import (
    KLLogger, extract_think_text, get_best_ckpt_path, get_final_ckpt_path,
    parse_model_output, save_code_snapshot, save_peft_checkpoint,
)

LOGGER = logging.getLogger(__name__)
REWARD_FUNCS = [
    format_reward_func, action_reward_func, fulfillment_reward_func,
    cot_reward_func, penalty_reward_func, anti_looping_reward_func,
]
TRAIN_REWARD_WEIGHTS = [
    REWARD_WEIGHTS[key] for key in ("format", "action", "fulfillment", "cot", "efficiency")
] + [0.0]
DEPENDENCIES = ("torch", "torchao", "transformers", "trl", "unsloth", "unsloth_zoo", "peft", "datasets", "wandb")


# 创建唯一的绝对时间戳目录，作为单次训练的产物根目录。
def create_training_output_dir(results_base_dir=RESULTS_BASE_DIR, base_name=None, now=None):
    """创建 results/Agentic_R1_Lora_YYYYMMDD_HHMMSS；重名时追加序号。"""
    base_name = base_name or RUN_CONFIG["name"]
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
def write_peak_vram(output_dir, torch):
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
        file.write(f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}\n")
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

def compute_batch_behavior_metrics(completions, advantages=None):
    actions = [parse_model_output(item).action for item in completions]
    thoughts = [extract_think_text(item) for item in completions]
    total = len(actions)
    if not total:
        return {}
    metrics = {
        f"action_{action}_ratio": actions.count(action) / total
        for action in ("execute", "clarify", "refuse")
    }
    metrics.update(
        cot_length=sum(map(cot_token_count, thoughts)) / total,
        ngram_repeat_ratio=sum(map(repeat_ratio, thoughts)) / total,
    )
    if advantages is not None:
        values = list(advantages)
        if values:
            metrics.update(
                advantage_mean=sum(values) / len(values),
                advantage_min=min(values), advantage_max=max(values),
            )
    return metrics


# 每步写入本地 CSV 的指标列
_METRIC_FIELDS = [
    "global_step",
    "event",
    "beta",
    "beta_schedule_step",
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
    "cot_length",                 # 平均思考 token 数
    "ngram_repeat_ratio",         # 3-gram 重复率
    "action_execute_ratio",       # Execute 生成占比
    "action_clarify_ratio",       # Clarify 生成占比
    "action_refuse_ratio",        # Refuse 生成占比
]


class LocalMetricsCallback:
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

    def _init_header(self):
        self._header = _METRIC_FIELDS
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._header)
            writer.writeheader()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        logs = dict(logs)
        if not any(key in logs for key in ("loss", "reward", "kl")):
            return
        logs["global_step"] = state.global_step
        logs["event"] = "training"
        # 为 TRL 原生指标写入稳定的报告别名。
        clipped_ratio = logs.get("completions/clipped_ratio", logs.get("completions/clipped_frac"))
        if clipped_ratio is not None:
            logs["truncation_hit_rate"] = clipped_ratio
        if self._trainer is not None and hasattr(self._trainer, "_logs"):
            trainer_logs = self._trainer._logs
            completions = trainer_logs.get("completion", [])
            advantages = trainer_logs.get("advantages")
            logs.update(compute_batch_behavior_metrics(completions, advantages))
        self.write_row(logs)

    def write_row(self, logs):
        if self._header is None:
            self._init_header()
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._header)
            row = {k: logs.get(k) for k in self._header}
            writer.writerow(row)


class LocalCompletionsCallback:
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
        if not logs or not any(key in logs for key in ("loss", "reward", "kl")):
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


class PeriodicEvalCallback:
    """按验证集通过率选 Best，并维护 KL 异常恢复点。"""

    def __init__(self, trainer, torch, cases, output_dir, model_api, wandb):
        self.trainer = trainer
        self.torch = torch
        self.cases = cases
        self.output_dir = Path(output_dir)
        self.model_api = model_api
        self.wandb = wandb
        self.best_pass_rate = -1.0
        self.best_step = None
        self.last_kl_step = None
        self.consecutive_kl_breaches = 0
        self.rollback_path = self.output_dir / "checkpoints" / "rollback_checkpoint"
        self.kl_logger = KLLogger(
            str(self.output_dir / "kl_warnings.log"), threshold=RUN_CONFIG["kl_warning_threshold"],
        )

    def _save_rollback_checkpoint(self, step):
        def save_training_state(directory):
            self.torch.save(
                {"step": step, "optimizer": self.trainer.optimizer.state_dict()},
                Path(directory) / "rollback_training_state.pt",
            )

        save_peft_checkpoint(self.trainer, self.rollback_path, save_extra=save_training_state)

    def _restore_rollback_checkpoint(self, step, kl):
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        adapter = model.active_adapter
        state = self.torch.load(
            self.rollback_path / "rollback_training_state.pt", map_location="cpu", weights_only=True,
        )
        weights = load_peft_weights(str(self.rollback_path), device=str(self.trainer.accelerator.device))
        result = set_peft_model_state_dict(model, weights, adapter_name=adapter)
        if result.unexpected_keys:
            raise RuntimeError(f"恢复 LoRA 时发现未知权重：{result.unexpected_keys}")
        # 保持当前调度位置与本步 LR，回退适配器和 AdamW 动量。
        optimizer = self.trainer.optimizer
        group_settings = [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ]
        optimizer.load_state_dict(state["optimizer"])
        for group, settings in zip(optimizer.param_groups, group_settings, strict=True):
            group.update(settings)

        event = {
            "trigger_step": step,
            "trigger_kl": kl,
            "restored_checkpoint_step": state["step"],
            "beta": self.trainer.beta,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
        }
        with (self.output_dir / "kl_rollbacks.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")
        LOGGER.warning("KL 恢复：%s", event)

    def on_train_begin(self, args, state, control, **kwargs):
        self._save_rollback_checkpoint(state.global_step)
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "kl" not in logs:
            return control
        step = state.global_step
        if step <= 0 or step == self.last_kl_step:
            return control
        kl = float(logs["kl"])
        if not math.isfinite(kl):
            raise RuntimeError(f"step {step} KL 出现非有限值：{kl}")
        self.kl_logger.check(step, kl)
        breached = kl > RUN_CONFIG["rollback_kl_threshold"]
        if breached:
            self.consecutive_kl_breaches = (
                self.consecutive_kl_breaches + 1 if self.last_kl_step == step - 1 else 1
            )
        else:
            self.consecutive_kl_breaches = 0
        self.last_kl_step = step
        if self.consecutive_kl_breaches >= 2:
            self._restore_rollback_checkpoint(step, kl)
            self.consecutive_kl_breaches = 0
        if step % RUN_CONFIG["eval_steps"] == 0:
            self._evaluate(step)
            if not breached:
                self._save_rollback_checkpoint(step)
        return control

    def _evaluate(self, step):
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        tokenizer = self.trainer.processing_class
        device = self.trainer.accelerator.device
        self.model_api.for_inference(model)
        try:
            records = [evaluate_case(case, model, tokenizer, device) for case in self.cases]
        finally:
            self.model_api.for_training(model)
        if all(row["failure_reasons"] and row["failure_reasons"][0].startswith("inference_error:")
               for row in records):
            raise RuntimeError("全部验证样本生成失败")

        report = compute_metrics(records)
        pass_rate = report["summary_metrics"]["overall_pass_rate"]
        with (self.output_dir / "eval_metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"step": step, "split": "validation", **report}, ensure_ascii=False) + "\n")
        utils.flush_error_stats()

        if self.wandb.run is not None:
            self.wandb.log({"validation/pass_rate": pass_rate, "train/global_step": step})
        if pass_rate > self.best_pass_rate:
            best_path = get_best_ckpt_path(self.output_dir)
            save_peft_checkpoint(self.trainer, best_path)
            metadata = {"step": step, "pass_rate": pass_rate, "split": "validation"}
            write_json(best_path + "_meta.json", metadata)
            write_checkpoint_manifest(best_path, checkpoint_type="best", **metadata)
            self.best_pass_rate, self.best_step = pass_rate, step


def dependency_versions():
    installed = {}
    for name in DEPENDENCIES:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return installed


def validate_train_config(config):
    if not math.isclose(sum(TRAIN_REWARD_WEIGHTS), 1.0):
        raise ValueError("奖励权重之和必须等于 1")
    device_batch = config["per_device_train_batch_size"]
    generation_batch = config["generation_batch_size"]
    accumulation = config["gradient_accumulation_steps"]
    groups = config["num_generations"]
    if groups < 2 or min(generation_batch, device_batch, accumulation) <= 0:
        raise ValueError("GRPO batch 参数必须为正，且 group size 至少为 2")
    if generation_batch % groups or generation_batch % device_batch:
        raise ValueError("单卡 generation_batch_size 必须是 batch size 和 group size 的整数倍")
    if (device_batch * accumulation) % generation_batch:
        raise ValueError("单次优化步必须包含完整的生成批次")
    if config["max_completion_length"] >= TRAIN_MODEL_CONFIG["max_seq_length"]:
        raise ValueError("模型上下文不足以容纳配置的生成长度")


def check_prompt_lengths(tokenizer, splits):
    budget = TRAIN_MODEL_CONFIG["max_seq_length"] - GRPO_TRAINING_CONFIG["max_completion_length"]
    lengths = {}
    for split, cases in splits.items():
        encoded = tokenizer.apply_chat_template(
            [case["prompt"] for case in cases], tokenize=True, add_generation_prompt=True,
            truncation=False, return_dict=False,
        )
        lengths[split] = max(map(len, encoded))
        if lengths[split] > budget:
            raise ValueError(f"{split} 最长 Prompt 为 {lengths[split]} token，超过预算 {budget}")
    return {"prompt_token_budget": budget, "max_prompt_tokens": lengths}


def check_grpo_api(config_class, trainer_class):
    fields = inspect.signature(config_class).parameters
    missing = set(GRPO_TRAINING_CONFIG) - set(fields)
    if missing:
        raise RuntimeError(f"GRPOConfig 缺少配置字段：{sorted(missing)}")
    methods = ("compute_loss", "_compute_loss", "_get_per_token_logps_and_entropies")
    loss_sources = []
    for name in methods:
        method = getattr(trainer_class, name, None)
        if method is not None:
            try:
                loss_sources.append(inspect.getsource(inspect.unwrap(method)))
            except (OSError, TypeError):
                continue
    if not any("self.beta" in source for source in loss_sources):
        raise RuntimeError("无法确认当前 GRPOTrainer 的 loss 从 trainer.beta 动态读取 KL 系数")
    return {
        "max_prompt_length_supported": "max_prompt_length" in fields,
        "dynamic_beta_source": str(inspect.getsourcefile(trainer_class)),
    }


def _dry_run(splits, stats, installed):
    print(json.dumps({"data": stats, "grpo": GRPO_TRAINING_CONFIG, "dependencies": installed},
                     ensure_ascii=False, indent=2))
    print("通过：数据配额、标签、文本隔离、打乱、单卡批次和奖励权重。")
    missing = [name for name, installed_version in installed.items() if installed_version is None]
    if missing:
        print(f"缺少依赖：{', '.join(missing)}。")

    cuda_available = False
    if installed["torch"] is not None:
        import torch

        cuda_available = torch.cuda.is_available()
    if not missing and installed["trl"] == "0.29.1":
        if cuda_available:
            import unsloth  # noqa: F401

        from trl import GRPOConfig, GRPOTrainer

        print(check_grpo_api(GRPOConfig, GRPOTrainer))
        config = GRPOConfig(**GRPO_TRAINING_CONFIG, output_dir="grpo_dry_run", reward_weights=TRAIN_REWARD_WEIGHTS)
        print(f"通过：实际 GRPOConfig 采样 temperature={config.temperature}、top_p={config.top_p}，CUDA 可用：{cuda_available}。")
        if not cuda_available:
            print("跳过 Unsloth GPU 补丁检查，已验证原生 TRL 接口。")
    else:
        print("跳过 Unsloth 补丁及实际 GRPOConfig 检查。需要完整依赖和 TRL 0.29.1。")

    base_path = TRAIN_MODEL_CONFIG["base_model_name"]
    if installed["transformers"] is None or not Path(base_path, "tokenizer_config.json").is_file():
        print(f"跳过本地 Qwen Prompt token 检查：tokenizer 或 Transformers 缺失（{base_path}）。")
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
        print(check_prompt_lengths(tokenizer, splits))

    if installed["datasets"] is not None:
        data = generate_training_data(splits["train"])
        if len(data) != len(splits["train"]) or not isinstance(data[0]["expected_paras"], str):
            raise RuntimeError("训练标签 Arrow 转换失败")
        print("通过：Hugging Face Dataset 结构及参数 JSON 列。")

    print("跳过实际前向、反向、优化器状态及显存峰值检查。dry_run 未加载模型权重或启动训练。")


def main(dry_run=False):
    validate_train_config(GRPO_TRAINING_CONFIG)
    splits, stats = generate_all_splits()
    installed = dependency_versions()
    if dry_run:
        _dry_run(splits, stats, installed)
        return
    missing = [name for name, installed_version in installed.items() if installed_version is None]
    if missing or installed["trl"] != "0.29.1":
        raise RuntimeError(f"训练需要完整依赖和 TRL 0.29.1。当前版本：{installed}")

    # 先加载 Unsloth，使它在导入 Transformers/TRL 前安装训练补丁。
    from unsloth import FastLanguageModel
    import torch
    import wandb
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("训练需要支持 BF16 的 CUDA GPU")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("当前实验批次配置只支持单进程、单卡")
    api = check_grpo_api(GRPOConfig, GRPOTrainer)
    base_path = TRAIN_MODEL_CONFIG["base_model_name"]
    if not Path(base_path, "config.json").is_file():
        raise FileNotFoundError(f"未找到本地基座模型：{base_path}")

    output_dir = create_training_output_dir()
    artifacts = configure_training_artifact_paths(output_dir)
    save_code_snapshot(output_dir)
    save_splits(output_dir, splits, stats)
    handler = logging.FileHandler(Path(output_dir) / "training.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    torch.cuda.reset_peak_memory_stats()
    periodic = None
    print(f"训练输出：{output_dir}")
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_path,
            max_seq_length=TRAIN_MODEL_CONFIG["max_seq_length"],
            load_in_4bit=TRAIN_MODEL_CONFIG["load_in_4bit"],
            dtype=getattr(torch, TRAIN_MODEL_CONFIG["torch_dtype"]),
        )
        tokenizer.padding_side = "left"
        configure_reward_tokenizer(tokenizer)
        prompt_stats = check_prompt_lengths(tokenizer, splits)
        model = FastLanguageModel.get_peft_model(
            model, **LORA_CONFIG, random_state=GRPO_TRAINING_CONFIG["seed"],
        )
        if not hasattr(model, "warnings_issued"):
            model.warnings_issued = {}

        config = {**GRPO_TRAINING_CONFIG, "output_dir": output_dir, "reward_weights": TRAIN_REWARD_WEIGHTS}
        if api["max_prompt_length_supported"]:
            config["max_prompt_length"] = prompt_stats["prompt_token_budget"]
        training_args = GRPOConfig(**config)
        if training_args.world_size != 1:
            raise RuntimeError("GRPOConfig 解析出了多进程训练")

        adaptive = None

        class LoggedGRPOTrainer(GRPOTrainer):
            def log(self, logs, *args, **kwargs):
                if any(key in logs for key in ("loss", "reward", "kl")):
                    logs = {**logs, "beta": self.beta, "beta_schedule_step": adaptive.current_step if adaptive is not None else 0}
                return super().log(logs, *args, **kwargs)

        trainer = LoggedGRPOTrainer(
            model=model, reward_funcs=REWARD_FUNCS, args=training_args,
            train_dataset=generate_training_data(splits["train"]), processing_class=tokenizer,
        )
        if trainer.processing_class is not tokenizer:
            raise RuntimeError("GRPOTrainer 未保留已绑定的 Qwen tokenizer")
        if trainer.beta != GRPO_TRAINING_CONFIG["beta"]:
            raise RuntimeError(f"GRPOTrainer 初始 beta 不一致：{trainer.beta}")
        actual_sampling = {
            "temperature": trainer.generation_config.temperature,
            "top_p": trainer.generation_config.top_p,
            "max_new_tokens": trainer.generation_config.max_new_tokens,
            "num_generations": trainer.num_generations,
        }
        expected_sampling = {
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "max_new_tokens": config["max_completion_length"],
            "num_generations": config["num_generations"],
        }
        if actual_sampling != expected_sampling:
            raise RuntimeError(f"GRPOTrainer 实际采样配置不一致：{actual_sampling}")

        trainable = [param for param in trainer.model.parameters() if param.requires_grad]
        with torch.no_grad():
            for param in trainable:
                if param.dtype != torch.float32:
                    param.data = param.data.to(torch.float32)
        parameter_count = sum(param.numel() for param in trainer.model.parameters())
        trainable_count = sum(param.numel() for param in trainable)
        if not trainable_count or trainer.model.get_input_embeddings().weight.dtype != torch.bfloat16:
            raise RuntimeError("未得到 BF16 基座与可训练 LoRA 参数")
        precision = {
            "parameters": parameter_count,
            "trainable_parameters": trainable_count,
            "trainable_ratio": trainable_count / parameter_count,
            "dtypes": dict(Counter(str(param.dtype) for param in trainer.model.parameters())),
            "trainable_dtypes": dict(Counter(str(param.dtype) for param in trainable)),
        }
        LOGGER.info("精度检查 %s，GPU %s", precision, torch.cuda.get_device_name())
        print(f"精度检查：{precision}")
        write_json(Path(output_dir) / "training_config.json", {
            "model": TRAIN_MODEL_CONFIG, "lora": LORA_CONFIG, "grpo": config, "run": RUN_CONFIG,
            "dependencies": installed, "gpu": torch.cuda.get_device_name(),
            "precision": precision, "api": api, "prompt": prompt_stats, "sampling": actual_sampling,
        })

        class OptimizerPrecisionCallback(TrainerCallback):
            checked = False

            def on_step_end(self, args, state, control, optimizer=None, **kwargs):
                if not self.checked and not trainer.accelerator.optimizer_step_was_skipped:
                    if not isinstance(getattr(optimizer, "optimizer", optimizer), torch.optim.AdamW):
                        raise RuntimeError("实际优化器与 AdamW 配置不一致")
                    floats = [
                        value for values in optimizer.state.values() for value in values.values()
                        if torch.is_tensor(value) and value.is_floating_point()
                    ]
                    if not floats or any(value.dtype != torch.float32 for value in floats):
                        raise RuntimeError("AdamW 优化器状态未完整初始化为 FP32")
                    info = {"step": state.global_step, "floating_dtypes": dict(Counter(str(v.dtype) for v in floats))}
                    write_json(Path(output_dir) / "optimizer_precision.json", info)
                    LOGGER.info("优化器精度检查 %s", info)
                    self.checked = True

        class MetricsCallback(LocalMetricsCallback, TrainerCallback):
            """将本地指标写入 CSV。"""

        class CompletionsCallback(LocalCompletionsCallback, TrainerCallback):
            """将生成样本写入 JSONL。"""

        class KLCallback(AdaptiveKLCallback, TrainerCallback):
            """在每个优化步开始前同步 KL 系数。"""

        class ValidationCallback(PeriodicEvalCallback, TrainerCallback):
            """管理验证集评测与 KL 恢复。"""

        metrics = MetricsCallback(artifacts["metrics_csv"])
        metrics.bind_trainer(trainer)

        def log_beta(step, beta):
            metrics.write_row({"global_step": step, "beta": beta, "beta_schedule_step": step, "event": "beta_schedule"})
            LOGGER.info("优化步 %s 生效 beta=%.2f", step, beta)
            if wandb.run is not None:
                wandb.log({"train/beta_schedule": beta, "train/global_step": step})

        adaptive = KLCallback(trainer, log_beta)
        completions = CompletionsCallback(artifacts["completions_dir"], RUN_CONFIG["completions_log_steps"])
        completions.bind_trainer(trainer)
        periodic = ValidationCallback(trainer, torch, splits["validation"], output_dir, FastLanguageModel, wandb)
        for callback in (adaptive, OptimizerPrecisionCallback(), metrics, completions, periodic):
            trainer.add_callback(callback)

        trainer.train()
        final_path = get_final_ckpt_path(output_dir)
        save_peft_checkpoint(trainer, final_path)
        step = trainer.state.global_step
        write_json(final_path + "_meta.json", {"step": step})
        write_checkpoint_manifest(final_path, checkpoint_type="final", step=step)
        print(f"Final：{final_path}，step {step}")
        if periodic.best_step is not None:
            print(f"Best：{get_best_ckpt_path(output_dir)}，验证集 {periodic.best_pass_rate:.2%} @ {periodic.best_step}")
    finally:
        peak_path = write_peak_vram(output_dir, torch)
        LOGGER.info("GPU 峰值已记录到 %s", peak_path)
        utils.flush_error_stats()
        if periodic is not None:
            periodic.kl_logger.close()
        LOGGER.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="电商客服 Agent GRPO 训练")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry_run", "--dry-run", action="store_true")
    mode.add_argument("--train", action="store_true")
    main(dry_run=parser.parse_args().dry_run)
