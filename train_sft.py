import argparse
import gc
import json
import math
from collections import Counter
from pathlib import Path

import utils
from config import LORA_CONFIG, RESULTS_BASE_DIR, SPLIT_CONFIG, TRAIN_MODEL_CONFIG
from dataset import generate_split, normalize_query, save_splits, split_stats, write_json
from test import load_and_evaluate
from train import (
    create_training_output_dir, dependency_versions, write_checkpoint_manifest, write_peak_vram,
)
from utils import get_final_ckpt_path, save_code_snapshot, save_peft_checkpoint


SFT_CONFIG = {
    "max_length": 1024,
    "completion_only_loss": True,
    "packing": False,
    "bf16": True,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 1,
    "learning_rate": 5e-5,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 4,
    "seed": SPLIT_CONFIG["train"]["seed"],
    "logging_steps": 5,
    "logging_first_step": True,
    "save_strategy": "no",
    "report_to": "wandb",
    "remove_unused_columns": False,
    "dataset_kwargs": {"skip_prepare_dataset": True},
}


def prepare_sft_data(tokenizer, cases, max_length):
    from datasets import Dataset

    prompts = [case["prompt"] for case in cases]
    conversations = [
        case["prompt"] + [{"role": "assistant", "content": case["expected_output"]}]
        for case in cases
    ]
    prefix = tokenizer.apply_chat_template(
        prompts, tokenize=True, add_generation_prompt=True, truncation=False, return_dict=False,
    )
    full = tokenizer.apply_chat_template(
        conversations, tokenize=True, add_generation_prompt=False, truncation=False, return_dict=False,
    )

    rows = []
    for case, prompt_ids, input_ids in zip(cases, prefix, full, strict=True):
        completion = input_ids[len(prompt_ids):]
        if input_ids[:len(prompt_ids)] != prompt_ids or tokenizer.eos_token_id not in completion:
            raise ValueError(f"{case['case_id']} 的助手边界或结束符有误")
        if len(input_ids) > max_length:
            raise ValueError(f"{case['case_id']} 长度为 {len(input_ids)}，超过 {max_length}")
        mask = [0] * len(prompt_ids) + [1] * len(completion)
        rows.append({"input_ids": input_ids, "completion_mask": mask})

    summary = {
        "max_input_tokens": max(len(row["input_ids"]) for row in rows),
        "min_completion_tokens": min(sum(row["completion_mask"]) for row in rows),
        "max_completion_tokens": max(sum(row["completion_mask"]) for row in rows),
    }
    return Dataset.from_list(rows), summary


def verify_collator(collator, dataset, torch):
    examples = [min(dataset, key=lambda row: len(row["input_ids"])),
                max(dataset, key=lambda row: len(row["input_ids"]))]
    batch = collator(examples)
    for index, example in enumerate(examples):
        ids = torch.tensor(example["input_ids"])
        mask = torch.tensor(example["completion_mask"], dtype=torch.bool)
        active = batch["attention_mask"][index].bool()
        labels = batch["labels"][index]
        if not torch.equal(labels[active], ids.masked_fill(~mask, -100)) or (labels[~active] != -100).any():
            raise RuntimeError("SFT collator 未正确屏蔽 prompt 或 padding")


def train_sft(base_path, cases, output_dir, smoke, init_adapter=None):
    lora_settings = LORA_CONFIG
    if init_adapter is not None:
        lora_settings = json.loads((init_adapter / "adapter_config.json").read_text(encoding="utf-8"))
        adapter_base = lora_settings.get("base_model_name_or_path")
        if lora_settings.get("peft_type") != "LORA" or not adapter_base or Path(adapter_base).resolve() != base_path:
            raise ValueError(f"续训适配器必须基于当前 Qwen 模型：{init_adapter}")

    # 必须在导入 Transformers 和 TRL 前安装 Unsloth 补丁。
    from unsloth import FastLanguageModel
    import torch
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("SFT 需要支持 BF16 的 CUDA GPU")
    torch.cuda.reset_peak_memory_stats()
    config = {**SFT_CONFIG, "output_dir": str(output_dir)}
    if smoke:
        config.update(max_steps=1, warmup_steps=0, lr_scheduler_type="constant")

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(init_adapter or base_path),
            max_seq_length=config["max_length"],
            dtype=torch.bfloat16,
            load_in_4bit=False,
            use_gradient_checkpointing=LORA_CONFIG["use_gradient_checkpointing"],
        )
        tokenizer.padding_side = "right"
        train_data, token_stats = prepare_sft_data(tokenizer, cases, config["max_length"])
        if init_adapter is None:
            model = FastLanguageModel.get_peft_model(
                model, **LORA_CONFIG, random_state=config["seed"],
            )
        else:
            print(f"从 LoRA 权重续训：{init_adapter}", flush=True)
        collator = DataCollatorForLanguageModeling(
            pad_token_id=tokenizer.pad_token_id, completion_only_loss=True,
        )
        trainer = SFTTrainer(
            model=model, args=SFTConfig(**config), train_dataset=train_data,
            processing_class=tokenizer, data_collator=collator,
        )
        if trainer.accelerator.num_processes != 1:
            raise RuntimeError("SFT 只支持当前单卡批次配置")
        verify_collator(trainer.data_collator, trainer.train_dataset, torch)

        trainable = [param for param in trainer.model.parameters() if param.requires_grad]
        if not trainable or trainer.model.get_input_embeddings().weight.dtype != torch.bfloat16:
            raise RuntimeError("未得到 BF16 基座与可训练 LoRA 参数")
        with torch.no_grad():
            for param in trainable:
                if param.dtype != torch.float32:
                    param.data = param.data.to(torch.float32)
        initial = [param.detach().cpu().clone() for param in trainable] if smoke else None
        precision = {
            "trainable_parameters": sum(param.numel() for param in trainable),
            "trainable_tensors": len(trainable),
            "trainable_dtype": str(torch.float32),
            "base_embedding_dtype": str(trainer.model.get_input_embeddings().weight.dtype),
        }
        write_json(output_dir / "training_config.json", {
            "stage": "sft", "smoke": smoke, "model": {**TRAIN_MODEL_CONFIG, "base_model_name": str(base_path)},
            "lora": lora_settings, "sft": config, "token_stats": token_stats,
            "init_adapter": str(init_adapter) if init_adapter is not None else None,
            "precision": precision, "dependencies": dependency_versions(),
            "gpu": torch.cuda.get_device_name(),
        })
        print(f"SFT 数据检查通过，{len(train_data)} 条，{token_stats}", flush=True)

        class FirstOptimizerStep(TrainerCallback):
            checked = False

            def on_step_end(self, args, state, control, optimizer=None, **kwargs):
                if self.checked or trainer.accelerator.optimizer_step_was_skipped:
                    return
                if not isinstance(getattr(optimizer, "optimizer", optimizer), torch.optim.AdamW):
                    raise RuntimeError("实际优化器与 AdamW 配置不符")
                floats = [
                    value for entry in optimizer.state.values() for value in entry.values()
                    if torch.is_tensor(value) and value.is_floating_point()
                ]
                if not floats or any(value.dtype != torch.float32 for value in floats):
                    raise RuntimeError("AdamW 浮点状态未初始化为 FP32")
                info = {"step": state.global_step, "floating_dtypes": dict(Counter(str(v.dtype) for v in floats))}
                write_json(output_dir / "optimizer_precision.json", info)
                self.checked = True

        precision_check = FirstOptimizerStep()
        trainer.add_callback(precision_check)
        result = trainer.train()
        if not precision_check.checked or not math.isfinite(result.training_loss):
            raise RuntimeError("SFT 未完成有效的优化步")
        if initial is not None:
            changed = sum(
                not torch.equal(param.detach().cpu(), before)
                for param, before in zip(trainable, initial, strict=True)
            )
            if changed == 0:
                raise RuntimeError("SFT 单步验证没有更新 LoRA 权重")
            write_json(output_dir / "smoke_update.json", {
                "updated_tensors": changed, "trainable_tensors": len(trainable),
            })

        final_path = get_final_ckpt_path(str(output_dir))
        save_peft_checkpoint(trainer, final_path)
        write_checkpoint_manifest(final_path, checkpoint_type="sft", step=result.global_step)
        write_json(output_dir / "training_metrics.json", {
            "global_step": result.global_step, "metrics": result.metrics, "history": trainer.state.log_history,
        })
        print(f"SFT checkpoint 已保存到 {final_path}", flush=True)
        return final_path
    finally:
        write_peak_vram(output_dir, torch)


def validation_cases(cases, smoke):
    if smoke:
        targeted = ("clarify_invalid", "refuse_with_params")
        return [next(case for case in cases if case["sample_type"] == kind) for kind in targeted]
    return cases


def main(smoke=False, init_adapter=None):
    base_path = Path(TRAIN_MODEL_CONFIG["base_model_name"]).resolve()
    if not (base_path / "config.json").is_file():
        raise FileNotFoundError(f"未找到基座模型：{base_path}")

    splits = {name: generate_split(name) for name in ("train", "validation")}
    stats = {name: split_stats(name, cases) for name, cases in splits.items()}
    train_queries = {normalize_query(case["query"]) for case in splits["train"]}
    if train_queries.intersection(normalize_query(case["query"]) for case in splits["validation"]):
        raise ValueError("SFT 训练集与验证集存在重复请求")
    results_dir = Path(RESULTS_BASE_DIR) / "smoke" if smoke else Path(RESULTS_BASE_DIR)
    output_dir = Path(create_training_output_dir(results_dir, base_name="Agentic_R1_SFT"))
    print(f"SFT 输出目录：{output_dir}", flush=True)
    save_code_snapshot(output_dir)
    save_splits(output_dir, splits, stats)
    final_path = train_sft(base_path, splits["train"], output_dir, smoke, init_adapter)

    import torch

    gc.collect()
    torch.cuda.empty_cache()
    utils.configure_error_stats_path(output_dir / "validation_error_stats.json")
    cases = validation_cases(splits["validation"], smoke)
    report = load_and_evaluate(str(base_path), final_path, cases, "SFT 验证")
    write_json(output_dir / "validation_results.json", {
        "stage": "sft", "split": "validation", "smoke": smoke, "checkpoint": final_path, **report,
    })
    utils.flush_error_stats()
    if all(any(reason.startswith("inference_error:") for reason in row["failure_reasons"]) for row in report["records"]):
        raise RuntimeError("重载 SFT checkpoint 后的验证推理全部失败")
    print(json.dumps(report["summary_metrics"], ensure_ascii=False, indent=2), flush=True)
    print(f"SFT 验证报告：{output_dir / 'validation_results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练电商客服 Agent 的 SFT LoRA")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="运行一个有非零学习率的优化步并重载 checkpoint")
    mode.add_argument("--train", action="store_true", help="训练一轮并运行完整验证集")
    parser.add_argument("--init-adapter", type=Path, help="从已有 LoRA 权重续训，重新初始化优化器和调度器")
    args = parser.parse_args()
    init_adapter = args.init_adapter.resolve() if args.init_adapter is not None else None
    if init_adapter is not None and not (init_adapter / "adapter_config.json").is_file():
        parser.error(f"找不到 LoRA checkpoint：{init_adapter}")
    main(smoke=args.smoke, init_adapter=init_adapter)
