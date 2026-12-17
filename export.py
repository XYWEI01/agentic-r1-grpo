import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from config import RESULTS_BASE_DIR, TRAIN_MODEL_CONFIG
from utils import find_latest_lora_result, get_best_ckpt_path, get_final_ckpt_path, resolve_model_path


def verify_merged_model(path):
    if not (path / "config.json").is_file() or (path / "adapter_config.json").exists():
        raise RuntimeError("导出的文件缺少完整基座配置，或仍包含 LoRA 适配器配置")
    if (path / "model.safetensors").is_file():
        return
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        raise RuntimeError("未找到合并后的 safetensors 权重")
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    if not shards or not all((path / shard).is_file() for shard in shards):
        raise RuntimeError("合并后的模型存在缺失分片")


def main():
    parser = argparse.ArgumentParser(description="合并 LoRA 权重并导出 BF16 模型")
    parser.add_argument("source", help="结果目录，或省略目录时直接填写 best / final")
    parser.add_argument("checkpoint", nargs="?", choices=("best", "final"))
    args = parser.parse_args()
    if args.checkpoint:
        result_dir = resolve_model_path(args.source, RESULTS_BASE_DIR)
        checkpoint = args.checkpoint
    elif args.source in ("best", "final"):
        result_dir = find_latest_lora_result(RESULTS_BASE_DIR)
        checkpoint = args.source
    else:
        parser.error("必须指定 best 或 final")
    if not result_dir:
        parser.error("找不到训练结果目录")
    source = Path(get_best_ckpt_path(result_dir) if checkpoint == "best" else get_final_ckpt_path(result_dir))
    if not (source / "adapter_config.json").is_file():
        parser.error(f"未找到 LoRA checkpoint：{source}")

    base_path = TRAIN_MODEL_CONFIG["base_model_name"]
    if not Path(base_path, "config.json").is_file():
        parser.error(f"未找到基座模型：{base_path}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("BF16 模型导出需要 CUDA GPU")

    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, device_map={"": 0})
    tokenizer_path = source if (source / "tokenizer_config.json").is_file() else base_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    adapter = PeftModel.from_pretrained(base, str(source), is_trainable=False)
    with torch.no_grad():
        merged = adapter.merge_and_unload(safe_merge=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = Path(result_dir) / f"Agentic_R1_Merged_{checkpoint}_{stamp}"
    with TemporaryDirectory(prefix=".merged-", dir=result_dir) as temporary:
        staged = Path(temporary) / "model"
        merged.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        verify_merged_model(staged)
        os.rename(staged, target)
    print(f"{checkpoint} 已合并并导出到 {target}")


if __name__ == "__main__":
    main()
