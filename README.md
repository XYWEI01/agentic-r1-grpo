# Active-Agentic-R1：知识库路由与主动澄清 Agent

本项目使用 **GRPO + LoRA** 微调 Qwen2.5-3B-Instruct，训练一个面向电商服务的 Active Knowledge-Gated Agent。模型读取用户请求后，先在 `<think>` 中判断业务意图、知识库和必需槽位，再选择且只能选择 Execute、Ask Clarification、Refuse 三种动作之一。

项目面向单张 NVIDIA RTX 4090D CUDA GPU，训练、评测和模型导出入口均要求可用的 CUDA 环境。

## 业务范围与输出协议


| 知识库  | 主题     | 必需槽位                         |
| ------- | -------- | -------------------------------- |
| `KB001` | 退换货   | `user`、`order_id`               |
| `KB002` | 开发票   | `user`、`order_id`               |
| `KB003` | 物流延迟 | `user`、`order_id`、`delay_days` |

`order_id` 必须是 10 位纯数字。含字母、长度错误或非数字文本的订单号均视为槽位无效，模型必须主动追问。

三态输出格式：

```text
<think>...</think>
<tool_call>{"action":"Execute", ...}</tool_call>
```

```text
<think>...</think>
<tool_call>{"action":"Ask Clarification", ...}</tool_call>
```

```text
<think>...</think>
<tool_call>{"action":"Refuse", ...}</tool_call>
```

三个动作统一使用一个 `<tool_call>` 外壳，通过 JSON 的 `action` 字段区分。

## 训练数据

`dataset.py` 使用固定随机种子生成 1000 条训练数据，并在转换为 Hugging Face `Dataset` 前执行全局打乱：


| 动作    | 数量 | 占比 |
| ------- | ---: | ---: |
| Execute |  800 |  80% |
| Clarify |  100 |  10% |
| Refuse  |  100 |  10% |

100 条 Clarify 固定拆为：

- 50 条真实缺少一个必需槽位；
- 50 条订单号已出现但格式非法的负样本。

脏订单号样本使用 `dirty_order_id=True` 标记，其 Ground Truth 固定为 `clarify` 和 `missing_slot="order_id"`。比例可通过 `DATASET_CONFIG["dirty_order_id_ratio_within_clarify"]` 调整。

每条数据包含：

```text
prompt
expected_action
expected_kb_id
expected_output
dirty_order_id
```

## 项目结构

```text
agentic_r1-github/
├── config.py                    # Prompt、知识库、数据、训练、评测与导出配置
├── dataset.py                   # 三态训练数据与脏订单号负样本生成
├── utils.py                     # 三态解析、Ground Truth、路径、日志与原子 checkpoint 工具
├── train.py                     # 五维 Reward、GRPO 训练、Callback、评测与产物管理
├── test.py                      # 独立三态评测、指标聚合和 Base/微调对比报告
├── export.py                    # 合并 LoRA 并导出 16-bit 模型
├── requirements.txt
└── environment-gpu.yml
```

## 环境准备

推荐使用 `environment-gpu.yml` 创建 Linux/CUDA 环境：

```bash
conda env create -f environment-gpu.yml
conda activate active-agentic-r1
```

项目锁定 `trl==0.29.1`。主要依赖包括 PyTorch、Transformers、TRL、Unsloth、Datasets、PEFT 和 W&B。

基座模型路径在 `config.py` 中配置：

```python
TRAIN_MODEL_CONFIG = {
    "base_model_name": "./Qwen2.5-3B-Instruct-Local",
}
```

默认目录结构：

```text
agentic_r1-github/
└── Qwen2.5-3B-Instruct-Local/
    ├── config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── model-*.safetensors
```

也可以把 `base_model_name` 改为服务器上的绝对路径。

## 运行方式

### 正式训练

正式训练必须显式传入 `--train`：

```bash
python train.py --train
```

> 注意：裸运行 `python train.py` 不会启动训练；必须显式传入 `--train`。

### 干跑路径检查

```bash
python train.py --dry_run
```

该命令只创建并打印时间戳产物目录，不加载模型、不执行训练。

### 独立评测

自动选择 `results/` 下最新训练结果：

```bash
python test.py
```

指定时间戳目录、相对路径或绝对路径：

```bash
python test.py Agentic_R1_Lora_20260814_120000
```

评测集固定为 100 条：Execute 50、Clarify 25、Refuse 25，其中包含 15 条脏订单号。主要指标包括：

- `overall_pass_rate`
- `format_accuracy`
- `tri_state_accuracy`
- `clarification_precision`
- `ood_anti_hallucination_rate`
- `kb_routing_accuracy`
- `slot_precision`
- 三态混淆矩阵
- 平均思考长度与端到端推理耗时

### 导出模型

```bash
python export.py best
python export.py final
```

指定训练结果：

```bash
python export.py Agentic_R1_Lora_20260814_120000 best
```

导出结果保存在对应训练目录下：

```text
Agentic_R1_Merged_best_YYYYMMDD_HHMMSS/
```

模型合并导出需要安装 Unsloth 的 Linux/CUDA 环境。

## Reward 设计

GRPO 使用五个加权 Reward，权重之和为 1.0：


| Reward      | 权重 | 作用                                                |
| ----------- | ---: | --------------------------------------------------- |
| Format      | 0.15 | 检查`<think>` 与唯一动作标签的合法结构              |
| Action      | 0.30 | 检查 Execute、Clarify、Refuse 是否命中 Ground Truth |
| Fulfillment | 0.25 | 检查 KB、slots、missing_slot 或拒绝理由             |
| CoT         | 0.20 | 评估思考内容，并内嵌防复读硬约束                    |
| Penalty     | 0.10 | 对过长思考施加连续负奖励                            |

`anti_looping_reward_func` 作为独立监控分项传入 Trainer，但权重为 `0.0`，因为它已经在 CoT Reward 内生效，避免重复计分。

`AdaptiveKLCallback` 在训练早期使用较低 beta，随后按 `0.02 → 0.04 → 0.06 → 0.08` 阶梯收紧。KL 超过 0.08 会写入警告日志；训练开始和每次周期评测后保存滚动恢复点，连续两个相邻 Step 超过 0.15 时恢复最近恢复点中的 LoRA、优化器和学习率调度器状态。


## 关键训练配置

当前 `config.py` 默认值：


| 参数                          |   默认值 |
| ----------------------------- | -------: |
| `max_steps`                   |     1000 |
| `learning_rate`               |   `5e-6` |
| `lr_scheduler_type`           | `cosine` |
| `warmup_steps`                |       50 |
| `per_device_train_batch_size` |        8 |
| `gradient_accumulation_steps` |        2 |
| `num_generations`             |        8 |
| `generation_batch_size`       |        8 |
| `max_prompt_length`           |      640 |
| `max_completion_length`       |     1536 |
| `eval_steps`                  |       50 |
| `completions_log_steps`       |       50 |


MIT
