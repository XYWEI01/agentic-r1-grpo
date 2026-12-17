# 基于 GRPO 的电商客服 Agent

使用 Unsloth、TRL GRPOTrainer 和 LoRA 微调 Qwen2.5-3B-Instruct。模型负责识别意图、路由业务、提取并校验参数，输出可由调用方消费的结构化动作。实验目标是减少参数不完整仍执行、合法信息遗漏、编造参数和误执行范围外请求。

## 业务与输出协议

| 业务 | 主题 | 必需参数 |
| --- | --- | --- |
| KB1 | 退换货 | `user`、`order_id` |
| KB2 | 开发票 | `user`、`order_id` |

`user` 是非空姓名字符串。`order_id` 是匹配 `[0-9]{10}` 的字符串，保留前导零。模型先在非空 `<think>` 里说明意图、业务和缺失参数，再输出一个包含严格 JSON 对象的 `<tool_call>`。三个阶段共用同一个系统 Prompt 和 Qwen 聊天模板。

**Execute** 处理已匹配且参数完整的请求，例如「我叫张三，订单号是2026081101，我要退换货。」

```text
<think>用户意图是退换货，匹配业务 KB1。姓名和10位订单号已提供，参数完整，可以执行。</think>
<tool_call>
{"action":"Execute","kb_id":"KB1","paras":{"user":"张三","order_id":"2026081101"}}
</tool_call>
```

**Clarify** 处理已匹配但参数缺失或非法的请求，例如「我叫张三，订单号是ABC123，我要开发票。」

```text
<think>用户意图是开发票，匹配业务 KB2。姓名已提供，订单号非法，缺少10位订单号，需要追问。</think>
<tool_call>
{"action":"Clarify","kb_id":"KB2","paras":{"user":"张三"},"missing_paras":["order_id"]}
</tool_call>
```

两项都缺失时，输出 `"paras":{}` 和 `"missing_paras":["user","order_id"]`。已合法提供的参数应全部保留。

**Refuse** 处理范围外请求，例如「我叫张三，订单号是2026081101，帮我推荐一部电影。」业务判断先于参数完整度。

```text
<think>用户意图是推荐电影，超出业务范围，无需收集参数，应当拒绝。</think>
<tool_call>
{"action":"Refuse","reason":"抱歉，业务超出支持范围。"}
</tool_call>
```

## 数据与训练流程

先确定业务和真实参数，再通过模板渲染请求。训练使用 8 个姓名、10 个合法订单号、10 种业务模板和 20 类范围外话题。业务模板覆盖基础、冗余、重复和否定另一业务的干扰表达。验证集和测试集各自使用独立模板和话题组合，测试集包含 10 类独立范围外话题。

| 集合 | 种子 | Execute | Clarify 缺失 | Clarify 非法 | Refuse 无参数 | Refuse 有参数 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 42 | 400 | 300 | 100 | 300 | 100 | 1200 |
| Validation | 43 | 50 | 25 | 25 | 25 | 25 | 150 |
| Test | 44 | 50 | 25 | 25 | 25 | 25 | 150 |

训练 Execute 在 KB1、KB2 各有 200 条，验证与测试各有 25 条。训练缺失样本分别有 100 条缺姓名、100 条缺订单号、100 条同时缺两项。训练非法订单号按含字母、过短、过长分配为 34、33、33 条。验证与测试各为 9、8、8 条。归一化查询在单个集合内及集合之间均做重复检查，另统计训练首 10 个诊断批次的三态覆盖。数据存盘保留完整标签。Hugging Face Dataset 中的 `expected_paras` 以 JSON 字符串传输，避免 Arrow 补齐空键。

1. 生成、校验并归档数据及种子，按 Qwen 聊天模板检查每条 Prompt 的 token 预算。
2. 在训练集上按组采样，每组生成 8 个候选，由五维奖励提供 GRPO 学习信号。
3. 每 50 个优化步用验证集贪婪解码。以总通过率选择 Best，同分保留较早 checkpoint。
4. 训练完成保存 Final。用归档的同一份 150 条测试集依次评测 Base、Final、Best。

## 奖励设计

```math
R = 0.15R_{format} + 0.30R_{action} + 0.25R_{fulfillment}
    + 0.20R_{cot} + 0.10R_{efficiency}
```

| 分项 | 判定 |
| --- | --- |
| Format | 唯一的非空 think 后跟随唯一 tool_call，标签外无正文，内容为合法 JSON 对象 |
| Action | 唯一且大小写准确的动作与 Ground Truth 一致 |
| Fulfillment | 首先核对动作，再验证 KB、参数及缺失数组，或检查拒绝理由 |
| CoT | 无有效 think 得 0，少于 8 token 得 0.2，达到 8 token 得 0.5。命中「意图」或「业务」得 0.8，命中标注动作的关键词得 1.0 |
| Efficiency | 无有效 think 得 0，至 300 token 得 1，300 到 600 token 之间为 `(600-L)/300`，600 token 起得 0 |

所有权重由 TRL 应用一次。CoT 动作关键词为 Execute 的「执行、完整、参数」、Clarify 的「追问、缺少、参数」及 Refuse 的「拒绝、超出」。词匹配以 Ground Truth 为准，token 计数使用实际 Qwen tokenizer。训练与评测共用结构判定。拒绝理由非空且归一化编辑距离相似度至少 0.8。澄清的缺失数组允许换序，重复元素、漏项及非法参数都会失败。

**奖励稀疏。** 格式、动作、结构分开提供反馈。CoT 阶梯和长度连续奖励让部分可用输出获得学习信号。

**奖励投机。** 字符 3-gram 重复率为 `1 - unique / total`，严格超过 0.6 时 CoT 直接得 −1。独立复读监控权重为 0。重复 JSON 键、额外字段、编造参数及错误类型都无法获得结构分。带合法参数的范围外请求和非法订单号用于检验模型是否依赖参数完整度捷径。

## KL 调度和异常恢复

| 优化步开始时的 `global_step` | Beta |
| --- | ---: |
| 0–99 | 0.02 |
| 100–249 | 0.04 |
| 250–399 | 0.06 |
| 400–1000 | 0.08 |

**KL 散度突变。** 初期较小的 beta 给探索留出空间，后期逐段提高参考策略约束。回调同步更新 `trainer.args.beta` 和参与损失计算的 `trainer.beta`。`training_metrics.csv` 的 `beta_schedule` 事件行记录切换时的步数，训练行的 `beta_schedule_step` 标识该次更新在第几步开始。训练日志和 W&B 同时记录 beta。

KL 超过 0.08 写入警告日志，连续两个相邻优化步超过 0.15 时加载最近的 LoRA 和 AdamW 动量恢复点。恢复沿用当前全局步、学习率、cosine 调度位置与 KL 进度。恢复点在 step 0 和 KL 正常的验证周期落盘，相关事件写入 `kl_rollbacks.jsonl`。学习率预热独立执行 50 步。

## 训练参数和显存

| 参数 | 配置 |
| --- | --- |
| 基座 | `./Qwen2.5-3B-Instruct-Local` |
| 目标硬件 | 单张 NVIDIA GeForce RTX 4090 D 24 GB |
| 精度 | BF16 基座及训练混合精度，LoRA 可训练参数与 AdamW 浮点状态为 FP32 |
| LoRA rank / alpha / dropout | 16 / 16 / 0 |
| Batch / 梯度累积 | 8 / 2 |
| Group size / 生成批次 | 8 / 8 |
| 最大上下文 / 最大输出 | 2304 / 1536 token |
| 学习率 / 调度 / 预热 | 5e-6 / cosine / 50 步 |
| 总优化步 | 1000 |
| 训练采样 temperature / top-p | 0.3 / 0.9 |
| 周期验证和正式测试 | 贪婪解码，最大生成 1536 token |

**单卡 24 GB 显存。** 默认关闭 4-bit，使用 Unsloth 梯度检查点、LoRA 与 BF16 减少显存占用。参考策略在 PEFT 基座上禁用适配器，常规训练不启用 vLLM 或 Liger 快速路径。启动日志和 `training_config.json` 保存参数量、可训练量、比例、dtype 和 GPU。首次成功优化后核查 AdamW 状态并写入 `optimizer_precision.json`。`peak_vram.log` 记录 PyTorch 实际峰值分配和保留字节数。

TRL 0.29.1 原生配置提供 `log_unique_prompts` 和 `generation_batch_size`。原生版本无需 `max_prompt_length`，项目在启动前检查每条完整聊天模板输入都不超过 768 token，保留完整的 1536 token 生成预算。项目保留自定义标签列，显式绑定 tokenizer，并检查 Unsloth 补丁后损失实现是否动态读取 beta。依赖版本写入每次运行配置。[TRL 0.29.1 配置](https://github.com/huggingface/trl/blob/v0.29.1/trl/trainer/grpo_config.py) · [TRL 0.29.1 训练器](https://github.com/huggingface/trl/blob/v0.29.1/trl/trainer/grpo_trainer.py)

## 环境与命令

使用 Linux、Python 3.11 和 CUDA GPU。默认环境使用 CUDA 12.8 PyTorch wheel，安装前确保 NVIDIA 驱动支持该 CUDA 版本。环境固定 TorchAO 0.15.0，以保留 PEFT 0.18.1 在注入 LoRA 时导入的类型接口。BF16 路径无需 TorchAO 量化扩展。Unsloth 在 xFormers 二进制不可用时使用 PyTorch attention。把 Qwen2.5-3B-Instruct 权重、配置和 tokenizer 放入配置指定的本地目录。需要在线 W&B 时使用 `wandb login`，离线时运行 `WANDB_MODE=offline python train.py --train`。

```bash
conda env create -f environment-gpu.yml
conda activate active-agentic-r1

# 已有兼容的 PyTorch CUDA 环境也可使用
python -m pip install -r requirements.txt

python dataset.py --check
python dataset.py --output-dir results/data_snapshot
python train.py --dry_run
python train.py --train

python test.py
python test.py results/Agentic_R1_Lora_YYYYMMDD_HHMMSS
python plot_results.py --result_dir results/Agentic_R1_Lora_YYYYMMDD_HHMMSS --window 25 --dpi 300

python export.py best
python export.py final
python export.py results/Agentic_R1_Lora_YYYYMMDD_HHMMSS best

python -m pytest tests/ -v
```

`dry_run` 检查数据、批次和已安装依赖，在 tokenizer 可用时核查 Prompt 长度，在完整栈上检查补丁后的 TRL 接口。它无需模型权重。导出采用 PEFT 安全合并，校验 BF16 safetensors 文件后发布到对应结果目录。CPU 测试依赖 `pytest`，Arrow 集成测试还需 `datasets`。如单独准备了 Qwen tokenizer，可通过 `QWEN_TOKENIZER_TEST_PATH` 运行真实 tokenizer 测试。

## 可选的 SFT 阶段

在 GRPO 前可以用现有训练标签监督 `expected_output`。SFT 使用训练集的 1200 条样本，只计算助手答案的 token 损失。训练配置为 BF16、LoRA rank 16、有效批次 16、学习率 5e-5、cosine 调度和 4 步预热。

```bash
WANDB_MODE=offline python train_sft.py --smoke
WANDB_MODE=offline python train_sft.py --train

# 从上一轮 LoRA 权重继续训练一轮，重新初始化优化器和学习率调度器
WANDB_MODE=offline python train_sft.py --train --init-adapter results/Agentic_R1_SFT_YYYYMMDD_HHMMSS/checkpoints/final_model
```

单步验证使用恒定学习率，检查实际权重更新，并重载适配器做两条验证推理。正式 SFT 运行一轮后重新加载适配器，对独立的 150 条验证数据进行生成式评测。适配器、损失和评测报告保存在 `results/Agentic_R1_SFT_*`，单步产物保存在 `results/smoke/`。

## 正式评测与图表

单例通过要求格式、动作和结构同时正确。以 Ground Truth 分组统计 8 项通过率。

| 指标组 | 分母 |
| --- | ---: |
| `overall_pass_rate` | 150 |
| `execute_pass_rate`、`clarify_pass_rate`、`refuse_pass_rate` | 每组 50 |
| `clarify_easy_pass_rate`、`clarify_hard_pass_rate`、`refuse_easy_pass_rate`、`refuse_hard_pass_rate` | 每组 25 |

辅助指标包括格式准确率、动作准确率、澄清预测的结构精确率、范围外未预测执行比例、KB 路由准确率、参数精确率、混淆矩阵、平均 think token 数和端到端平均延迟。`test_results.json` 保存完整逐条记录和对比汇总，`test_metrics.csv` 保存指标、分组通过数、总数与百分点变化，`test_cases.csv` 保存样本、Ground Truth、输出、错误和耗时。重复评测保存到 `evaluation_*` 子目录，绘图时可用 `--test-results` 选择对应的新报告。

绘图从已有日志读取 reward、KL、reward 标准差、生成长度和 beta，输出独立曲线及 2×2 图。评测柱状图对比 Base 和 Final，总体图和难度图都标注百分比与百分点变化。找不到中文字体时使用英文图例和轴标签。单次正式评测每个 50 条类别的通过率以 2 个百分点变化，25 条子组以 4 个百分点变化。实验结果由真实日志和报告生成，本仓库当前没有归档的完整训练结果。

## 目录与产物

```text
config.py                    # 统一业务、Prompt、训练参数
dataset.py                   # 三份数据构造、诊断与归档
utils.py                     # 输出解析、判分与 checkpoint 工具
rewards.py                   # 五维奖励和复读监控
kl_schedule.py               # KL 阶段切换
train.py                     # 训练、验证、恢复、日志和 checkpoint
test.py                      # Base / Final / Best 正式评测
plot_results.py              # 实验图表
export.py                    # LoRA 合并导出
tests/                       # CPU 回归测试及可选 tokenizer 集成测试

results/Agentic_R1_Lora_YYYYMMDD_HHMMSS/
├── checkpoints/             # best_model、final_model、rollback_checkpoint
├── code_snapshot/
├── completions_samples/
├── train_cases.json、validation_cases.json、test_cases.json
├── dataset_stats.json、training_config.json
├── training_metrics.csv、training.log、eval_metrics.jsonl
├── optimizer_precision.json、peak_vram.log
├── kl_warnings.log、kl_rollbacks.jsonl
├── test_results.json、test_metrics.csv、test_cases.csv
└── plots/
```

## 当前局限性

数据来自受控中文模板。正式分割隔离请求文本，真实客服对话中的实体歧义、多轮追问和复杂多意图仍需要额外数据验证。项目评测结构化动作，实际退换货和开票仍由业务系统处理。RTX 4090 D 的 24 GB 峰值、长输出时的显存、完整训练稳定性及真实业务效果需要实机测量。
