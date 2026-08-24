import os
import re
import json
import sys
import glob
import shutil
import logging
import subprocess
from uuid import uuid4
from config import (
    REGEX_CONFIG,
    KNOWLEDGE_BASE,
)

ERROR_STATS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "error_stats.json")
)
PARSE_ERRORS = {
    "json_error": 0,
    "regex_error": 0,
    "total_errors": 0,
    "rates": {},
}
_PARSE_ERRORS_DIRTY = False

# 解析错误统计与持久化辅助函数。
def dump_error_stats():
    """将累计解析错误批量覆盖写入固定 JSON 文件。"""
    global _PARSE_ERRORS_DIRTY
    total = PARSE_ERRORS["total_errors"]
    PARSE_ERRORS["rates"] = {
        "json_error": round(PARSE_ERRORS["json_error"] / total, 4) if total else 0.0,
        "regex_error": round(PARSE_ERRORS["regex_error"] / total, 4) if total else 0.0,
    }
    os.makedirs(os.path.dirname(ERROR_STATS_PATH), exist_ok=True)
    temp_path = ERROR_STATS_PATH + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(PARSE_ERRORS, file, ensure_ascii=False, indent=2)
    os.replace(temp_path, ERROR_STATS_PATH)
    _PARSE_ERRORS_DIRTY = False


def _record_parse_error(error_type):
    """静默累加指定错误；由评测周期或脚本结束统一 dump，避免高频磁盘写入。"""
    global _PARSE_ERRORS_DIRTY
    PARSE_ERRORS[error_type] += 1
    PARSE_ERRORS["total_errors"] += 1
    _PARSE_ERRORS_DIRTY = True


def flush_error_stats():
    """仅在统计发生变化时批量落盘，供训练与评测生命周期调用。"""
    if _PARSE_ERRORS_DIRTY:
        dump_error_stats()


def configure_error_stats_path(path, reset=True):
    """配置统计路径；切换路径或显式 reset 时开启新的统计周期。"""
    global ERROR_STATS_PATH, _PARSE_ERRORS_DIRTY
    new_path = os.path.abspath(path)
    path_changed = new_path != ERROR_STATS_PATH
    ERROR_STATS_PATH = new_path
    # 同一 Python 进程可能对同一目录连续评测，因此 reset=True 必须无条件
    # 清零；切换路径时也必须隔离，避免把旧目录的计数带入新目录。
    if path_changed or reset:
        PARSE_ERRORS.update({
            "json_error": 0,
            "regex_error": 0,
            "total_errors": 0,
            "rates": {},
        })
        _PARSE_ERRORS_DIRTY = False
        # 每个生命周期至少生成一份全零基线文件，证明统计管道已启用。
        dump_error_stats()
    return ERROR_STATS_PATH


# 统一模型输出格式，供所有三态解析器复用。
def _normalize_completion(completion):
    """将字符串、HF 消息列表或字符串列表统一转换为字符串。"""
    if isinstance(completion, list) and completion:
        last_item = completion[-1]
        if isinstance(last_item, dict):
            return str(last_item.get("content", ""))
        return str(last_item)
    return str(completion)


def check_output_format(completion):
    """检查非空 think 后是否恰好跟随一个统一的 tool_call 块。"""
    text = _normalize_completion(completion).strip()
    full_pattern = r"^<think>\s*\S[\s\S]*?</think>\s*<tool_call>[\s\S]*?</tool_call>$"
    return (
        text.count("<tool_call>") == 1
        and text.count("</tool_call>") == 1
        and re.fullmatch(full_pattern, text) is not None
    )


def _extract_tool_call_payload(completion, quiet=False, record_error=True):
    """从统一的 tool_call 外壳中解析 JSON 对象。"""
    completion = _normalize_completion(completion)
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", completion, re.DOTALL)
    if len(matches) != 1:
        if record_error:
            _record_parse_error("regex_error")
        if not quiet:
            print("解析失败：必须且只能包含一个 <tool_call> 块")
        return None
    try:
        data = json.loads(matches[0])
    except json.JSONDecodeError as error:
        if record_error:
            _record_parse_error("json_error")
        if not quiet:
            print(f"解析失败：JSONDecodeError - {error.msg}")
        return None
    if not isinstance(data, dict):
        if record_error:
            _record_parse_error("json_error")
        if not quiet:
            print("解析失败：JSON 内容不是对象")
        return None
    return data


# 提取 Execute 动作的 <tool_call> JSON。
def extract_tool_data(completion, quiet=False, record_error=True):
    """解析 Execute 动作；其他动作即使 JSON 合法也返回 None。"""
    data = _extract_tool_call_payload(completion, quiet=quiet, record_error=record_error)
    return data if data is not None and data.get("action") == "Execute" else None



# 从统一的 tool_call 外壳提取并校验 Clarify JSON。
def extract_clarification_data(completion, quiet=False, record_error=True):
    """提取 action=Ask Clarification 的 JSON 对象。"""
    data = _extract_tool_call_payload(completion, quiet=quiet, record_error=record_error)
    if data is None or data.get("action") != "Ask Clarification":
        return None
    required_fields = ("missing_slot", "question")
    if any(field not in data for field in required_fields):
        if record_error:
            _record_parse_error("json_error")
        if not quiet:
            print("解析失败：澄清 JSON 缺少 missing_slot 或 question 字段")
        return None

    return data


# 从统一的 tool_call 外壳提取并校验 Refuse JSON。
def extract_refuse_data(completion, quiet=False, record_error=True):
    """提取 action=Refuse 的 JSON 对象。"""
    data = _extract_tool_call_payload(completion, quiet=quiet, record_error=record_error)
    if data is None or data.get("action") != "Refuse":
        return None
    if "reason" not in data:
        if record_error:
            _record_parse_error("json_error")
        if not quiet:
            print("解析失败：拒绝 JSON 缺少 reason 字段")
        return None
    return data


# 将唯一动作标签规范化为内部小写动作类别。
def extract_action_type(completion):
    """根据统一 tool_call JSON 的 action 字段返回内部动作类别。"""
    data = _extract_tool_call_payload(completion, quiet=True, record_error=False)
    if data is None:
        return None
    return {
        "execute": "execute",
        "ask clarification": "clarify",
        "refuse": "refuse",
    }.get(str(data.get("action", "")).strip().lower())


# 根据用户 Query 生成知识库路由与三态动作 Ground Truth。
def expected_answer(user_query):
    """识别业务意图并返回期望动作、KB、缺失槽位及已提取槽位。"""
    query = str(user_query).strip()
    intent_keywords = {
        "KB001": ("退换货", "退货", "换货"),
        "KB002": ("开发票", "补开发票", "发票查询"),
        "KB003": ("物流延迟", "快递太慢", "催发货", "物流停滞"),
    }
    kb_id = next(
        (
            candidate_kb
            for candidate_kb, keywords in intent_keywords.items()
            if any(keyword in query for keyword in keywords)
        ),
        None,
    )
    if kb_id is None:
        return {
            "expected_action": "refuse",
            "expected_kb_id": None,
            "missing_slot": None,
            "slots": {},
        }

    slots = {}
    user_match = re.search(r"我叫\s*([^，,。！？\s]+)", query)
    if user_match:
        slots["user"] = user_match.group(1)

    order_match = re.search(r"订单号(?:是|为|：|:)?\s*([^，,。！？\s]+)", query)
    if order_match:
        order_id = order_match.group(1)
        if re.fullmatch(r"\d{10}", order_id):
            slots["order_id"] = order_id

    delay_match = re.search(r"(?:延迟时间是|已经延迟|延迟)\s*(\d+)\s*天?", query)
    if delay_match:
        slots["delay_days"] = delay_match.group(1)

    missing_slot = next(
        (slot for slot in KNOWLEDGE_BASE[kb_id]["required_slots"] if slot not in slots),
        None,
    )
    return {
        "expected_action": "clarify" if missing_slot else "execute",
        "expected_kb_id": kb_id,
        "missing_slot": missing_slot,
        "slots": slots,
    }










def levenshtein_ratio(s1, s2):
    """归一化编辑距离相似度：1.0 表示完全相同，0.0 表示完全不同。"""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    len1, len2 = len(s1), len(s2)
    prev = list(range(len2 + 1))
    curr = [0] * (len2 + 1)
    for i in range(1, len1 + 1):
        curr[0] = i
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # 删除
                curr[j - 1] + 1,   # 插入
                prev[j - 1] + cost # 替换
            )
        prev, curr = curr, prev
    return 1.0 - prev[len2] / max(len1, len2)



def find_latest_lora_result(results_base_dir="results"):
    """返回 results/ 下最新的 Agentic_R1_Lora_* 目录。"""
    if not os.path.isdir(results_base_dir):
        return None
    candidates = [
        d for d in os.listdir(results_base_dir)
        if d.startswith("Agentic_R1_Lora_") and os.path.isdir(os.path.join(results_base_dir, d))
    ]
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return os.path.join(results_base_dir, candidates[0])


def resolve_model_path(user_input, results_base_dir="results"):
    """将用户输入解析为模型路径：支持完整路径或 results/ 子目录名。"""
    if user_input is None:
        return None
    if os.path.isdir(user_input):
        return user_input
    inside_results = os.path.join(results_base_dir, user_input)
    if os.path.isdir(inside_results):
        return inside_results
    print(f"错误: 找不到模型目录 '{user_input}'（或 '{inside_results}'）")
    sys.exit(1)


def save_code_snapshot(output_dir, source_dir="."):
    """保存项目 .py 文件和 git commit hash 到训练输出目录。"""
    snapshot_dir = os.path.join(output_dir, "code_snapshot")
    os.makedirs(snapshot_dir, exist_ok=True)
    for py_file in glob.glob(os.path.join(source_dir, "*.py")):
        if os.path.isfile(py_file):
            shutil.copy2(py_file, snapshot_dir)
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=source_dir, timeout=5,
        )
        if result.returncode == 0:
            with open(os.path.join(snapshot_dir, "git_commit.txt"), "w") as f:
                f.write(result.stdout.strip() + "\n")
    except Exception:
        pass


class KLLogger:
    """KL 散度超标时写入本地日志文件，不在终端输出。"""

    def __init__(self, log_path: str, threshold: float = 0.08):
        self.log_path = log_path
        self.threshold = threshold
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._logger = logging.getLogger(f"kl_monitor_{id(self)}")
        self._logger.propagate = False
        self._logger.setLevel(logging.WARNING)
        if not self._logger.handlers:
            handler = logging.FileHandler(log_path)
            handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
            self._logger.addHandler(handler)

    def check(self, step: int, kl: float):
        if kl > self.threshold:
            self._logger.warning(
                "step=%s KL=%.4f > threshold=%.3f (policy may be drifting too far)",
                step, kl, self.threshold,
            )

    def close(self):
        """刷新并关闭 KL 日志句柄。"""
        for handler in list(self._logger.handlers):
            handler.flush()
            handler.close()
            self._logger.removeHandler(handler)


def get_checkpoint_dir(output_dir: str):
    return os.path.join(output_dir, "checkpoints")


def get_best_ckpt_path(output_dir: str):
    return os.path.join(get_checkpoint_dir(output_dir), "best_model")


def get_final_ckpt_path(output_dir: str):
    return os.path.join(get_checkpoint_dir(output_dir), "final_model")


def save_peft_checkpoint(trainer, path: str):
    """原子保存 LoRA 权重与 tokenizer；失败时保留或恢复旧 checkpoint。"""
    import io, contextlib
    target = os.path.abspath(path)
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    token = uuid4().hex
    temporary = f"{target}.tmp-{token}"
    backup = f"{target}.bak-{token}"
    os.makedirs(temporary, exist_ok=False)
    old_moved = False

    try:
        # 先完整写入同一文件系统的临时目录，避免写到一半破坏旧权重。
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.model.save_pretrained(temporary)
            trainer.processing_class.save_pretrained(temporary)
        if not any(os.scandir(temporary)):
            raise RuntimeError("checkpoint 临时目录为空，拒绝替换旧权重")

        if os.path.isdir(target):
            os.replace(target, backup)
            old_moved = True
        os.replace(temporary, target)
        if old_moved:
            shutil.rmtree(backup)
    except Exception:
        if os.path.isdir(temporary):
            shutil.rmtree(temporary, ignore_errors=True)
        if old_moved and not os.path.exists(target) and os.path.isdir(backup):
            os.replace(backup, target)
        raise



def extract_user_query(prompt):
    """从 prompt 中提取 User: 行的查询文本。"""
    if isinstance(prompt, list) and len(prompt) > 0 and isinstance(prompt[-1], dict):
        prompt = prompt[-1].get("content", "")
    prompt = str(prompt)
    user_line_match = re.search(REGEX_CONFIG["user_line_pattern"], prompt)
    if not user_line_match:
        return None
    return user_line_match.group(1).strip()




def iter_prompt_completion(prompts, completions, logger):
    """zip(prompts, completions)，长度不一致时告警，避免静默截断。"""
    prompt_len = len(prompts)
    completion_len = len(completions)
    if prompt_len != completion_len:
        logger.warning(
            "prompts/completions length mismatch: prompts=%s, completions=%s",
            prompt_len,
            completion_len,
        )
    return zip(prompts, completions)
