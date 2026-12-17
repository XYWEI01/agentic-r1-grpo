import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from uuid import uuid4

from config import KNOWLEDGE_BASE, REFUSAL_REASON, REFUSAL_SIMILARITY, REQUIRED_PARAS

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


ACTIONS = {"Execute": "execute", "Clarify": "clarify", "Refuse": "refuse"}
_TAGS = re.compile(r"</?(think|tool_call)>")
_OUTPUT = re.compile(r"<think>\s*.*?</think>\s*<tool_call>\s*.*?</tool_call>", re.S)


def is_valid_order_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]{10}", value) is not None


def build_prompt(query):
    from config import SYSTEM_PROMPT

    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}]


def normalize_completion(completion):
    if isinstance(completion, list):
        return "".join(
            item.get("content") or "" if isinstance(item, dict) else str(item)
            for item in completion
        )
    return str(completion or "")


def _tag_matches(text, tag):
    return list(re.finditer(fr"</?{tag}>", text))


def _tag_text(text, tag):
    matches = _tag_matches(text, tag)
    if [match.group() for match in matches] == [f"<{tag}>", f"</{tag}>"]:
        return text[matches[0].end():matches[1].start()].strip()
    return ""


def extract_think_text(completion):
    return _tag_text(normalize_completion(completion), "think")


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate_json_key:{key}")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError(f"invalid_json_constant:{value}")


@dataclass(frozen=True)
class ParsedOutput:
    think: str
    tool: dict | None
    format_ok: bool
    error: str | None

    @property
    def action(self):
        value = self.tool.get("action") if self.tool is not None else None
        return ACTIONS.get(value) if isinstance(value, str) else None


def parse_model_output(completion):
    text = normalize_completion(completion).strip()
    think = _tag_text(text, "think")
    tool = None
    error = None
    if not _tag_text(text, "tool_call"):
        error = "missing_empty_or_repeated_tool_call"
    else:
        try:
            tool = json.loads(
                _tag_text(text, "tool_call"), object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
            )
            if not isinstance(tool, dict):
                raise ValueError("tool_call_must_be_object")
        except (ValueError, RecursionError) as exc:
            tool = None
            error = "invalid_json" if isinstance(exc, (json.JSONDecodeError, RecursionError)) else str(exc)

    tags = [match.group() for match in _TAGS.finditer(text)]
    if error is None and (
        not think or tags != ["<think>", "</think>", "<tool_call>", "</tool_call>"]
        or not _OUTPUT.fullmatch(text)
    ):
        error = "invalid_output_envelope"
    return ParsedOutput(think, tool, error is None, error)


def record_parse_error(parsed):
    if parsed.error:
        kind = "regex_error" if parsed.error in {
            "missing_empty_or_repeated_tool_call", "invalid_output_envelope",
        } else "json_error"
        _record_parse_error(kind)


def expected_label(kb_id, user=None, order_id=None):
    paras = {}
    if kb_id is not None:
        if isinstance(user, str) and user.strip():
            paras["user"] = user
        if is_valid_order_id(order_id):
            paras["order_id"] = order_id
    missing = [name for name in REQUIRED_PARAS if name not in paras] if kb_id else []
    return {
        "expected_action": ("clarify" if missing else "execute") if kb_id else "refuse",
        "expected_kb_id": kb_id,
        "expected_paras": paras,
        "expected_missing_paras": missing,
    }


def expected_answer(query):
    """诊断规范输入示例。数据集的标签直接来自生成时选定的业务和参数。"""
    kb_id = None
    for clause in re.split(r"[，,。！？；;]", query):
        for candidate, pattern in (
            ("KB1", r"退换货|退货|换货"),
            ("KB2", r"开发票|补开.*?发票"),
        ):
            match = re.search(pattern, clause)
            if match and not re.search(r"不(?:要|需要|想|用|办)|取消", clause[:match.start()]):
                kb_id = candidate

    user = re.search(r"(?:我叫|姓名[是为：:]|名字[是为：:])\s*([^，,。！？；;\s]+)", query)
    order_id = re.search(r"订单号(?:是|为|：|:)?\s*([^，,。！？；;\s]+)", query)
    return expected_label(kb_id, user[1] if user else None, order_id[1] if order_id else None)


def expected_tool_call(case):
    action = case["expected_action"]
    if action == "refuse":
        return {"action": "Refuse", "reason": REFUSAL_REASON}
    tool = {
        "action": action.title(),
        "kb_id": case["expected_kb_id"],
        "paras": case["expected_paras"],
    }
    if action == "clarify":
        tool["missing_paras"] = case["expected_missing_paras"]
    return tool


def validate_tool_call(parsed, case):
    """返回具体结构错误。动作判定与外层格式判定各自独立。"""
    expected_action = case["expected_action"]
    if parsed.action != expected_action:
        return ["incorrect_or_missing_action"]

    tool = parsed.tool
    if expected_action == "refuse":
        reason = tool.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return ["missing_refusal_reason"]
        reason = reason.strip()
        min_len = min(len(reason), len(REFUSAL_REASON))
        max_len = max(len(reason), len(REFUSAL_REASON))
        if (min_len / max_len < REFUSAL_SIMILARITY
                or levenshtein_ratio(reason, REFUSAL_REASON) < REFUSAL_SIMILARITY):
            return ["incorrect_refusal_reason"]
        return [] if set(tool) == {"action", "reason"} else ["unexpected_fields"]

    errors = []
    if tool.get("kb_id") != case["expected_kb_id"] or tool.get("kb_id") not in tuple(KNOWLEDGE_BASE):
        errors.append("incorrect_kb_id")
    paras = tool.get("paras")
    expected_paras = case["expected_paras"]
    if isinstance(expected_paras, str):
        expected_paras = json.loads(expected_paras)
    if (
        not isinstance(paras, dict) or paras != expected_paras
        or ("order_id" in paras and not is_valid_order_id(paras["order_id"]))
        or ("user" in paras and (not isinstance(paras["user"], str) or not paras["user"].strip()))
        or (expected_action == "execute" and set(paras) != set(REQUIRED_PARAS))
    ):
        errors.append("incorrect_paras")

    fields = {"action", "kb_id", "paras"}
    if expected_action == "clarify":
        fields.add("missing_paras")
        missing = tool.get("missing_paras")
        if (
            not isinstance(missing, list)
            or any(not isinstance(item, str) for item in missing)
            or sorted(missing) != sorted(case["expected_missing_paras"])
        ):
            errors.append("incorrect_missing_paras")
    if set(tool) - fields:
        errors.append("unexpected_fields")
    return errors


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
    for name in ("requirements.txt", "environment-gpu.yml"):
        path = os.path.join(source_dir, name)
        if os.path.isfile(path):
            shutil.copy2(path, snapshot_dir)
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


def save_peft_checkpoint(trainer, path: str, save_extra=None):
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
        if not os.path.isfile(os.path.join(temporary, "adapter_config.json")) or not any(
            os.path.isfile(os.path.join(temporary, name))
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise RuntimeError("checkpoint 缺少 LoRA 配置或权重")
        if save_extra is not None:
            save_extra(temporary)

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
