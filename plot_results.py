import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path


TRAIN_METRICS = {
    "reward": "Reward",
    "kl": "KL divergence",
    "reward_std": "Reward standard deviation",
    "completions/mean_length": "Mean completion length (tokens)",
}
PASS_GROUPS = (
    (
        "pass_rates",
        ("overall", "execute", "clarify", "refuse"),
        ("总体通过率", "Execute 通过率", "Clarify 通过率", "Refuse 通过率"),
        ("Overall", "Execute", "Clarify", "Refuse"),
    ),
    (
        "difficulty_pass_rates",
        ("clarify_easy", "clarify_hard", "refuse_easy", "refuse_hard"),
        ("Clarify 简单", "Clarify 困难", "Refuse 简单", "Refuse 困难"),
        ("Clarify easy", "Clarify hard", "Refuse easy", "Refuse hard"),
    ),
)


def read_training_series(path):
    series = {key: {} for key in (*TRAIN_METRICS, "beta")}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            step = row.get("global_step") or row.get("step")
            if not step:
                continue
            for metric in series:
                raw = row.get(f"train/{metric}") or row.get(metric)
                if not raw:
                    continue
                value = float(raw)
                if not math.isfinite(value):
                    continue
                if metric == "beta" and row.get("event") == "training":
                    continue
                series[metric][int(step)] = value
    return {metric: sorted(values.items()) for metric, values in series.items()}


def rolling_mean(values, window):
    recent = deque()
    total = 0.0
    smoothed = []
    for value in values:
        recent.append(value)
        total += value
        if len(recent) > window:
            total -= recent.popleft()
        smoothed.append(total / len(recent))
    return smoothed


def _save(plt, figure, directory, name, dpi):
    figure.savefig(directory / f"{name}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _line(ax, observations, name, window):
    steps, values = zip(*observations)
    ax.plot(steps, values, color="#99bce0", alpha=0.75, label="Raw", linewidth=1)
    ax.plot(steps, rolling_mean(values, window), color="#164c86", label=f"Rolling mean ({window})", linewidth=2)
    ax.set_title(name)
    ax.set_xlabel("global_step")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)


def plot_training(plt, series, directory, window, dpi):
    if not any(series[metric] for metric in TRAIN_METRICS):
        raise ValueError("CSV 中没有可绘制的训练指标")
    combined, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, TRAIN_METRICS.items(), strict=True):
        if not series[metric]:
            print(f"训练日志没有 {metric} 数据")
            ax.set_visible(False)
            continue
        figure, single = plt.subplots(figsize=(8, 4), layout="constrained")
        for target in (single, ax):
            _line(target, series[metric], title, window)
        _save(plt, figure, directory, f"train_{metric.replace('/', '_')}", dpi)
    _save(plt, combined, directory, "training_overview", dpi)

    if series["beta"]:
        figure, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
        steps, values = map(list, zip(*series["beta"]))
        end = max((points[-1][0] for points in series.values() if points), default=steps[-1])
        if end > steps[-1]:
            steps.append(end)
            values.append(values[-1])
        ax.step(steps, values, where="post", color="#164c86", linewidth=2)
        ax.set(xlabel="global_step", ylabel="Beta", title="KL beta schedule")
        ax.grid(alpha=0.2)
        _save(plt, figure, directory, "train_beta", dpi)


def _chinese_font():
    from matplotlib import font_manager

    names = {entry.name for entry in font_manager.fontManager.ttflist}
    return next(
        (name for name in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "PingFang SC",
                           "SimHei", "WenQuanYi Zen Hei", "Arial Unicode MS") if name in names),
        None,
    )


def plot_comparison(plt, report, directory, dpi):
    base = report["base"]["summary_metrics"]
    final = report["finetuned_variants"]["finetuned_final"]["report"]["summary_metrics"]
    keys = [f"{group}_pass_rate" for _, groups, _, _ in PASS_GROUPS for group in groups]
    missing = [key for key in keys if key not in base or key not in final]
    if missing:
        raise ValueError(f"报告缺少真实通过率字段：{', '.join(missing)}")
    font = _chinese_font()

    for filename, groups, chinese, english in PASS_GROUPS:
        base_values = [100 * base[f"{group}_pass_rate"] for group in groups]
        final_values = [100 * final[f"{group}_pass_rate"] for group in groups]
        indices = range(len(groups))
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        width = 0.34
        left = ax.bar([x - width / 2 for x in indices], base_values, width, label="Qwen2.5-3B-Instruct", color="#a1a5aa")
        right = ax.bar([x + width / 2 for x in indices], final_values, width, label="GRPO Final", color="#2563a4")
        for bars in (left, right):
            ax.bar_label(bars, fmt="%.1f%%", padding=3)
        for x, before, after in zip(indices, base_values, final_values, strict=True):
            ax.text(x, max(before, after) + 9, f"{after - before:+.1f} pp",
                    ha="center", color="#ad2828", weight="bold")
        ax.set_xticks(list(indices), chinese if font else english, fontfamily=font)
        ax.set_ylabel("通过率（%）" if font else "Pass rate (%)", fontfamily=font)
        ax.set_ylim(0, 115)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.11), frameon=False, ncols=2)
        _save(plt, fig, directory, filename, dpi)


def main():
    parser = argparse.ArgumentParser(description="从训练 CSV 和真实评测 JSON 绘图")
    parser.add_argument("--result_dir", "--result-dir", type=Path, required=True)
    parser.add_argument("--test-results", type=Path, help="指定评测报告，例如重跑生成的 evaluation_* 目录")
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if args.window < 1 or args.dpi < 1:
        parser.error("window 和 dpi 必须是正整数")
    training = args.result_dir / "training_metrics.csv"
    evaluation = args.test_results or args.result_dir / "test_results.json"
    if args.test_results and not evaluation.is_file():
        parser.error(f"找不到评测报告：{evaluation}")
    if not (training.is_file() or evaluation.is_file()):
        parser.error("找不到 training_metrics.csv 或 test_results.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = args.result_dir / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    errors = []
    if training.is_file():
        try:
            plot_training(plt, read_training_series(training), directory, args.window, args.dpi)
        except (ValueError, KeyError) as exc:
            errors.append(f"{training}：{exc}")
    if evaluation.is_file():
        try:
            plot_comparison(plt, json.loads(evaluation.read_text(encoding="utf-8-sig")), directory, args.dpi)
        except (ValueError, KeyError) as exc:
            errors.append(f"{evaluation}：{exc}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(f"图表已保存到 {directory}")


if __name__ == "__main__":
    main()
