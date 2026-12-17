from types import SimpleNamespace

import pytest

from kl_schedule import AdaptiveKLCallback, beta_for_step
from train import LocalMetricsCallback, validate_train_config
from config import GRPO_TRAINING_CONFIG


@pytest.mark.parametrize("step,beta", [
    (0, 0.02), (99, 0.02), (100, 0.04), (249, 0.04),
    (250, 0.06), (399, 0.06), (400, 0.08), (1000, 0.08),
])
def test_kl_schedule_changes_the_loss_coefficient(step, beta):
    trainer = SimpleNamespace(args=SimpleNamespace(beta=99), beta=99)
    control = object()
    callback = AdaptiveKLCallback(trainer)
    returned = callback.on_step_begin(trainer.args, SimpleNamespace(global_step=step), control)
    assert returned is control
    assert beta_for_step(step) == trainer.beta == trainer.args.beta == beta


def test_only_phase_changes_emit_events(tmp_path):
    trainer = SimpleNamespace(args=SimpleNamespace(beta=0.02), beta=0.02)
    metrics = LocalMetricsCallback(str(tmp_path / "training_metrics.csv"))
    events = []

    def on_change(step, beta):
        events.append((step, beta))
        metrics.write_row({"beta": beta, "global_step": step, "event": "beta_schedule"})

    callback = AdaptiveKLCallback(trainer, on_change)
    callback.on_train_begin(trainer.args, SimpleNamespace(global_step=0), None)
    for step in range(1001):
        callback.on_step_begin(trainer.args, SimpleNamespace(global_step=step), None)
    assert events == [(0, 0.02), (100, 0.04), (250, 0.06), (400, 0.08)]
    assert len((tmp_path / "training_metrics.csv").read_text().splitlines()) == 5


def test_batch_configuration_requires_complete_groups():
    validate_train_config(GRPO_TRAINING_CONFIG)
    with pytest.raises(ValueError):
        validate_train_config({**GRPO_TRAINING_CONFIG, "num_generations": 7})
