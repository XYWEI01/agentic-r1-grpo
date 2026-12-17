from config import KL_SCHEDULE


def beta_for_step(step):
    return next(beta for start, beta in reversed(KL_SCHEDULE) if step >= start)


class AdaptiveKLCallback:
    """调度优化步开始时真正参与损失计算的 KL 系数。"""

    def __init__(self, trainer, on_change=None):
        self.trainer = trainer
        self.on_change = on_change
        self.current_step = None
        self._previous_beta = None

    def on_step_begin(self, args, state, control, **kwargs):
        beta = beta_for_step(state.global_step)
        self.trainer.args.beta = beta
        self.trainer.beta = beta
        self.current_step = state.global_step
        if beta != self._previous_beta:
            self._previous_beta = beta
            if self.on_change:
                self.on_change(state.global_step, beta)
        return control

    on_train_begin = on_step_begin
