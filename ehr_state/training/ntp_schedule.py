"""Cosine learning rate indexed by consumed NTP targets, not batch count."""

from ehr_state.training.joint import cosine_learning_rate


class TargetCosineScheduler:
    """DeepSpeed scheduler with checkpointed, globally counted target progress."""

    def __init__(self, optimizer, *, total_targets: int, training: dict) -> None:
        self.optimizer = optimizer
        self.settings = dict(
            total_targets=total_targets,
            warmup_targets=int(total_targets * training["learning_rate_warmup_fraction"]),
            learning_rate=training["learning_rate"],
            minimum_learning_rate=training["minimum_learning_rate"],
        )
        self.targets = 0
        self.step()

    def step(self) -> None:
        """Apply the next update's LR after the trainer advances global targets."""
        rate = cosine_learning_rate(
            self.targets + 1,
            self.settings["total_targets"],
            self.settings["learning_rate"],
            warmup_steps=self.settings["warmup_targets"],
            minimum_learning_rate=self.settings["minimum_learning_rate"],
        )
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def get_last_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return dict(settings=self.settings, targets=self.targets)

    def load_state_dict(self, state: dict) -> None:
        if state["settings"] != self.settings:
            raise ValueError("Target-progress LR schedule differs from checkpoint")
        self.targets = int(state["targets"])
        self.step()
