"""Learning rates indexed by consumed NTP targets, not batch count."""

from ehr_state.training._runtime.joint import cosine_learning_rate


def warmup_constant_decay_rate(target: int, total: int, *, warmup: int, decay: int,
                              peak: float, minimum: float) -> float:
    """Linear warmup, constant plateau, then linear decay over the final targets."""
    if total < 1 or warmup < 0 or decay < 1 or warmup + decay > total:
        raise ValueError("Invalid warmup/constant/decay target budget")
    if not 0 <= minimum <= peak or peak <= 0:
        raise ValueError("Expected 0 <= minimum <= peak and peak > 0")
    target = min(max(target, 0), total)
    if warmup and target <= warmup:
        return peak * target / warmup
    progress = max(0, target - (total - decay)) / decay
    return peak + (minimum - peak) * progress


class TargetCosineScheduler:
    """Target-progress scheduler; retains its public name for old checkpoints."""

    def __init__(self, optimizer, *, total_targets: int, training: dict) -> None:
        self.optimizer = optimizer
        self.settings = dict(
            total_targets=total_targets,
            warmup_targets=int(total_targets * training["learning_rate_warmup_fraction"]),
            learning_rate=training["learning_rate"],
            minimum_learning_rate=training["minimum_learning_rate"],
        )
        if training["learning_rate_schedule"] == "warmup_constant_decay":
            self.settings.update(
                schedule="warmup_constant_decay",
                decay_targets=max(1, int(total_targets * training["learning_rate_decay_fraction"])),
            )
        self.targets = 0
        self.step()

    def step(self) -> None:
        """Apply the next update's LR after the trainer advances global targets."""
        if self.settings.get("schedule") == "warmup_constant_decay":
            rate = warmup_constant_decay_rate(
                self.targets + 1, self.settings["total_targets"],
                warmup=self.settings["warmup_targets"], decay=self.settings["decay_targets"],
                peak=self.settings["learning_rate"], minimum=self.settings["minimum_learning_rate"],
            )
        else:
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


def finite_batch_due(completed_steps: int, total_steps: int, batches: int) -> bool:
    """Distribute a finite auxiliary pass across the primary optimizer steps."""
    if not 0 <= completed_steps < total_steps or batches <= 0:
        raise ValueError("Invalid finite auxiliary schedule")
    batches = min(batches, total_steps)
    return ((completed_steps + 1) * batches // total_steps
            > completed_steps * batches // total_steps)
