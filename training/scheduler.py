"""Learning rate scheduler: cosine decay with linear warmup.

Used by the training loop to decay the learning rate from `lr` to `min_lr`
over `max_steps` steps, with a linear warmup over the first `warmup_steps`.
"""

from __future__ import annotations

import math

from torch.optim import Optimizer


class CosineWarmupScheduler:
    """Cosine learning rate decay with linear warmup.

    lr(step) = lr * (step / warmup_steps)                     for step < warmup_steps
    lr(step) = min_lr + 0.5 * (lr - min_lr) * (1 + cos(pi * progress))
                                                               for warmup_steps <= step <= max_steps
                                                               where progress = (step - warmup_steps) / (max_steps - warmup_steps)
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        max_steps: int,
        lr: float,
        min_lr: float,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = max(0, warmup_steps)
        self.max_steps = max(1, max_steps)
        self.lr = float(lr)
        self.min_lr = float(min_lr)

    def get_lr(self, step: int) -> float:
        """Return the learning rate for the given step (0-indexed)."""
        if step < self.warmup_steps:
            if self.warmup_steps > 0:
                return self.lr * (step / self.warmup_steps)
            return self.lr
        if step >= self.max_steps:
            return self.min_lr
        progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        return self.min_lr + 0.5 * (self.lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

    def step(self, step: int) -> None:
        """Set the optimizer learning rate for the given step."""
        lr = self.get_lr(step)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
