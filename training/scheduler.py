from __future__ import annotations

import math
from typing import Optional

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from training.config import SchedulerType, TrainConfig


def _cosine_schedule(step: int, warmup: int, max_steps: int, min_lr_ratio: float) -> float:
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _linear_schedule(step: int, warmup: int, max_steps: int, min_lr_ratio: float) -> float:
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)


def _constant_schedule(step: int, warmup: int, **_) -> float:
    if step < warmup:
        return step / max(1, warmup)
    return 1.0


def _wsd_schedule(step: int, warmup: int, max_steps: int, min_lr_ratio: float) -> float:
    stable_end = int(max_steps * 0.8)
    if step < warmup:
        return step / max(1, warmup)
    elif step < stable_end:
        return 1.0
    else:
        decay_progress = (step - stable_end) / max(1, max_steps - stable_end)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * decay_progress))


def _inverse_sqrt_schedule(step: int, warmup: int, **_) -> float:
    if step < warmup:
        return step / max(1, warmup)
    return math.sqrt(warmup / max(1, step))


def _one_cycle_schedule(step: int, warmup: int, max_steps: int, min_lr_ratio: float) -> float:
    peak_step = warmup
    if step <= peak_step:
        return min_lr_ratio + (1.0 - min_lr_ratio) * step / max(1, peak_step)
    else:
        progress = (step - peak_step) / max(1, max_steps - peak_step)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_scheduler(optimizer: Optimizer, config: TrainConfig) -> LambdaLR:
    min_lr_ratio = config.min_lr / config.learning_rate if config.learning_rate > 0 else 0.0

    schedule_map = {
        SchedulerType.COSINE: _cosine_schedule,
        SchedulerType.LINEAR: _linear_schedule,
        SchedulerType.CONSTANT: _constant_schedule,
        SchedulerType.WSD: _wsd_schedule,
        SchedulerType.INVERSE_SQRT: _inverse_sqrt_schedule,
        SchedulerType.ONE_CYCLE: _one_cycle_schedule,
    }

    schedule_fn = schedule_map.get(config.scheduler)
    if schedule_fn is None:
        raise ValueError(f"Unknown scheduler: {config.scheduler}")

    def lr_lambda(step: int) -> float:
        return schedule_fn(
            step=step,
            warmup=config.warmup_steps,
            max_steps=config.max_steps,
            min_lr_ratio=min_lr_ratio,
        )

    return LambdaLR(optimizer, lr_lambda)
