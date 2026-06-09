from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


@dataclass
class MemoryStats:
    allocated_gb: float = 0.0
    reserved_gb: float = 0.0
    max_allocated_gb: float = 0.0
    free_gb: float = 0.0
    total_gb: float = 0.0
    utilization: float = 0.0


def get_memory_stats(device: int = 0) -> MemoryStats:
    if not torch.cuda.is_available():
        return MemoryStats()

    allocated = torch.cuda.memory_allocated(device) / 1e9
    reserved = torch.cuda.memory_reserved(device) / 1e9
    max_alloc = torch.cuda.max_memory_allocated(device) / 1e9
    total = torch.cuda.get_device_properties(device).total_mem / 1e9
    free = total - allocated

    return MemoryStats(
        allocated_gb=round(allocated, 2),
        reserved_gb=round(reserved, 2),
        max_allocated_gb=round(max_alloc, 2),
        free_gb=round(free, 2),
        total_gb=round(total, 2),
        utilization=round(allocated / total * 100, 1) if total > 0 else 0,
    )


def estimate_memory(
    n_params: int,
    dtype: str = "bf16",
    optimizer: str = "adamw",
    gradient_checkpointing: bool = False,
    batch_size: int = 1,
    seq_len: int = 4096,
    n_layers: int = 1,
    hidden_dim: int = 1,
) -> Dict[str, float]:
    bytes_per_param = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "int4": 0.5}
    bpp = bytes_per_param.get(dtype, 2)

    model_gb = n_params * bpp / 1e9
    grad_gb = n_params * 4 / 1e9

    opt_states = {"adamw": 2, "lion": 1, "adafactor": 1, "sgd": 1}
    n_opt_states = opt_states.get(optimizer, 2)
    optimizer_gb = n_params * 4 * n_opt_states / 1e9

    act_per_layer = batch_size * seq_len * hidden_dim * 4 / 1e9
    if gradient_checkpointing:
        activation_gb = act_per_layer * math.sqrt(n_layers)
    else:
        activation_gb = act_per_layer * n_layers

    total_gb = model_gb + grad_gb + optimizer_gb + activation_gb
    overhead_gb = total_gb * 0.1

    return {
        "model_gb": round(model_gb, 2),
        "gradients_gb": round(grad_gb, 2),
        "optimizer_gb": round(optimizer_gb, 2),
        "activations_gb": round(activation_gb, 2),
        "overhead_gb": round(overhead_gb, 2),
        "total_gb": round(total_gb + overhead_gb, 2),
        "dtype": dtype,
        "gradient_checkpointing": gradient_checkpointing,
    }


def enable_gradient_checkpointing(model: nn.Module, policy: str = "every_layer") -> None:
    if policy == "every_layer":
        for module in model.modules():
            if hasattr(module, "gradient_checkpointing"):
                module.gradient_checkpointing = True
    elif policy == "every_other":
        checkpointable = [m for m in model.modules() if hasattr(m, "gradient_checkpointing")]
        for i, module in enumerate(checkpointable):
            module.gradient_checkpointing = (i % 2 == 0)

    log.info("Gradient checkpointing enabled: policy=%s", policy)


class MemoryTracker:
    def __init__(self, device: int = 0, log_interval: int = 100):
        self.device = device
        self.log_interval = log_interval
        self._step = 0
        self._history: List[MemoryStats] = []
        self._peak_allocated = 0.0

    def step(self) -> Optional[MemoryStats]:
        self._step += 1
        if self._step % self.log_interval != 0:
            return None

        stats = get_memory_stats(self.device)
        self._history.append(stats)

        if stats.allocated_gb > self._peak_allocated:
            self._peak_allocated = stats.allocated_gb

        log.info(
            "Memory: %.2f/%.2f GB (%.1f%%) peak=%.2f GB",
            stats.allocated_gb, stats.total_gb, stats.utilization, self._peak_allocated,
        )

        return stats

    @property
    def peak(self) -> float:
        return self._peak_allocated

    def reset_peak(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        self._peak_allocated = 0.0


class ActivationCheckpointWrapper(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        if self.training:
            return torch.utils.checkpoint.checkpoint(
                self.module, *args, use_reentrant=False, **kwargs
            )
        return self.module(*args, **kwargs)


def wrap_with_activation_checkpointing(
    model: nn.Module,
    target_cls: type,
) -> nn.Module:
    for name, child in model.named_children():
        if isinstance(child, target_cls):
            setattr(model, name, ActivationCheckpointWrapper(child))
        else:
            wrap_with_activation_checkpointing(child, target_cls)
    return model


def smart_memory_cleanup(aggressive: bool = False) -> None:
    if not torch.cuda.is_available():
        return

    torch.cuda.empty_cache()

    if aggressive:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
