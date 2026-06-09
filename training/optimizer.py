from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import torch
from torch.optim import Optimizer

from training.config import OptimizerType, TrainConfig


class Lion(Optimizer):
    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                beta1, beta2 = group["betas"]

                update = exp_avg * beta1 + grad * (1 - beta1)
                p.add_(torch.sign(update), alpha=-group["lr"])

                if group["weight_decay"] > 0:
                    p.add_(p, alpha=-group["lr"] * group["weight_decay"])

                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)

        return loss


class Adafactor(Optimizer):
    def __init__(
        self,
        params: Iterable,
        lr: Optional[float] = None,
        eps: Tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        beta1: Optional[float] = None,
        weight_decay: float = 0.0,
        scale_parameter: bool = True,
        warmup_init: bool = False,
    ):
        defaults = dict(
            lr=lr,
            eps=eps,
            clip_threshold=clip_threshold,
            decay_rate=decay_rate,
            beta1=beta1,
            weight_decay=weight_decay,
            scale_parameter=scale_parameter,
            warmup_init=warmup_init,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _rms(tensor: torch.Tensor) -> float:
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    @staticmethod
    def _get_rho(param_group, step):
        decay_rate = param_group["decay_rate"]
        return min(1.0, (step + 1) ** decay_rate)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Adafactor does not support sparse gradients")

                state = self.state[p]
                shape = grad.shape
                factored = len(shape) >= 2

                if len(state) == 0:
                    state["step"] = 0
                    if factored:
                        state["v_row"] = torch.zeros(shape[:-1], dtype=torch.float32, device=p.device)
                        state["v_col"] = torch.zeros(shape[:-2] + shape[-1:], dtype=torch.float32, device=p.device)
                    else:
                        state["v"] = torch.zeros_like(grad, dtype=torch.float32)
                    if group["beta1"] is not None:
                        state["exp_avg"] = torch.zeros_like(grad)

                state["step"] += 1
                rho = self._get_rho(group, state["step"])

                if factored:
                    v_row = state["v_row"]
                    v_col = state["v_col"]
                    v_row.mul_(rho).add_(grad.pow(2).mean(dim=-1), alpha=1 - rho)
                    v_col.mul_(rho).add_(grad.pow(2).mean(dim=-2), alpha=1 - rho)
                    v = v_row.unsqueeze(-1) * v_col.unsqueeze(-2)
                    row_mean = v_row.mean(dim=-1, keepdim=True)
                    row_mean = torch.clamp(row_mean, min=group["eps"][0])
                    v = v / row_mean.unsqueeze(-1)
                else:
                    v = state["v"]
                    v.mul_(rho).add_(grad.pow(2), alpha=1 - rho)

                update = grad / (v.sqrt() + group["eps"][0])
                rms = self._rms(update)
                if rms > group["clip_threshold"]:
                    update.mul_(group["clip_threshold"] / rms)

                if group["scale_parameter"]:
                    update.mul_(max(1.0, self._rms(p)))

                if group["beta1"] is not None:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(group["beta1"]).add_(update, alpha=1 - group["beta1"])
                    update = exp_avg

                lr = group["lr"]
                if lr is None:
                    lr = max(group["eps"][1], 1.0 / (state["step"] ** 0.5))

                if group["weight_decay"] > 0:
                    p.add_(p, alpha=-group["weight_decay"] * lr)

                p.add_(update, alpha=-lr)

        return loss


def build_optimizer(model: torch.nn.Module, config: TrainConfig) -> Optimizer:
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in ["bias", "norm", "layernorm", "rmsnorm"]):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if config.optimizer == OptimizerType.ADAMW:
        return torch.optim.AdamW(
            param_groups,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
        )
    elif config.optimizer == OptimizerType.LION:
        return Lion(
            param_groups,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
        )
    elif config.optimizer == OptimizerType.ADAFACTOR:
        return Adafactor(
            param_groups,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            beta1=config.beta1,
        )
    elif config.optimizer == OptimizerType.SGD:
        return torch.optim.SGD(
            param_groups,
            lr=config.learning_rate,
            momentum=config.beta1,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")
