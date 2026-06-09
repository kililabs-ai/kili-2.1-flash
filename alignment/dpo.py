from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from training.config import Precision
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.checkpoint import CheckpointManager, CheckpointState

log = logging.getLogger(__name__)


@dataclass
class DPOConfig:
    beta: float = 0.1
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"
    reference_free: bool = False
    learning_rate: float = 5e-7
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_steps: int = 10000
    warmup_steps: int = 100
    max_seq_len: int = 2048
    output_dir: str = "./dpo_checkpoints"
    log_steps: int = 10
    save_steps: int = 1000
    eval_steps: int = 500
    precision: Precision = Precision.BF16
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0


def _get_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    logits = model(input_ids, start_pos=0)

    if logits.dim() == 2:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        token_logprobs = log_probs.gather(-1, labels[:, -1:]).squeeze(-1)
    else:
        log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
        token_logprobs = log_probs.gather(-1, labels[:, 1:].unsqueeze(-1)).squeeze(-1)

    mask = (labels[:, 1:] != -100).float() if labels.size(1) > 1 else torch.ones_like(token_logprobs)
    return (token_logprobs * mask).sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps)
    logits = chosen_rewards - rejected_rewards

    if loss_type == "sigmoid":
        loss = -F.logsigmoid(logits) * (1 - label_smoothing) - F.logsigmoid(-logits) * label_smoothing
    elif loss_type == "hinge":
        loss = torch.relu(1 - logits)
    elif loss_type == "ipo":
        loss = (logits - 1 / (2 * beta)) ** 2
    else:
        loss = -F.logsigmoid(logits)

    return loss.mean(), chosen_rewards.mean(), rejected_rewards.mean()


class DPOTrainer:
    def __init__(
        self,
        model: nn.Module,
        ref_model: Optional[nn.Module],
        config: DPOConfig,
        train_dataloader: Any,
        eval_dataloader: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
    ):
        self.model = model
        self.ref_model = ref_model
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.tokenizer = tokenizer
        self.rank = int(os.getenv("RANK", "0"))
        self.is_main = self.rank == 0

    def train(self) -> None:
        config = self.config
        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model.to(device)
        self.model.train()

        if self.ref_model is not None:
            self.ref_model.to(device)
            self.ref_model.eval()

        from training.config import TrainConfig, OptimizerType, SchedulerType
        opt_config = TrainConfig(
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            max_steps=config.max_steps,
            warmup_steps=config.warmup_steps,
        )
        optimizer = build_optimizer(self.model, opt_config)
        scheduler = build_scheduler(optimizer, opt_config)

        ckpt_manager = CheckpointManager(config.output_dir)
        step = 0
        start_time = time.perf_counter()

        while step < config.max_steps:
            for batch in self.train_dataloader:
                if step >= config.max_steps:
                    break

                chosen_ids = batch["chosen_ids"].to(device)
                rejected_ids = batch["rejected_ids"].to(device)
                chosen_labels = batch.get("chosen_labels", chosen_ids).to(device)
                rejected_labels = batch.get("rejected_labels", rejected_ids).to(device)

                policy_chosen_logps = _get_logprobs(self.model, chosen_ids, chosen_labels)
                policy_rejected_logps = _get_logprobs(self.model, rejected_ids, rejected_labels)

                if self.ref_model is not None:
                    with torch.no_grad():
                        ref_chosen_logps = _get_logprobs(self.ref_model, chosen_ids, chosen_labels)
                        ref_rejected_logps = _get_logprobs(self.ref_model, rejected_ids, rejected_labels)
                else:
                    ref_chosen_logps = torch.zeros_like(policy_chosen_logps)
                    ref_rejected_logps = torch.zeros_like(policy_rejected_logps)

                loss, chosen_reward, rejected_reward = dpo_loss(
                    policy_chosen_logps,
                    policy_rejected_logps,
                    ref_chosen_logps,
                    ref_rejected_logps,
                    beta=config.beta,
                    label_smoothing=config.label_smoothing,
                    loss_type=config.loss_type,
                )

                loss = loss / config.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % config.gradient_accumulation_steps == 0:
                    if config.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                step += 1

                if step % config.log_steps == 0 and self.is_main:
                    margin = (chosen_reward - rejected_reward).item()
                    log.info(
                        "DPO step=%d loss=%.4f chosen=%.3f rejected=%.3f margin=%.3f",
                        step, loss.item() * config.gradient_accumulation_steps,
                        chosen_reward.item(), rejected_reward.item(), margin,
                    )

                if step % config.save_steps == 0 and self.is_main:
                    state = CheckpointState(step=step)
                    ckpt_manager.save(self.model, optimizer, scheduler, state)

        if self.is_main:
            elapsed = time.perf_counter() - start_time
            log.info("DPO training complete: %d steps in %.1fs", step, elapsed)
            state = CheckpointState(step=step, elapsed_seconds=elapsed)
            ckpt_manager.save(self.model, optimizer, scheduler, state, is_best=True)
