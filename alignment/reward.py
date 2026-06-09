from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.checkpoint import CheckpointManager, CheckpointState

log = logging.getLogger(__name__)


@dataclass
class RewardConfig:
    hidden_dim: int = 4096
    dropout: float = 0.1
    learning_rate: float = 1e-5
    batch_size: int = 8
    max_steps: int = 5000
    warmup_steps: int = 200
    max_seq_len: int = 2048
    output_dir: str = "./reward_checkpoints"
    log_steps: int = 10
    save_steps: int = 500
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    margin: float = 0.0


class RewardHead(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.dropout(torch.tanh(self.dense(hidden_states)))
        return self.score(x).squeeze(-1)


class RewardModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.reward_head = RewardHead(hidden_dim, dropout)

        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, n_layers: int = -1) -> None:
        all_params = list(self.backbone.parameters())
        if n_layers < 0:
            for p in all_params:
                p.requires_grad = True
        else:
            total = len(all_params)
            for i, p in enumerate(all_params):
                if i >= total - n_layers:
                    p.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.set_grad_enabled(any(p.requires_grad for p in self.backbone.parameters())):
            hidden = self.backbone(input_ids, start_pos=0)

        if hidden.dim() == 2:
            pooled = hidden
        elif hidden.dim() == 3:
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                pooled = hidden[:, -1]
        else:
            pooled = hidden.view(hidden.size(0), -1)[:, :self.reward_head.dense.in_features]

        return self.reward_head(pooled)

    def get_rewards(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            rewards = self.forward(input_ids, attention_mask)
        return rewards


def reward_loss(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
    margin: float = 0.0,
) -> Tuple[torch.Tensor, float]:
    logits = chosen_rewards - rejected_rewards - margin
    loss = -F.logsigmoid(logits).mean()
    accuracy = (logits > 0).float().mean().item()
    return loss, accuracy


class RewardTrainer:
    def __init__(
        self,
        model: RewardModel,
        config: RewardConfig,
        train_dataloader: Any,
        eval_dataloader: Optional[Any] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.rank = int(os.getenv("RANK", "0"))
        self.is_main = self.rank == 0

    def train(self) -> None:
        config = self.config
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.model.train()

        from training.config import TrainConfig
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
                chosen_mask = batch.get("chosen_mask")
                rejected_mask = batch.get("rejected_mask")

                if chosen_mask is not None:
                    chosen_mask = chosen_mask.to(device)
                if rejected_mask is not None:
                    rejected_mask = rejected_mask.to(device)

                chosen_rewards = self.model(chosen_ids, chosen_mask)
                rejected_rewards = self.model(rejected_ids, rejected_mask)

                loss, accuracy = reward_loss(chosen_rewards, rejected_rewards, margin=config.margin)

                loss.backward()

                if config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                step += 1

                if step % config.log_steps == 0 and self.is_main:
                    log.info(
                        "Reward step=%d loss=%.4f accuracy=%.3f chosen=%.3f rejected=%.3f",
                        step, loss.item(), accuracy,
                        chosen_rewards.mean().item(), rejected_rewards.mean().item(),
                    )

                if step % config.save_steps == 0 and self.is_main:
                    state = CheckpointState(step=step)
                    ckpt_manager.save(self.model, optimizer, scheduler, state)

        if self.is_main:
            elapsed = time.perf_counter() - start_time
            log.info("Reward training complete: %d steps in %.1fs", step, elapsed)
            state = CheckpointState(step=step, elapsed_seconds=elapsed)
            ckpt_manager.save(self.model, optimizer, scheduler, state, is_best=True)
