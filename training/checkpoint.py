from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch

log = logging.getLogger(__name__)


@dataclass
class CheckpointState:
    step: int = 0
    epoch: int = 0
    best_loss: float = float("inf")
    total_tokens: int = 0
    elapsed_seconds: float = 0.0
    config: Optional[Dict] = None


class CheckpointManager:
    def __init__(
        self,
        output_dir: str,
        max_checkpoints: int = 5,
        save_optimizer: bool = True,
        save_scheduler: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.max_checkpoints = max_checkpoints
        self.save_optimizer = save_optimizer
        self.save_scheduler = save_scheduler
        self._saved: list = []

    def save(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        state: CheckpointState,
        is_best: bool = False,
    ) -> str:
        step_dir = self.output_dir / f"checkpoint-{state.step}"
        step_dir.mkdir(parents=True, exist_ok=True)

        model_state = model.state_dict()
        torch.save(model_state, step_dir / "model.pt")

        if self.save_optimizer and optimizer is not None:
            torch.save(optimizer.state_dict(), step_dir / "optimizer.pt")

        if self.save_scheduler and scheduler is not None:
            torch.save(scheduler.state_dict(), step_dir / "scheduler.pt")

        meta = {
            "step": state.step,
            "epoch": state.epoch,
            "best_loss": state.best_loss,
            "total_tokens": state.total_tokens,
            "elapsed_seconds": state.elapsed_seconds,
            "config": state.config,
            "timestamp": time.time(),
        }
        (step_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

        self._saved.append(str(step_dir))

        if is_best:
            best_dir = self.output_dir / "best"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(step_dir, best_dir)
            log.info("Saved best checkpoint at step %d (loss=%.4f)", state.step, state.best_loss)

        latest_link = self.output_dir / "latest"
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(step_dir.name)

        while len(self._saved) > self.max_checkpoints:
            old = self._saved.pop(0)
            old_path = Path(old)
            if old_path.exists() and old_path != self.output_dir / "best":
                shutil.rmtree(old_path)
                log.info("Removed old checkpoint: %s", old)

        log.info("Saved checkpoint: %s", step_dir)
        return str(step_dir)

    def load(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        strict: bool = True,
    ) -> CheckpointState:
        ckpt = Path(checkpoint_path)

        model_path = ckpt / "model.pt"
        if model_path.exists():
            state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=strict)
            log.info("Loaded model from %s", model_path)

        if optimizer is not None and self.save_optimizer:
            opt_path = ckpt / "optimizer.pt"
            if opt_path.exists():
                optimizer.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
                log.info("Loaded optimizer state")

        if scheduler is not None and self.save_scheduler:
            sched_path = ckpt / "scheduler.pt"
            if sched_path.exists():
                scheduler.load_state_dict(torch.load(sched_path, map_location="cpu", weights_only=True))
                log.info("Loaded scheduler state")

        meta_path = ckpt / "metadata.json"
        state = CheckpointState()
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            state.step = meta.get("step", 0)
            state.epoch = meta.get("epoch", 0)
            state.best_loss = meta.get("best_loss", float("inf"))
            state.total_tokens = meta.get("total_tokens", 0)
            state.elapsed_seconds = meta.get("elapsed_seconds", 0.0)
            state.config = meta.get("config")
            log.info("Resuming from step %d (epoch %d, tokens %d)", state.step, state.epoch, state.total_tokens)

        return state

    def find_latest(self) -> Optional[str]:
        latest = self.output_dir / "latest"
        if latest.is_symlink():
            target = latest.resolve()
            if target.exists():
                return str(target)

        checkpoints = sorted(self.output_dir.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
        if checkpoints:
            return str(checkpoints[-1])
        return None

    def export_safetensors(
        self,
        checkpoint_path: str,
        output_path: str,
        model: torch.nn.Module,
    ) -> None:
        try:
            from safetensors.torch import save_file
        except ImportError:
            raise RuntimeError("Install safetensors: pip install safetensors")

        state = self.load(checkpoint_path, model)
        save_file(model.state_dict(), output_path)
        log.info("Exported to safetensors: %s", output_path)
