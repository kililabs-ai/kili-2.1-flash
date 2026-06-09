from __future__ import annotations

import json
import logging
import math
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from training.config import TrainConfig, Precision, ParallelMode
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.checkpoint import CheckpointManager, CheckpointState
from training.loss import cross_entropy_loss, mtp_loss

log = logging.getLogger(__name__)

IS_WINDOWS = platform.system() == "Windows"


class KiliTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainConfig,
        train_dataloader: Any,
        eval_dataloader: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.tokenizer = tokenizer

        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.rank = int(os.getenv("RANK", "0"))
        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.is_main = self.rank == 0

        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.ckpt_manager = CheckpointManager(config.output_dir)

        self._step = 0
        self._epoch = 0
        self._tokens_seen = 0
        self._best_loss = float("inf")
        self._start_time = 0.0
        self._log_buffer: List[Dict] = []

    def setup(self) -> None:
        config = self.config
        config.validate()

        if self.world_size > 1 and not dist.is_initialized():
            backend = "gloo" if IS_WINDOWS else "nccl"
            dist.init_process_group(backend=backend)

        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.model = self.model.to(f"cuda:{self.local_rank}")

        if config.precision == Precision.BF16:
            torch.set_default_dtype(torch.bfloat16)
        elif config.precision == Precision.FP16:
            self.scaler = torch.amp.GradScaler("cuda")

        if config.gradient_checkpointing:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()
            else:
                self._enable_gradient_checkpointing()

        if config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

        if config.parallel_mode == ParallelMode.DDP and self.world_size > 1:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False,
            )
        elif config.parallel_mode == ParallelMode.FSDP and self.world_size > 1:
            self._setup_fsdp()

        self.optimizer = build_optimizer(
            self.model.module if hasattr(self.model, "module") else self.model,
            config,
        )
        self.scheduler = build_scheduler(self.optimizer, config)

        if config.resume_from:
            state = self.ckpt_manager.load(
                config.resume_from,
                self.model.module if hasattr(self.model, "module") else self.model,
                self.optimizer,
                self.scheduler,
            )
            self._step = state.step
            self._epoch = state.epoch
            self._best_loss = state.best_loss
            self._tokens_seen = state.total_tokens

        torch.manual_seed(config.seed + self.rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(config.seed + self.rank)

        if self.is_main:
            Path(config.output_dir).mkdir(parents=True, exist_ok=True)
            config_path = Path(config.output_dir) / "train_config.json"
            config_path.write_text(json.dumps(vars(config), indent=2, default=str))

    def _enable_gradient_checkpointing(self) -> None:
        from torch.utils.checkpoint import checkpoint

        for module in self.model.modules():
            if hasattr(module, "_forward"):
                original = module.forward
                def make_ckpt_forward(fn):
                    def ckpt_forward(*args, **kwargs):
                        return checkpoint(fn, *args, use_reentrant=False, **kwargs)
                    return ckpt_forward
                module.forward = make_ckpt_forward(original)

    def _setup_fsdp(self) -> None:
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

            mp = None
            if self.config.precision == Precision.BF16:
                mp = MixedPrecision(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    buffer_dtype=torch.bfloat16,
                )

            self.model = FSDP(
                self.model,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                mixed_precision=mp,
                device_id=self.local_rank,
                use_orig_params=True,
            )
        except ImportError:
            log.warning("FSDP not available. Falling back to DDP.")
            if self.world_size > 1:
                self.model = DDP(self.model, device_ids=[self.local_rank])

    @contextmanager
    def _amp_context(self):
        if self.config.precision == Precision.FP16:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                yield
        elif self.config.precision == Precision.BF16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yield
        else:
            yield

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        device = f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        with self._amp_context():
            if self.config.mtp_enabled:
                loss = mtp_loss(
                    self.model,
                    input_ids,
                    labels,
                    depth=self.config.mtp_depth,
                    mtp_weight=self.config.mtp_weight,
                )
            else:
                logits = self.model(input_ids, start_pos=0)
                loss = cross_entropy_loss(logits.unsqueeze(1) if logits.dim() == 2 else logits[:, :-1], labels[:, 1:])

        loss = loss / self.config.gradient_accumulation_steps

        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        tokens = (labels != -100).sum().item()
        return {
            "loss": loss.item() * self.config.gradient_accumulation_steps,
            "tokens": tokens,
        }

    def _optimizer_step(self) -> float:
        grad_norm = 0.0

        if self.config.max_grad_norm > 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm
            ).item()

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    def _log_metrics(self, metrics: Dict[str, float]) -> None:
        if not self.is_main:
            return

        lr = self.scheduler.get_last_lr()[0]
        elapsed = time.perf_counter() - self._start_time
        tps = self._tokens_seen / max(elapsed, 1)

        log.info(
            "step=%d  loss=%.4f  lr=%.2e  grad_norm=%.2f  tokens=%d  tok/s=%.0f  elapsed=%.0fs",
            self._step,
            metrics.get("loss", 0),
            lr,
            metrics.get("grad_norm", 0),
            self._tokens_seen,
            tps,
            elapsed,
        )

        self._log_buffer.append({
            "step": self._step,
            "loss": metrics.get("loss", 0),
            "lr": lr,
            "grad_norm": metrics.get("grad_norm", 0),
            "tokens": self._tokens_seen,
            "tokens_per_second": tps,
            "elapsed": elapsed,
        })

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        if self.eval_dataloader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        n_batches = 0

        device = f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"

        for batch in self.eval_dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            with self._amp_context():
                logits = self.model(input_ids, start_pos=0)
                loss = cross_entropy_loss(
                    logits.unsqueeze(1) if logits.dim() == 2 else logits[:, :-1],
                    labels[:, 1:],
                )

            tokens = (labels != -100).sum().item()
            total_loss += loss.item() * tokens
            total_tokens += tokens
            n_batches += 1

        self.model.train()

        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = math.exp(min(avg_loss, 100))

        if self.world_size > 1:
            metrics_tensor = torch.tensor([avg_loss, perplexity], device=device)
            dist.all_reduce(metrics_tensor, op=dist.ReduceOp.AVG)
            avg_loss, perplexity = metrics_tensor.tolist()

        if self.is_main:
            log.info("eval  step=%d  loss=%.4f  ppl=%.2f", self._step, avg_loss, perplexity)

        return {"eval_loss": avg_loss, "eval_perplexity": perplexity}

    def train(self) -> None:
        self.setup()
        self.model.train()
        self._start_time = time.perf_counter()
        config = self.config

        if self.is_main:
            log.info("Starting training: max_steps=%d batch_size=%d grad_accum=%d",
                     config.max_steps, config.batch_size, config.gradient_accumulation_steps)
            log.info("Total tokens target: %d", config.total_tokens())

        accum_metrics = {"loss": 0.0, "tokens": 0}
        micro_step = 0

        while self._step < config.max_steps:
            self._epoch += 1

            for batch in self.train_dataloader:
                if self._step >= config.max_steps:
                    break

                step_metrics = self._train_step(batch)
                accum_metrics["loss"] += step_metrics["loss"]
                accum_metrics["tokens"] += step_metrics["tokens"]
                micro_step += 1

                if micro_step % config.gradient_accumulation_steps == 0:
                    grad_norm = self._optimizer_step()
                    self._step += 1
                    self._tokens_seen += accum_metrics["tokens"]

                    avg_loss = accum_metrics["loss"] / config.gradient_accumulation_steps

                    if self._step % config.log_steps == 0:
                        self._log_metrics({"loss": avg_loss, "grad_norm": grad_norm})

                    if self._step % config.eval_steps == 0:
                        eval_metrics = self.evaluate()
                        eval_loss = eval_metrics.get("eval_loss", float("inf"))
                        is_best = eval_loss < self._best_loss
                        if is_best:
                            self._best_loss = eval_loss

                    if self._step % config.save_steps == 0 and self.is_main:
                        state = CheckpointState(
                            step=self._step,
                            epoch=self._epoch,
                            best_loss=self._best_loss,
                            total_tokens=self._tokens_seen,
                            elapsed_seconds=time.perf_counter() - self._start_time,
                        )
                        self.ckpt_manager.save(
                            self.model.module if hasattr(self.model, "module") else self.model,
                            self.optimizer,
                            self.scheduler,
                            state,
                        )

                    accum_metrics = {"loss": 0.0, "tokens": 0}

        if self.is_main:
            elapsed = time.perf_counter() - self._start_time
            log.info("Training complete: %d steps, %d tokens, %.1f seconds", self._step, self._tokens_seen, elapsed)

            state = CheckpointState(
                step=self._step,
                epoch=self._epoch,
                best_loss=self._best_loss,
                total_tokens=self._tokens_seen,
                elapsed_seconds=elapsed,
            )
            self.ckpt_manager.save(
                self.model.module if hasattr(self.model, "module") else self.model,
                self.optimizer,
                self.scheduler,
                state,
                is_best=True,
            )

            log_path = Path(config.output_dir) / "training_log.json"
            log_path.write_text(json.dumps(self._log_buffer, indent=2))

        if self.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
