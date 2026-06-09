from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class Precision(Enum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"
    FP8 = "fp8"


class ParallelMode(Enum):
    NONE = "none"
    DDP = "ddp"
    FSDP = "fsdp"
    TENSOR = "tensor"
    PIPELINE = "pipeline"
    EXPERT = "expert"
    FULL_3D = "full_3d"


class OptimizerType(Enum):
    ADAMW = "adamw"
    LION = "lion"
    ADAFACTOR = "adafactor"
    SGD = "sgd"


class SchedulerType(Enum):
    COSINE = "cosine"
    LINEAR = "linear"
    CONSTANT = "constant"
    WSD = "wsd"
    ONE_CYCLE = "one_cycle"
    INVERSE_SQRT = "inverse_sqrt"


@dataclass
class TrainConfig:
    model_config: str = "inference/configs/config_671B.json"
    output_dir: str = "./checkpoints"
    run_name: str = "kili_run"

    train_data: List[str] = field(default_factory=lambda: ["./data/train"])
    eval_data: Optional[str] = None
    data_format: str = "jsonl"
    streaming: bool = False

    max_seq_len: int = 4096
    batch_size: int = 1
    gradient_accumulation_steps: int = 32
    effective_batch_size: int = 0

    max_steps: int = 100000
    eval_steps: int = 1000
    save_steps: int = 5000
    log_steps: int = 10
    warmup_steps: int = 2000

    precision: Precision = Precision.BF16
    parallel_mode: ParallelMode = ParallelMode.FSDP

    optimizer: OptimizerType = OptimizerType.ADAMW
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    max_grad_norm: float = 1.0

    scheduler: SchedulerType = SchedulerType.COSINE

    gradient_checkpointing: bool = True
    activation_offload: bool = False
    cpu_offload: bool = False
    compile_model: bool = False

    mtp_enabled: bool = False
    mtp_depth: int = 2
    mtp_weight: float = 0.3

    seed: int = 42
    resume_from: Optional[str] = None
    weight_family: Optional[str] = None
    num_workers: int = 4
    pin_memory: bool = True

    flash_attention: bool = True
    rope_scaling: bool = True

    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None

    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    expert_parallel_size: int = 1

    def __post_init__(self):
        if self.effective_batch_size == 0:
            self.effective_batch_size = self.batch_size * self.gradient_accumulation_steps

    def total_tokens(self) -> int:
        return self.max_steps * self.effective_batch_size * self.max_seq_len

    def validate(self) -> None:
        assert self.batch_size >= 1
        assert self.gradient_accumulation_steps >= 1
        assert self.max_seq_len >= 1
        assert self.learning_rate > 0
        assert self.max_grad_norm >= 0
        assert self.warmup_steps >= 0
        assert self.max_steps > 0
