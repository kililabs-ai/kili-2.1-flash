from __future__ import annotations

import logging
import os
import platform
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

log = logging.getLogger(__name__)

IS_WINDOWS = platform.system() == "Windows"

_GROUPS: Dict[str, Optional[dist.ProcessGroup]] = {
    "tensor": None,
    "pipeline": None,
    "expert": None,
    "data": None,
}

_RANKS: Dict[str, List[int]] = {}


@dataclass
class ParallelConfig:
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    expert_parallel_size: int = 1
    data_parallel_size: int = 0
    sequence_parallel: bool = False
    activation_checkpointing: bool = True

    def validate(self, world_size: int) -> None:
        model_parallel = self.tensor_parallel_size * self.pipeline_parallel_size
        assert world_size % model_parallel == 0, (
            f"world_size ({world_size}) must be divisible by "
            f"tp*pp ({self.tensor_parallel_size}*{self.pipeline_parallel_size}={model_parallel})"
        )
        if self.data_parallel_size == 0:
            self.data_parallel_size = world_size // model_parallel
        assert self.data_parallel_size * model_parallel == world_size


def init_parallel_groups(config: ParallelConfig) -> None:
    if not dist.is_initialized():
        backend = "gloo" if IS_WINDOWS else "nccl"
        dist.init_process_group(backend=backend)

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    config.validate(world_size)

    tp = config.tensor_parallel_size
    pp = config.pipeline_parallel_size
    dp = config.data_parallel_size

    all_ranks = list(range(world_size))

    tp_groups = []
    for i in range(0, world_size, tp):
        group_ranks = all_ranks[i : i + tp]
        tp_groups.append(group_ranks)
        group = dist.new_group(group_ranks)
        if rank in group_ranks:
            _GROUPS["tensor"] = group
            _RANKS["tensor"] = group_ranks

    pp_groups = []
    for dp_idx in range(dp):
        for tp_idx in range(tp):
            group_ranks = []
            for pp_idx in range(pp):
                r = dp_idx * (tp * pp) + pp_idx * tp + tp_idx
                group_ranks.append(r)
            pp_groups.append(group_ranks)
            group = dist.new_group(group_ranks)
            if rank in group_ranks:
                _GROUPS["pipeline"] = group
                _RANKS["pipeline"] = group_ranks

    dp_groups = []
    for pp_idx in range(pp):
        for tp_idx in range(tp):
            group_ranks = []
            for dp_idx in range(dp):
                r = dp_idx * (tp * pp) + pp_idx * tp + tp_idx
                group_ranks.append(r)
            dp_groups.append(group_ranks)
            group = dist.new_group(group_ranks)
            if rank in group_ranks:
                _GROUPS["data"] = group
                _RANKS["data"] = group_ranks

    ep = config.expert_parallel_size
    if ep > 1:
        for i in range(0, world_size, ep):
            group_ranks = all_ranks[i : i + ep]
            group = dist.new_group(group_ranks)
            if rank in group_ranks:
                _GROUPS["expert"] = group
                _RANKS["expert"] = group_ranks

    log.info(
        "Parallel groups initialized: rank=%d tp=%d pp=%d dp=%d ep=%d",
        rank, tp, pp, dp, ep,
    )


def get_tensor_parallel_group() -> Optional[dist.ProcessGroup]:
    return _GROUPS.get("tensor")


def get_pipeline_parallel_group() -> Optional[dist.ProcessGroup]:
    return _GROUPS.get("pipeline")


def get_expert_parallel_group() -> Optional[dist.ProcessGroup]:
    return _GROUPS.get("expert")


def get_data_parallel_group() -> Optional[dist.ProcessGroup]:
    return _GROUPS.get("data")


def get_tensor_parallel_rank() -> int:
    group = _GROUPS.get("tensor")
    if group is None:
        return 0
    return dist.get_rank(group)


def get_tensor_parallel_world_size() -> int:
    group = _GROUPS.get("tensor")
    if group is None:
        return 1
    return dist.get_world_size(group)


def get_pipeline_parallel_rank() -> int:
    group = _GROUPS.get("pipeline")
    if group is None:
        return 0
    return dist.get_rank(group)


def get_pipeline_parallel_world_size() -> int:
    group = _GROUPS.get("pipeline")
    if group is None:
        return 1
    return dist.get_world_size(group)


class TensorParallelLinear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, gather_output: bool = True):
        super().__init__()
        tp_size = get_tensor_parallel_world_size()
        assert out_features % tp_size == 0
        self.part_out = out_features // tp_size
        self.weight = torch.nn.Parameter(torch.empty(self.part_out, in_features))
        self.bias = torch.nn.Parameter(torch.zeros(self.part_out)) if bias else None
        self.gather_output = gather_output
        self.tp_group = get_tensor_parallel_group()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.gather_output and self.tp_group is not None:
            gathered = [torch.empty_like(y) for _ in range(dist.get_world_size(self.tp_group))]
            dist.all_gather(gathered, y, group=self.tp_group)
            y = torch.cat(gathered, dim=-1)
        return y


class PipelineStage(torch.nn.Module):
    def __init__(self, layers: torch.nn.ModuleList, stage_id: int, n_stages: int):
        super().__init__()
        total = len(layers)
        per_stage = total // n_stages
        start = stage_id * per_stage
        end = start + per_stage if stage_id < n_stages - 1 else total
        self.layers = torch.nn.ModuleList(list(layers[start:end]))
        self.stage_id = stage_id

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, **kwargs)
        return x


def all_reduce_sum(tensor: torch.Tensor, group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
    if group is None or not dist.is_initialized():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    return tensor


def all_reduce_mean(tensor: torch.Tensor, group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
    if group is None or not dist.is_initialized():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    tensor /= dist.get_world_size(group)
    return tensor


def scatter(tensor: torch.Tensor, dim: int = 0, group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
    if group is None or not dist.is_initialized():
        return tensor
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    chunks = tensor.chunk(world_size, dim=dim)
    return chunks[rank].contiguous()


def gather(tensor: torch.Tensor, dim: int = 0, group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
    if group is None or not dist.is_initialized():
        return tensor
    world_size = dist.get_world_size(group)
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous(), group=group)
    return torch.cat(gathered, dim=dim)
