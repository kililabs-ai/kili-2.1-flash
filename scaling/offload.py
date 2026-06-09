from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Set

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


class CPUOffloader:
    def __init__(
        self,
        model: nn.Module,
        max_gpu_layers: int = 4,
        prefetch: int = 1,
        pin_memory: bool = True,
    ):
        self.model = model
        self.max_gpu_layers = max_gpu_layers
        self.prefetch = prefetch
        self.pin_memory = pin_memory
        self._gpu_layers: OrderedDict[str, nn.Module] = OrderedDict()
        self._cpu_state: Dict[str, Dict[str, torch.Tensor]] = {}
        self._layer_names: List[str] = []
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._prefetch_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self._initialized = False

    def initialize(self) -> None:
        for name, module in self.model.named_children():
            if sum(1 for _ in module.parameters()) > 0:
                self._layer_names.append(name)
                state = {}
                for pname, param in module.named_parameters():
                    cpu_tensor = param.data.cpu()
                    if self.pin_memory and torch.cuda.is_available():
                        cpu_tensor = cpu_tensor.pin_memory()
                    state[pname] = cpu_tensor
                self._cpu_state[name] = state

        log.info(
            "CPU offloader initialized: %d layers, max_gpu=%d",
            len(self._layer_names), self.max_gpu_layers,
        )
        self._initialized = True

    def load_layer(self, layer_name: str) -> None:
        if layer_name in self._gpu_layers:
            self._gpu_layers.move_to_end(layer_name)
            return

        module = dict(self.model.named_children())[layer_name]
        state = self._cpu_state.get(layer_name, {})

        for pname, param in module.named_parameters():
            if pname in state:
                param.data = state[pname].to(self._device, non_blocking=True)

        self._gpu_layers[layer_name] = module

        while len(self._gpu_layers) > self.max_gpu_layers:
            evict_name, evict_module = self._gpu_layers.popitem(last=False)
            self._offload_layer(evict_name, evict_module)

    def _offload_layer(self, name: str, module: nn.Module) -> None:
        state = {}
        for pname, param in module.named_parameters():
            cpu_tensor = param.data.cpu()
            if self.pin_memory and torch.cuda.is_available():
                cpu_tensor = cpu_tensor.pin_memory()
            state[pname] = cpu_tensor
            param.data = torch.empty(0)
        self._cpu_state[name] = state

    def prefetch_layer(self, layer_name: str) -> None:
        if self._prefetch_stream is None:
            return
        if layer_name in self._gpu_layers:
            return

        with torch.cuda.stream(self._prefetch_stream):
            module = dict(self.model.named_children())[layer_name]
            state = self._cpu_state.get(layer_name, {})
            for pname, param in module.named_parameters():
                if pname in state:
                    param.data = state[pname].to(self._device, non_blocking=True)

    def forward_with_offload(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if not self._initialized:
            self.initialize()

        for i, name in enumerate(self._layer_names):
            self.load_layer(name)

            if i + self.prefetch < len(self._layer_names):
                next_name = self._layer_names[i + self.prefetch]
                self.prefetch_layer(next_name)

            module = dict(self.model.named_children())[name]
            x = module(x, **kwargs)

            if self._prefetch_stream is not None:
                torch.cuda.current_stream().wait_stream(self._prefetch_stream)

        return x


class ParameterOffloader:
    def __init__(
        self,
        offload_to: str = "cpu",
        pin_memory: bool = True,
        async_transfer: bool = True,
    ):
        self.offload_to = offload_to
        self.pin_memory = pin_memory
        self.async_transfer = async_transfer
        self._offloaded: Dict[str, torch.Tensor] = {}

    def offload_optimizer_states(self, optimizer: torch.optim.Optimizer) -> None:
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param not in optimizer.state:
                    continue
                state = optimizer.state[param]
                for key, val in state.items():
                    if isinstance(val, torch.Tensor):
                        cpu_val = val.to(self.offload_to)
                        if self.pin_memory and self.offload_to == "cpu":
                            cpu_val = cpu_val.pin_memory()
                        state[key] = cpu_val

        log.info("Optimizer states offloaded to %s", self.offload_to)

    def reload_optimizer_states(self, optimizer: torch.optim.Optimizer, device: str = "cuda") -> None:
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param not in optimizer.state:
                    continue
                state = optimizer.state[param]
                for key, val in state.items():
                    if isinstance(val, torch.Tensor):
                        state[key] = val.to(device, non_blocking=self.async_transfer)

    def offload_gradients(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        offloaded = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad = param.grad.to(self.offload_to)
                if self.pin_memory and self.offload_to == "cpu":
                    grad = grad.pin_memory()
                offloaded[name] = grad
                param.grad = None
        return offloaded

    def reload_gradients(self, model: nn.Module, gradients: Dict[str, torch.Tensor], device: str = "cuda") -> None:
        for name, param in model.named_parameters():
            if name in gradients:
                param.grad = gradients[name].to(device, non_blocking=self.async_transfer)


class NVMeOffloader:
    def __init__(self, cache_dir: str = "/tmp/kili_nvme_cache"):
        self.cache_dir = cache_dir
        import os
        os.makedirs(cache_dir, exist_ok=True)
        self._file_map: Dict[str, str] = {}

    def offload_tensor(self, name: str, tensor: torch.Tensor) -> None:
        import os
        path = os.path.join(self.cache_dir, f"{name.replace('.', '_')}.pt")
        torch.save(tensor.cpu(), path)
        self._file_map[name] = path

    def reload_tensor(self, name: str, device: str = "cuda") -> torch.Tensor:
        path = self._file_map[name]
        return torch.load(path, map_location=device, weights_only=True)

    def cleanup(self) -> None:
        import os
        for path in self._file_map.values():
            if os.path.exists(path):
                os.remove(path)
        self._file_map.clear()
