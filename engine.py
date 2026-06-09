from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Generator, Iterator, List, Optional

log = logging.getLogger(__name__)

_INFERENCE_DIR = Path(__file__).parent / "inference"
if str(_INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(_INFERENCE_DIR))

IS_WINDOWS = platform.system() == "Windows"


@dataclass
class GenerationConfig:
    max_new_tokens:     int   = 256
    temperature:        float = 0.7
    top_k:              int   = 50
    top_p:              float = 0.9
    repetition_penalty: float = 1.1
    stream_callback:    Optional[Callable[[str], None]] = field(default=None, repr=False)
    seed:               Optional[int] = None

    def validate(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if self.repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1.0")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")


WEIGHT_FAMILIES = {
    "deepseek": {
        "description": "DeepSeek MoE models (V3, V3.2, V3.2-Speciale, V4-Pro, V4-Flash)",
        "hf_org":      "deepseek-ai",
        "models": [
            "DeepSeek-V4-Pro       1.6T/49B MoE  1M ctx  MIT",
            "DeepSeek-V4-Flash     284B/13B MoE  1M ctx  MIT",
            "DeepSeek-V3.2-Speciale  685B MoE    long    MIT",
            "DeepSeek-V3.2         685B MoE      long    MIT",
            "DeepSeek-V3           685B MoE      128K    MIT",
        ],
    },
    "qwen": {
        "description": "Qwen3 / Qwen3.5 dense and MoE models by Alibaba Cloud",
        "hf_org":      "Qwen",
        "models": [
            "Qwen3.5-72B           72B dense     262K/1M Apache 2.0",
            "Qwen3-235B-A22B       235B/22B MoE  128K    Apache 2.0",
            "Qwen3-32B             32B dense     128K    Apache 2.0",
            "Qwen3-30B-A3B         30B/3B MoE    128K    Apache 2.0",
            "Qwen2.5-VL-72B-Instruct  72B VL     128K    Apache 2.0",
        ],
    },
    "gemma": {
        "description": "Google Gemma 3 / Gemma 4 open models",
        "hf_org":      "google",
        "models": [
            "gemma-4-31b-it        31B dense     256K    Apache 2.0",
            "gemma-4-26b-a4b-it    26B/4B MoE    256K    Apache 2.0",
            "gemma-4-e4b-it        4B edge       128K    Apache 2.0",
            "gemma-3-27b-it        27B dense     128K    Apache 2.0",
            "gemma-3-12b-it        12B dense     128K    Apache 2.0",
        ],
    },
    "llama": {
        "description": "Meta Llama 4 MoE and Llama 3.x dense models",
        "hf_org":      "meta-llama",
        "models": [
            "Llama-4-Scout-17B-16E     17B/16E MoE  10M ctx",
            "Llama-4-Maverick-17B-128E 17B/128E MoE 128K ctx",
            "Llama-4-Behemoth          288B active  coming soon",
            "Llama-3.3-70B-Instruct    70B dense    128K ctx",
        ],
    },
    "mistral": {
        "description": "Mistral AI large and small MoE/dense models",
        "hf_org":      "mistralai",
        "models": [
            "Mistral-Large-3-675B  675B/41B MoE  256K  Apache 2.0",
            "Mistral-Medium-3.5    128B dense    256K  Mistral",
            "Mistral-Small-3.2     24B dense     128K  Apache 2.0",
            "Magistral-Small       24B dense     128K  Apache 2.0",
        ],
    },
    "phi": {
        "description": "Microsoft Phi-4 small language and reasoning models",
        "hf_org":      "microsoft",
        "models": [
            "Phi-4-reasoning-plus  14B dense  32K  MIT",
            "Phi-4-reasoning       14B dense  32K  MIT",
            "phi-4                 14B dense  16K  MIT",
            "Phi-4-multimodal      5.6B multi 128K MIT",
            "Phi-4-mini-instruct   3.8B dense 128K MIT",
            "Phi-4-mini-reasoning  3.8B dense 32K  MIT",
        ],
    },
}


def estimate_vram_gb(config: dict, dtype: str = "bf16") -> float:
    bpp       = 1 if dtype == "fp8" else 2
    dim       = config.get("dim", 0)
    n_layers  = config.get("n_layers", 0)
    vocab     = config.get("vocab_size", 0)
    n_dense   = config.get("n_dense_layers", 0)
    n_moe     = n_layers - n_dense
    n_experts = config.get("n_routed_experts", 1) + config.get("n_shared_experts", 0)
    inter     = config.get("inter_dim", dim * 4)
    moe_inter = config.get("moe_inter_dim", inter)
    total     = (vocab * dim * 2) + (n_layers * 4 * dim * dim) + (n_dense * 3 * dim * inter) + (n_moe * n_experts * 3 * dim * moe_inter)
    return round(total * bpp / 1e9, 1)


class KiliEngine:

    def __init__(
        self,
        ckpt_path:      str,
        config:         str   = "inference/configs/config_671B.json",
        max_new_tokens: int   = 256,
        temperature:    float = 0.7,
        device:         str   = "cuda",
        weights_file:   Optional[str] = None,
        weight_family:  Optional[str] = None,
        dtype:          str   = "bf16",
    ) -> None:
        self.ckpt_path     = Path(ckpt_path)
        self.config_path   = Path(config)
        self.device        = device
        self.weights_file  = weights_file
        self.weight_family = weight_family
        self.dtype         = dtype

        self._default_cfg = GenerationConfig(max_new_tokens=max_new_tokens, temperature=temperature)
        self._model        = None
        self._tokenizer    = None
        self._args         = None
        self._loaded       = False
        self._load_time: Optional[float] = None

        if weight_family and weight_family not in WEIGHT_FAMILIES:
            raise ValueError(f"Unknown weight_family '{weight_family}'. Known: {', '.join(WEIGHT_FAMILIES)}")

    def __enter__(self) -> "KiliEngine":
        return self

    def __exit__(self, *_) -> None:
        self.unload()

    def _resolve_weight_file(self) -> Path:
        if self.weights_file:
            return Path(self.weights_file)
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        rank       = int(os.getenv("RANK", "0"))
        return self.ckpt_path / f"model{rank}-mp{world_size}.safetensors"

    def _load(self) -> None:
        if self._loaded:
            return

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is not installed. Install torch==2.4.1 on a GPU node.") from exc

        try:
            from safetensors.torch import load_model
            from transformers import AutoTokenizer
            from model import ModelArgs, Transformer
        except ImportError as exc:
            raise RuntimeError(f"Missing dependency: {exc}. Run: pip install -r inference/requirements.txt") from exc

        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")

        with self.config_path.open() as fh:
            raw_cfg = json.load(fh)

        self._args = ModelArgs(**raw_cfg)
        vram = estimate_vram_gb(raw_cfg, dtype=self.dtype)
        log.info("Config: %d layers, dim=%d, ~%s GB VRAM (%s)", self._args.n_layers, self._args.dim, vram, self.dtype.upper())

        if self.weight_family:
            log.info("Weight family: %s — %s", self.weight_family, WEIGHT_FAMILIES[self.weight_family]["description"])

        t0 = time.perf_counter()

        import torch
        torch.set_default_dtype(torch.bfloat16 if self.dtype == "bf16" else torch.float8_e4m3fn)
        if self._default_cfg.seed is not None:
            torch.manual_seed(self._default_cfg.seed)

        log.info("Initialising model on device '%s'...", self.device)
        with torch.device(self.device):
            self._model = Transformer(self._args)

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.ckpt_path))

        weight_file = self._resolve_weight_file()
        if not weight_file.exists():
            raise FileNotFoundError(
                f"Weight file not found: {weight_file}\n"
                f"Run convert.py to generate weights from a HuggingFace checkpoint."
            )

        log.info("Loading weights: %s", weight_file)
        load_model(self._model, str(weight_file))
        self._model.eval()

        self._loaded    = True
        self._load_time = time.perf_counter() - t0
        log.info("Model ready in %.1fs", self._load_time)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def unload(self) -> None:
        if self._loaded:
            try:
                import torch
                del self._model
                self._model = None
                torch.cuda.empty_cache()
                log.info("Model unloaded and GPU cache cleared.")
            except Exception as exc:
                log.warning("Error during unload: %s", exc)
            finally:
                self._loaded = False

    def model_info(self) -> dict:
        if not self.config_path.exists():
            return {}
        with self.config_path.open() as fh:
            cfg = json.load(fh)
        return {
            "config":        str(self.config_path),
            "ckpt_path":     str(self.ckpt_path),
            "n_layers":      cfg.get("n_layers"),
            "dim":           cfg.get("dim"),
            "n_heads":       cfg.get("n_heads"),
            "vocab_size":    cfg.get("vocab_size"),
            "dtype":         self.dtype,
            "vram_est_gb":   estimate_vram_gb(cfg, dtype=self.dtype),
            "weight_family": self.weight_family,
            "loaded":        self._loaded,
            "load_time_s":   self._load_time,
            "platform":      platform.system(),
        }

    def _encode(self, messages: list[dict]) -> list[int]:
        return self._tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)

    def _decode(self, tokens: list[int]) -> str:
        return self._tokenizer.decode(tokens, skip_special_tokens=True)

    def _run_generate(self, prompt_tokens: list[list[int]], cfg: GenerationConfig) -> list[list[int]]:
        from sampler import sample_tokens
        cfg.validate()
        return sample_tokens(
            model              = self._model,
            prompt_tokens      = prompt_tokens,
            max_new_tokens     = cfg.max_new_tokens,
            eos_id             = self._tokenizer.eos_token_id,
            temperature        = cfg.temperature,
            top_k              = cfg.top_k,
            top_p              = cfg.top_p,
            repetition_penalty = cfg.repetition_penalty,
        )

    def generate(self, prompt: str, cfg: Optional[GenerationConfig] = None) -> str:
        self._load()
        cfg    = cfg or self._default_cfg
        tokens = self._encode([{"role": "user", "content": prompt}])
        out    = self._run_generate([tokens], cfg)
        return self._decode(out[0])

    def generate_batch(self, prompts: List[str], cfg: Optional[GenerationConfig] = None) -> List[str]:
        self._load()
        cfg = cfg or self._default_cfg

        if len(prompts) > self._args.max_batch_size:
            raise ValueError(f"Batch size {len(prompts)} exceeds max_batch_size ({self._args.max_batch_size}).")

        all_tokens = [self._encode([{"role": "user", "content": p}]) for p in prompts]
        out        = self._run_generate(all_tokens, cfg)
        return [self._decode(t) for t in out]

    def stream(self, prompt: str, cfg: Optional[GenerationConfig] = None) -> Iterator[str]:
        self._load()
        cfg = cfg or self._default_cfg
        cfg.validate()

        from sampler import stream_tokens

        tokens = self._encode([{"role": "user", "content": prompt}])
        for token_id in stream_tokens(
            model              = self._model,
            prompt_tokens      = tokens,
            max_new_tokens     = cfg.max_new_tokens,
            eos_id             = self._tokenizer.eos_token_id,
            temperature        = cfg.temperature,
            top_k              = cfg.top_k,
            top_p              = cfg.top_p,
            repetition_penalty = cfg.repetition_penalty,
        ):
            chunk = self._tokenizer.decode([token_id], skip_special_tokens=True)
            if cfg.stream_callback:
                cfg.stream_callback(chunk)
            yield chunk

    def chat(self, cfg: Optional[GenerationConfig] = None, system_prompt: Optional[str] = None, first_message: Optional[str] = None) -> None:
        self._load()
        cfg = cfg or self._default_cfg

        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        print("\n  Kili 2.1 Flash — Interactive Chat")
        print("  Commands: /exit  /clear  /info  /config")
        print("  " + "─" * 60 + "\n")

        if first_message:
            messages.append({"role": "user", "content": first_message})
            reply = self._respond(messages, cfg)
            messages.append({"role": "assistant", "content": reply})

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  Session ended.")
                break

            if not user_input:
                continue

            if user_input == "/exit":
                print("  Goodbye.")
                break
            elif user_input == "/clear":
                messages.clear()
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                print("  [Conversation cleared]\n")
                continue
            elif user_input == "/info":
                for k, v in self.model_info().items():
                    print(f"  {k:<18}: {v}")
                print()
                continue
            elif user_input == "/config":
                for k, v in vars(cfg).items():
                    print(f"  {k:<22}: {v}")
                print()
                continue

            messages.append({"role": "user", "content": user_input})
            reply = self._respond(messages, cfg)
            messages.append({"role": "assistant", "content": reply})

    def _respond(self, messages: list[dict], cfg: GenerationConfig) -> str:
        tokens     = self._encode(messages)
        out_tokens = self._run_generate([tokens], cfg)
        reply      = self._decode(out_tokens[0])
        print(f"\nKili: {reply}\n")
        return reply


def load_engine(
    ckpt_path:     str,
    config:        str           = "inference/configs/config_671B.json",
    weight_family: Optional[str] = None,
    dtype:         str           = "bf16",
    **kwargs,
) -> KiliEngine:
    engine = KiliEngine(ckpt_path=ckpt_path, config=config, weight_family=weight_family, dtype=dtype, **kwargs)
    engine._load()
    return engine


if __name__ == "__main__":
    print("Kili 2.1 Flash Engine — available weight families:\n")
    for family, info in WEIGHT_FAMILIES.items():
        print(f"  [{family}]  {info['description']}")
        for m in info["models"]:
            print(f"    - {m}")
        print()
