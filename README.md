# Krave 4

Open-source Mixture-of-Experts (MoE) LLM inference stack.
671B total parameters · 37B activated per token · Multi-head Latent Attention (MLA) · FP8 / BF16 mixed precision.

**Repository:** https://github.com/kraveorg/krave-4

---

## Table of Contents

1. [Architecture](#1-architecture)
2. [Platform Support](#2-platform-support)
3. [Hardware Requirements](#3-hardware-requirements)
4. [Quick Start](#4-quick-start)
5. [Supported Weight Sources](#5-supported-weight-sources)
6. [Inference Frameworks](#6-inference-frameworks)
7. [Python API](#7-python-api)
8. [Project Structure](#8-project-structure)
9. [License](#9-license)

---

## 1. Architecture

| Feature | Detail |
|---|---|
| Attention | Multi-head Latent Attention (MLA) — low-rank KV-cache compression |
| Routing | Auxiliary-loss-free load balancing |
| Training objective | Multi-Token Prediction (MTP) |
| Positional encoding | YaRN rotary scaling — extended context beyond pre-training length |
| Precision | BF16 / FP8 block-wise via custom Triton kernels |
| Parallelism | Tensor + pipeline via `torch.distributed` — NCCL on Linux, Gloo on Windows |
| Context window | 128 000 tokens (native) |

---

## 2. Platform Support

| Platform | Status | Backend |
|---|---|---|
| Linux | Full support | NCCL (multi-GPU) |
| Windows | Full support | Gloo (multi-GPU) |
| macOS | CPU / MPS only | Gloo |

---

## 3. Hardware Requirements

| Setup | Hardware |
|---|---|
| Minimum | 8x A100 80 GB (BF16) or 4x H100 80 GB (FP8) |
| Recommended | 2 nodes x 8x H100 80 GB |
| Software | CUDA 12.x · Python 3.12 · PyTorch 2.4.1 · Triton 3.0.0 |

---

## 4. Quick Start

### Install

```bash
git clone https://github.com/kraveorg/krave-4.git
cd krave-4/inference
pip install -r requirements.txt
```

### Convert weights

```bash
python convert.py \
    --hf-ckpt-path  /data/hf_weights \
    --save-path     /data/krave_weights \
    --n-experts     256 \
    --model-parallel 8 \
    --family        deepseek
```

Supported `--family` values: `deepseek` · `qwen` · `llama` · `gemma` · `mistral` · `phi`

### Interactive inference (Linux)

```bash
torchrun --nproc-per-node=8 inference/generate.py \
    --ckpt-path      /data/krave_weights \
    --config         inference/configs/config_671B.json \
    --interactive \
    --temperature    0.7 \
    --top-k          50 \
    --top-p          0.9 \
    --repetition-penalty 1.1 \
    --max-new-tokens 512
```

### Interactive inference (Windows)

```powershell
torchrun --nproc-per-node=4 inference\generate.py `
    --ckpt-path      C:\data\krave_weights `
    --config         inference\configs\config_671B.json `
    --interactive `
    --temperature    0.7 `
    --max-new-tokens 512
```

### Batch inference

```bash
torchrun --nproc-per-node=8 inference/generate.py \
    --ckpt-path    /data/krave_weights \
    --config       inference/configs/config_671B.json \
    --input-file   prompts.txt \
    --max-new-tokens 256
```

### CLI reference

```bash
python main.py info                          # architecture info and full model catalogue
python main.py check                         # dependency and GPU environment check
python main.py configs                       # list configs with VRAM estimates
python main.py configs -v                    # verbose — print full JSON config
python main.py estimate config_671B.json     # VRAM breakdown per dtype and GPU count
python main.py run --ckpt-path /data/w       # launch torchrun inference
python main.py convert --hf-ckpt-path ...   # convert HuggingFace weights
```

---

## 5. Supported Weight Sources

All models verified on HuggingFace (May 2025 – April 2026).

### DeepSeek — MIT License
[huggingface.co/deepseek-ai](https://huggingface.co/deepseek-ai)

| Model | Params | Type | Context |
|---|---|---|---|
| DeepSeek-V4-Pro | 1.6T / 49B active | MoE | 1M |
| DeepSeek-V4-Flash | 284B / 13B active | MoE | 1M |
| DeepSeek-V3.2-Speciale | 685B | MoE | Long |
| DeepSeek-V3.2 | 685B | MoE | Long |
| DeepSeek-V3 | 685B | MoE | 128K |

### Qwen — Apache 2.0 License
[huggingface.co/Qwen](https://huggingface.co/Qwen)

| Model | Params | Type | Context |
|---|---|---|---|
| Qwen3.5-72B | 72B | Dense | 262K / 1M |
| Qwen3-235B-A22B | 235B / 22B active | MoE | 128K |
| Qwen3-32B | 32B | Dense | 128K |
| Qwen3-30B-A3B | 30B / 3B active | MoE | 128K |
| Qwen2.5-VL-72B-Instruct | 72B | Vision-Language | 128K |

### Gemma — Apache 2.0 License
[huggingface.co/google](https://huggingface.co/google)

| Model | Params | Type | Context |
|---|---|---|---|
| gemma-4-31b-it | 31B | Dense | 256K |
| gemma-4-26b-a4b-it | 26B / 4B active | MoE | 256K |
| gemma-4-e4b-it | 4B | Dense (edge) | 128K |
| gemma-3-27b-it | 27B | Dense | 128K |
| gemma-3-12b-it | 12B | Dense | 128K |

### LLaMA — Llama 4 Community License
[huggingface.co/meta-llama](https://huggingface.co/meta-llama)

| Model | Params | Type | Context |
|---|---|---|---|
| Llama-4-Scout-17B-16E | 17B active / ~109B total | MoE, 16 experts | 10M |
| Llama-4-Maverick-17B-128E | 17B active / ~400B total | MoE, 128 experts | 128K |
| Llama-4-Behemoth | 288B active | MoE | TBD |
| Llama-3.3-70B-Instruct | 70B | Dense | 128K |

### Mistral — Apache 2.0 / Mistral License
[huggingface.co/mistralai](https://huggingface.co/mistralai)

| Model | Params | Type | Context |
|---|---|---|---|
| Mistral-Large-3-675B | 675B / 41B active | MoE | 256K |
| Mistral-Medium-3.5-128B | 128B | Dense | 256K |
| Mistral-Small-3.2-24B | 24B | Dense | 128K |
| Magistral-Small-24B | 24B | Dense | 128K |

### Phi — MIT License
[huggingface.co/microsoft](https://huggingface.co/microsoft)

| Model | Params | Type | Context |
|---|---|---|---|
| Phi-4-reasoning-plus | 14B | Dense | 32K |
| Phi-4-reasoning | 14B | Dense | 32K |
| phi-4 | 14B | Dense | 16K |
| Phi-4-multimodal-instruct | 5.6B | Multimodal | 128K |
| Phi-4-mini-instruct | 3.8B | Dense | 128K |
| Phi-4-mini-reasoning | 3.8B | Dense | 32K |

---

## 6. Inference Frameworks

| Framework | Precision | Notes |
|---|---|---|
| [SGLang](https://github.com/sgl-project/sglang) | BF16 / FP8 | Multi-node tensor parallelism, radix cache |
| [LMDeploy](https://github.com/InternLM/lmdeploy) | FP8 / BF16 | Offline and online serving, turbomind engine |
| [vLLM](https://github.com/vllm-project/vllm) | FP8 / BF16 | Paged attention, tensor and pipeline parallelism |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | BF16 / INT4 | NVIDIA optimised, inflight batching |
| [LightLLM](https://github.com/ModelTC/lightllm) | FP8 / BF16 | Single and multi-node token attention |

---

## 7. Python API

```python
from engine import KraveEngine, GenerationConfig

cfg = GenerationConfig(
    max_new_tokens     = 512,
    temperature        = 0.7,
    top_k              = 50,
    top_p              = 0.9,
    repetition_penalty = 1.1,
)

with KraveEngine(
    ckpt_path     = "/data/krave_weights",
    config        = "inference/configs/config_671B.json",
    weight_family = "deepseek",
    dtype         = "bf16",
) as engine:

    reply = engine.generate("Explain MoE routing.", cfg)
    print(reply)

    for chunk in engine.stream("Write a haiku about entropy.", cfg):
        print(chunk, end="", flush=True)

    replies = engine.generate_batch(["Hello", "What is 2+2?"], cfg)

    engine.chat(cfg, system_prompt="You are a helpful AI assistant.")
```

### Factory shorthand

```python
from engine import load_engine

engine = load_engine("/data/krave_weights", weight_family="qwen", dtype="fp8")
print(engine.generate("Summarise the Qwen3 paper."))
engine.unload()
```

---

## 8. Project Structure

```
krave-4/
├── main.py                      CLI: info / check / configs / estimate / run / convert
├── engine.py                    Python API: KraveEngine, GenerationConfig, load_engine()
├── inference/
│   ├── model.py                 Transformer, MLA, MoE, Gate, RMSNorm
│   ├── kernel.py                Triton FP8 GEMM, act_quant, weight_dequant
│   ├── generate.py              Distributed inference entrypoint (torchrun)
│   ├── sampler.py               Top-k / top-p / repetition-penalty / streaming
│   ├── convert.py               HuggingFace to Krave weight conversion (6 families)
│   ├── fp8_cast_bf16.py         FP8 to BF16 weight casting utility
│   └── configs/
│       ├── config_16B.json
│       ├── config_236B.json
│       ├── config_671B.json
│       └── config_v3.1.json
└── README.md
```

---

## 9. License

This repository is licensed under the **MIT License**.
Each supported weight family carries its own license. See the HuggingFace model cards linked above.
# Krave-4
