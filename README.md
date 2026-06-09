# Kili 2.1 Flash

Open-source MoE LLM framework for training, aligning, evaluating, and deploying frontier language models.

## Architecture

- **Parameters**: 671B total / 37B activated per token (MoE)
- **Attention**: Multi-head Latent Attention (MLA) with YaRN positional scaling
- **Context**: Up to 128K tokens native
- **Precision**: BF16 / FP8 mixed (Triton block-wise quantization)
- **Training**: Full pre-training, fine-tuning, DPO alignment, reward modeling
- **Tokenizer**: Custom BPE/Unigram/Hybrid tokenizer with 128K+ vocab

## Modules

### Inference (`inference/`)
MoE Transformer inference with multi-GPU tensor parallelism, FP8 Triton kernels, and streaming generation.

### Tokenizer (`tokenizer/`)
State-of-the-art tokenizer framework:
- **BPE**, **Unigram**, and **Hybrid** modes
- GPT-4 split pattern with Unicode normalization (NFKC/NFC/NFD/NFKD)
- CJK character splitting, byte fallback, 128K+ vocab support
- Chat template support (ChatML, Kili native)
- Binary serialization for fast loading
- Train from raw text, files, directories, or iterators

### Training (`training/`)
Full pre-training and fine-tuning pipeline:
- **Optimizers**: AdamW, Lion, Adafactor, SGD with weight decay separation
- **Schedulers**: Cosine, Linear, WSD, Inverse Sqrt, OneCycle, Constant
- **Parallelism**: DDP, FSDP, Tensor Parallel, Pipeline Parallel, 3D Parallel
- **Mixed precision**: BF16, FP16, FP8, FP32
- **Gradient checkpointing** and **activation offloading**
- **Multi-Token Prediction** (MTP) training objective
- **Streaming datasets** for large-scale pre-training
- **Checkpoint management** with rotation, best/latest symlinks, safetensors export

### Scaling (`scaling/`)
Big model infrastructure:
- Tensor/Pipeline/Data/Expert parallel group initialization
- `TensorParallelLinear` and `PipelineStage` modules
- Memory estimation and tracking
- CPU offloading with async prefetch streams
- NVMe offloading for parameter overflow
- Activation checkpoint wrappers

### Alignment (`alignment/`)
Post-training alignment:
- **DPO** (Direct Preference Optimization) with sigmoid, hinge, and IPO loss variants
- **Reward modeling** with configurable backbone freezing/unfreezing
- Reference-free DPO support
- Label smoothing

### Evaluation (`evaluation/`)
Comprehensive evaluation harness:
- **Perplexity**, **BLEU**, **ROUGE-L**, **exact match**, **F1**, **accuracy**
- Bits-per-byte, pass@k, tokens-per-second metrics
- Generation and classification evaluation modes
- JSON result export

### Engine (`engine.py`)
High-level inference API with batch generation, streaming, interactive chat, and VRAM estimation.

## Supported Weight Families

| Family   | Models                                          | License    |
|----------|------------------------------------------------|------------|
| DeepSeek | V4-Pro, V4-Flash, V3.2-Speciale, V3.2, V3     | MIT        |
| Qwen     | Qwen3.5-72B, Qwen3-235B, Qwen3-32B, Qwen3-30B | Apache 2.0 |
| Gemma    | Gemma 4 (31B, 26B-MoE, 4B), Gemma 3           | Apache 2.0 |
| LLaMA    | Llama 4 Scout, Maverick, Behemoth, 3.3-70B     | Community  |
| Mistral  | Large-675B, Medium-128B, Small-24B, Magistral  | Apache 2.0 |
| Phi      | Phi-4 reasoning, multimodal, mini              | MIT        |

## Quick Start

### Info & Environment Check
```bash
python main.py info
python main.py check
```

### Train a Tokenizer
```bash
python main.py tokenizer train --data ./corpus --output ./my_tokenizer --vocab-size 128000 --mode bpe
python main.py tokenizer test --path ./my_tokenizer --text "Hello world"
python main.py tokenizer info --path ./my_tokenizer
```

### Convert Weights
```bash
python main.py convert --hf-ckpt-path /path/to/hf --save-path /path/to/output --model-parallel 8 --family deepseek
```

### Train a Model
```bash
python main.py train \
    --data ./data/train \
    --config config_671B.json \
    --output-dir ./checkpoints \
    --batch-size 1 \
    --grad-accum 32 \
    --lr 3e-4 \
    --max-steps 100000 \
    --precision bf16 \
    --parallel fsdp \
    --optimizer adamw \
    --scheduler cosine \
    --mtp
```

### Multi-GPU Training
```bash
torchrun --nproc-per-node=8 main.py train \
    --data ./data/train \
    --parallel fsdp \
    --precision bf16 \
    --batch-size 1 \
    --grad-accum 64
```

### Alignment (DPO)
```bash
python main.py align --method dpo --beta 0.1 --loss-type sigmoid --lr 5e-7 --max-steps 10000
```

### Evaluate
```bash
python main.py evaluate --tasks perplexity_test --data ./eval_data --metric perplexity --ckpt-path ./checkpoints/best
```

### Run Inference
```bash
python main.py run --ckpt-path /path/to/weights --nproc 8
```

### Python API

```python
from engine import KiliEngine, GenerationConfig

engine = KiliEngine(
    ckpt_path="/path/to/weights",
    config="inference/configs/config_671B.json",
    weight_family="deepseek",
)
response = engine.generate("Explain quantum computing")

for chunk in engine.stream("Write a poem about AI"):
    print(chunk, end="", flush=True)
```

```python
from tokenizer.core import KiliTokenizer
from tokenizer.trainer import TokenizerTrainer, TrainerConfig

trainer = TokenizerTrainer(TrainerConfig(vocab_size=128000, mode=TokenizerMode.BPE))
trainer.feed_directory("./corpus")
tokenizer = trainer.train()
tokenizer.save("./my_tokenizer")

ids = tokenizer.encode("Hello, world!")
text = tokenizer.decode(ids)
```

```python
from training.trainer import KiliTrainer
from training.config import TrainConfig

config = TrainConfig(
    train_data=["./data"],
    max_steps=50000,
    learning_rate=3e-4,
    precision=Precision.BF16,
    parallel_mode=ParallelMode.FSDP,
    mtp_enabled=True,
)
trainer = KiliTrainer(model, config, dataloader)
trainer.train()
```

## Hardware Requirements

| Setup               | VRAM         | Notes                        |
|---------------------|-------------|------------------------------|
| Minimum             | 8x A100 80GB | BF16 inference              |
| Recommended         | 8x H100 80GB | FP8 training + inference    |
| Full pre-training   | 2+ nodes     | 16x H100 80GB, FSDP/3D     |

## Project Structure

```
Kili 2.1 Flash/
├── main.py                 CLI entry point
├── engine.py               High-level inference API
├── inference/
│   ├── model.py            MoE Transformer architecture
│   ├── kernel.py           FP8 Triton GEMM kernels
│   ├── generate.py         Generation loop
│   ├── sampler.py          Sampling strategies
│   ├── convert.py          Weight conversion
│   └── configs/            Model configuration JSONs
├── tokenizer/
│   ├── core.py             KiliTokenizer (BPE/Unigram/Hybrid)
│   ├── trainer.py          TokenizerTrainer
│   ├── vocab.py            Vocabulary with binary serialization
│   └── normalizer.py       Unicode normalization pipeline
├── training/
│   ├── trainer.py          KiliTrainer (distributed training loop)
│   ├── config.py           TrainConfig dataclass
│   ├── optimizer.py        AdamW, Lion, Adafactor, SGD
│   ├── scheduler.py        Cosine, WSD, InverseSqrt, etc.
│   ├── data.py             Dataset, streaming, collation
│   ├── loss.py             CE, MTP, KL, distillation, load balancing
│   └── checkpoint.py       Checkpoint manager with safetensors export
├── scaling/
│   ├── parallel.py         TP/PP/DP/EP group init, TensorParallelLinear
│   ├── memory.py           Memory tracking, estimation, grad checkpointing
│   └── offload.py          CPU/NVMe offloading with async prefetch
├── alignment/
│   ├── dpo.py              DPO trainer (sigmoid/hinge/IPO)
│   └── reward.py           Reward model and trainer
├── evaluation/
│   ├── harness.py          EvalHarness with perplexity/generation/classification
│   └── metrics.py          BLEU, ROUGE-L, F1, exact match, pass@k, BPB
└── requirements.txt
```

## License

MIT
