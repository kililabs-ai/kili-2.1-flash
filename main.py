from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("kili")

BANNER = r"""
 ██╗  ██╗██████╗  █████╗ ██╗   ██╗███████╗    ██╗  ██╗
 ██║ ██╔╝██╔══██╗██╔══██╗██║   ██║██╔════╝    ██║  ██║
 █████╔╝ ██████╔╝███████║██║   ██║█████╗      ███████║
 ██╔═██╗ ██╔══██╗██╔══██║╚██╗ ██╔╝██╔══╝      ╚════██║
 ██║  ██╗██║  ██║██║  ██║ ╚████╔╝ ███████╗         ██║
 ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚══════╝         ╚═╝
"""

REPO = "https://github.com/kililabs-ai/KRAVE-4"

SUPPORTED_WEIGHTS = {
    "DeepSeek": {
        "hf_org": "https://huggingface.co/deepseek-ai",
        "license": "MIT",
        "models": [
            {"name": "DeepSeek-V4-Pro",          "params": "1.6T / 49B active",              "type": "MoE",            "context": "1M",       "notes": "Best open-source model; top-tier coding, reasoning & agentic tasks"},
            {"name": "DeepSeek-V4-Flash",         "params": "284B / 13B active",              "type": "MoE",            "context": "1M",       "notes": "Fast, economical; reasoning close to V4-Pro"},
            {"name": "DeepSeek-V3.2-Speciale",    "params": "685B",                           "type": "MoE",            "context": "Long",     "notes": "Gold-medal IMO & IOI 2025; deep-reasoning only, no tool-calling"},
            {"name": "DeepSeek-V3.2",             "params": "685B",                           "type": "MoE",            "context": "Long",     "notes": "GPT-5 level; thinking-with-tools capability"},
            {"name": "DeepSeek-V3",               "params": "685B",                           "type": "MoE",            "context": "128K",     "notes": "Trained in 2.788M H800 GPU-hours"},
        ],
    },
    "Qwen": {
        "hf_org": "https://huggingface.co/Qwen",
        "license": "Apache 2.0",
        "models": [
            {"name": "Qwen3.5-72B",               "params": "72B",                            "type": "Dense",          "context": "262K/1M",  "notes": "Thinking mode by default; strong long-context"},
            {"name": "Qwen3-235B-A22B",           "params": "235B / 22B active",              "type": "MoE",            "context": "128K",     "notes": "Beats o3-mini & Grok-3; trained on 36T tokens"},
            {"name": "Qwen3-32B",                 "params": "32B",                            "type": "Dense",          "context": "128K",     "notes": "Strong reasoning; 119-language support"},
            {"name": "Qwen3-30B-A3B",             "params": "30B / 3B active",                "type": "MoE",            "context": "128K",     "notes": "Beats QwQ-32B at 10x fewer activated parameters"},
            {"name": "Qwen2.5-VL-72B-Instruct",   "params": "72B",                            "type": "Vision-Language","context": "128K",     "notes": "Multimodal: text and image understanding"},
        ],
    },
    "Gemma": {
        "hf_org": "https://huggingface.co/google",
        "license": "Apache 2.0",
        "models": [
            {"name": "gemma-4-31b-it",            "params": "31B",                            "type": "Dense",          "context": "256K",     "notes": "Multimodal; 140+ languages; released Apr 2026"},
            {"name": "gemma-4-26b-a4b-it",        "params": "26B / 4B active",                "type": "MoE",            "context": "256K",     "notes": "Consumer GPU workstation; multimodal"},
            {"name": "gemma-4-e4b-it",            "params": "4B",                             "type": "Dense (edge)",   "context": "128K",     "notes": "Mobile and browser; Per-Layer Embeddings"},
            {"name": "gemma-3-27b-it",            "params": "27B",                            "type": "Dense",          "context": "128K",     "notes": "Beats Gemini 1.5-Pro; text and image"},
            {"name": "gemma-3-12b-it",            "params": "12B",                            "type": "Dense",          "context": "128K",     "notes": "Text and image; strong multilingual"},
        ],
    },
    "LLaMA": {
        "hf_org": "https://huggingface.co/meta-llama",
        "license": "Llama 4 Community",
        "models": [
            {"name": "Llama-4-Scout-17B-16E",     "params": "17B active / ~109B total",       "type": "MoE 16E",        "context": "10M",      "notes": "Fits on 1x H100 (Int4); natively multimodal; industry-leading context"},
            {"name": "Llama-4-Maverick-17B-128E", "params": "17B active / ~400B total",       "type": "MoE 128E",       "context": "128K",     "notes": "Beats GPT-4o and Gemini 2.0 Flash on benchmarks"},
            {"name": "Llama-4-Behemoth",          "params": "288B active",                    "type": "MoE",            "context": "TBD",      "notes": "Teacher model; coming soon"},
            {"name": "Llama-3.3-70B-Instruct",   "params": "70B",                            "type": "Dense",          "context": "128K",     "notes": "Latest Llama 3 generation; text-only"},
        ],
    },
    "Mistral": {
        "hf_org": "https://huggingface.co/mistralai",
        "license": "Apache 2.0 / Mistral",
        "models": [
            {"name": "Mistral-Large-3-675B",      "params": "675B / 41B active",              "type": "MoE",            "context": "256K",     "notes": "Multimodal; released Dec 2025"},
            {"name": "Mistral-Medium-3.5-128B",   "params": "128B",                           "type": "Dense",          "context": "256K",     "notes": "Vision, reasoning, and instruct in one model; Apr 2026"},
            {"name": "Mistral-Small-3.2-24B",     "params": "24B",                            "type": "Dense",          "context": "128K",     "notes": "Multimodal; configurable reasoning depth"},
            {"name": "Magistral-Small-24B",       "params": "24B",                            "type": "Dense",          "context": "128K",     "notes": "Open-source; chain-of-thought reasoning specialist"},
        ],
    },
    "Phi": {
        "hf_org": "https://huggingface.co/microsoft",
        "license": "MIT",
        "models": [
            {"name": "Phi-4-reasoning-plus",      "params": "14B",                            "type": "Dense",          "context": "32K",      "notes": "SFT + RL; longest reasoning traces; highest accuracy in family"},
            {"name": "Phi-4-reasoning",           "params": "14B",                            "type": "Dense",          "context": "32K",      "notes": "Distilled from o3-mini reasoning chains"},
            {"name": "phi-4",                     "params": "14B",                            "type": "Dense",          "context": "16K",      "notes": "Complex math and STEM reasoning"},
            {"name": "Phi-4-multimodal-instruct", "params": "5.6B",                           "type": "Multimodal",     "context": "128K",     "notes": "Speech, vision, and text unified model"},
            {"name": "Phi-4-mini-instruct",       "params": "3.8B",                           "type": "Dense",          "context": "128K",     "notes": "Edge deployment; multilingual; function calling"},
            {"name": "Phi-4-mini-reasoning",      "params": "3.8B",                           "type": "Dense",          "context": "32K",      "notes": "Mobile math reasoning; DeepSeek-R1 distilled"},
        ],
    },
}

INFERENCE_FRAMEWORKS = [
    ("SGLang",        "BF16 / FP8",  "Multi-node tensor parallelism, radix cache"),
    ("LMDeploy",      "FP8 / BF16",  "Offline and online serving, turbomind engine"),
    ("vLLM",          "FP8 / BF16",  "Tensor and pipeline parallelism, paged attention"),
    ("TensorRT-LLM",  "BF16 / INT4", "NVIDIA optimised, inflight batching"),
    ("LightLLM",      "FP8 / BF16",  "Single and multi-node token attention"),
]

ROOT       = Path(__file__).parent
CONFIG_DIR = ROOT / "inference" / "configs"
IS_WINDOWS = platform.system() == "Windows"


def _hr(char: str = "─", width: int = 74) -> str:
    return char * width


def _section(title: str) -> None:
    print()
    print(_hr("═"))
    print(f"  {title}")
    print(_hr("═"))


def _check_import(package: str, required: Optional[str] = None) -> tuple[bool, str]:
    try:
        mod     = __import__(package)
        version = getattr(mod, "__version__", "unknown")
        label   = f"v{version}"
        if required and version != required:
            label += f"  (expected {required})"
        return True, label
    except ImportError:
        hint = f"required: {required}" if required else "optional"
        return False, f"NOT INSTALLED  ({hint})"


def _estimate_vram_gb(config: dict, dtype: str = "bf16") -> float:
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


def cmd_info(_args: argparse.Namespace) -> None:
    print(BANNER)
    print(f"  Repository  : {REPO}")
    print(f"  Architecture: Mixture-of-Experts (MoE) Transformer")
    print(f"  Parameters  : 671B total, 37B activated per token")
    print(f"  Attention   : Multi-head Latent Attention (MLA) + YaRN positional scaling")
    print(f"  Context     : Up to 128 000 tokens (native)")
    print(f"  Precision   : BF16 / FP8 mixed  (Triton block-wise quantisation)")
    print(f"  Platform    : Linux, Windows, macOS")
    print()
    print("  Key techniques:")
    for t in [
        "Multi-head Latent Attention (MLA) — low-rank KV cache compression",
        "Auxiliary-loss-free load balancing — perfectly balanced expert routing",
        "Multi-Token Prediction (MTP) — speculative decoding aligned training",
        "YaRN rotary scaling — context extension beyond pre-training length",
        "FP8 block-wise GEMM via hand-written Triton kernels",
        "Tensor and pipeline parallelism via torch.distributed / NCCL (Linux) / Gloo (Windows)",
    ]:
        print(f"    - {t}")

    print()
    print("  Hardware Requirements:")
    print("    Minimum     : 8x A100 80 GB (BF16) or 4x H100 80 GB (FP8)")
    print("    Recommended : 8x H100 80 GB per node, 2 nodes (BF16)")
    print("    Software    : CUDA 12.x  PyTorch 2.4.1  Triton 3.0.0  NCCL (Linux) / Gloo (Windows)")

    _section("Supported Weight Sources")
    for family, info in SUPPORTED_WEIGHTS.items():
        print(f"\n  [{family}]  {info['license']}  {info['hf_org']}")
        for m in info["models"]:
            print(f"    {m['name']:<44} {m['params']:<28} [{m['type']}, {m['context']}]")
            print(f"      {m['notes']}")

    _section("Compatible Inference Frameworks")
    for name, precision, desc in INFERENCE_FRAMEWORKS:
        print(f"  {name:<20} {precision:<14} {desc}")
    print()


def cmd_check(_args: argparse.Namespace) -> None:
    _section("Dependency Check")

    print(f"  Platform : {platform.system()} {platform.release()}  (Python {platform.python_version()})")
    print()

    required_pkgs = {"transformers": "4.46.3", "safetensors": "0.4.5", "tqdm": None}
    gpu_pkgs      = {"torch": "2.4.1", "triton": "3.0.0"}

    all_ok = True
    for pkg, ver in required_pkgs.items():
        ok, label = _check_import(pkg, ver)
        if not ok:
            all_ok = False
        print(f"  [{'OK ' if ok else 'ERR'}]  {pkg:<22} {label}")

    print()
    for pkg, ver in gpu_pkgs.items():
        ok, label = _check_import(pkg, ver)
        print(f"  [{'OK ' if ok else '---'}]  {pkg:<22} {label}  (GPU node required)")

    try:
        import torch
        cuda_ok      = torch.cuda.is_available()
        device_count = torch.cuda.device_count() if cuda_ok else 0
        print()
        print(f"  CUDA available   : {cuda_ok}")
        if cuda_ok:
            print(f"  GPU count        : {device_count}")
            for i in range(device_count):
                p    = torch.cuda.get_device_properties(i)
                vram = p.total_memory / 1e9
                print(f"    GPU {i}: {p.name}  ({vram:.1f} GB VRAM)")
        else:
            print("  NOTE: CUDA unavailable. Inference requires a multi-GPU node.")
    except ImportError:
        print("\n  PyTorch not installed. Skipping CUDA check.")

    if IS_WINDOWS:
        print()
        print("  Windows detected: NCCL backend unavailable. Gloo will be used for multi-GPU communication.")

    print()
    if all_ok:
        log.info("All required packages present.")
    else:
        log.warning("Missing packages. Run: pip install -r inference/requirements.txt")


def cmd_configs(args: argparse.Namespace) -> None:
    _section("Available Model Configurations")

    if not CONFIG_DIR.is_dir():
        log.error("Config directory not found: %s", CONFIG_DIR)
        sys.exit(1)

    config_files = sorted(CONFIG_DIR.glob("*.json"))
    if not config_files:
        log.warning("No config files found in %s", CONFIG_DIR)
        return

    for path in config_files:
        try:
            cfg = json.loads(path.read_text())
        except Exception as exc:
            log.error("Failed to parse %s: %s", path.name, exc)
            continue

        vram_bf16 = _estimate_vram_gb(cfg, "bf16")
        vram_fp8  = _estimate_vram_gb(cfg, "fp8")
        n_experts = cfg.get("n_routed_experts", 0) + cfg.get("n_shared_experts", 0)
        max_seq   = cfg.get("max_seq_len", cfg.get("original_seq_len", None))
        seq_str   = f"{max_seq:,}" if isinstance(max_seq, int) else str(max_seq or "?")

        print(f"\n  {path.name}")
        print(f"    Layers          : {cfg.get('n_layers', '?')} ({cfg.get('n_dense_layers', '?')} dense + MoE remainder)")
        print(f"    Model dim       : {cfg.get('dim', '?')}")
        print(f"    Attention heads : {cfg.get('n_heads', '?')}")
        print(f"    MoE experts     : {n_experts} total, {cfg.get('n_activated_experts', '?')} activated per token")
        print(f"    Vocab size      : {cfg.get('vocab_size', 0):,}")
        print(f"    Max seq len     : {seq_str}")
        print(f"    Est. VRAM       : BF16 ~{vram_bf16} GB  /  FP8 ~{vram_fp8} GB")

        if args.verbose:
            print(f"    Full config:")
            for k, v in cfg.items():
                print(f"      {k:<28}: {v}")
    print()


def cmd_estimate(args: argparse.Namespace) -> None:
    config_path = Path(args.config)
    if not config_path.exists():
        config_path = CONFIG_DIR / args.config
    if not config_path.exists():
        log.error("Config not found: %s", args.config)
        sys.exit(1)

    cfg       = json.loads(config_path.read_text())
    vram_bf16 = _estimate_vram_gb(cfg, "bf16")
    vram_fp8  = _estimate_vram_gb(cfg, "fp8")
    vram_int8 = round(vram_bf16 * 0.55, 1)

    _section(f"VRAM Estimate — {config_path.name}")
    print(f"\n  Config              : {config_path.name}")
    print(f"  Layers              : {cfg.get('n_layers')}")
    print(f"  Model dim           : {cfg.get('dim')}")
    print()
    print(f"  BF16 (2 B/param)    : ~{vram_bf16:>8.1f} GB")
    print(f"  FP8  (1 B/param)    : ~{vram_fp8:>8.1f} GB")
    print(f"  INT8 (~1.1 B/param) : ~{vram_int8:>8.1f} GB  (estimate)")
    print()

    for label, vram in [("BF16", vram_bf16), ("FP8", vram_fp8)]:
        for gpu_name, gpu_vram in [("H100 80GB", 80), ("A100 80GB", 80), ("A100 40GB", 40)]:
            n = max(1, -(-int(vram) // gpu_vram))
            print(f"  {label} on {gpu_name:<14}: {n} GPU(s) minimum")
        print()


def cmd_run(args: argparse.Namespace) -> None:
    config_path = args.config or str(CONFIG_DIR / "config_671B.json")

    cmd = [
        "torchrun",
        f"--nproc-per-node={args.nproc}",
        str(ROOT / "inference" / "generate.py"),
        "--ckpt-path",           args.ckpt_path,
        "--config",              config_path,
        "--max-new-tokens",      str(args.max_new_tokens),
        "--temperature",         str(args.temperature),
        "--top-k",               str(args.top_k),
        "--top-p",               str(args.top_p),
        "--repetition-penalty",  str(args.repetition_penalty),
    ]
    if args.input_file:
        cmd += ["--input-file", args.input_file]
    else:
        cmd.append("--interactive")
    if args.system_prompt:
        cmd += ["--system-prompt", args.system_prompt]

    log.info("Launching: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


def cmd_convert(args: argparse.Namespace) -> None:
    script = str(ROOT / "inference" / "convert.py")
    cmd = [
        sys.executable, script,
        "--hf-ckpt-path",   args.hf_ckpt_path,
        "--save-path",       args.save_path,
        "--n-experts",       str(args.n_experts),
        "--model-parallel",  str(args.model_parallel),
    ]
    if args.family:
        cmd += ["--family", args.family]

    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


def cmd_train(args: argparse.Namespace) -> None:
    from training.config import TrainConfig, Precision, ParallelMode, OptimizerType, SchedulerType

    config = TrainConfig(
        model_config=args.config or str(CONFIG_DIR / "config_671B.json"),
        output_dir=args.output_dir,
        run_name=args.run_name,
        train_data=args.data.split(","),
        eval_data=args.eval_data,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        precision=Precision(args.precision),
        parallel_mode=ParallelMode(args.parallel),
        optimizer=OptimizerType(args.optimizer),
        scheduler=SchedulerType(args.scheduler),
        gradient_checkpointing=not args.no_grad_ckpt,
        mtp_enabled=args.mtp,
        mtp_depth=args.mtp_depth,
        seed=args.seed,
        resume_from=args.resume,
        weight_family=args.family,
    )
    config.validate()

    log.info("Training config: %s", vars(config))

    import torch
    from model import ModelArgs, Transformer

    cfg_path = Path(config.model_config)
    if not cfg_path.exists():
        cfg_path = CONFIG_DIR / config.model_config
    model_cfg = json.loads(cfg_path.read_text())
    model_args = ModelArgs(**model_cfg)

    with torch.device("meta"):
        model = Transformer(model_args)

    from training.data import TrainDataset, StreamingDataset, build_dataloader
    from training.trainer import KiliTrainer

    if config.streaming:
        dataset = StreamingDataset(config.train_data, max_seq_len=config.max_seq_len)
    else:
        dataset = TrainDataset(config.train_data[0], max_seq_len=config.max_seq_len)

    tokenizer = None
    tokenizer_path = Path(args.tokenizer_path) if args.tokenizer_path else None
    if tokenizer_path and tokenizer_path.exists():
        from tokenizer.core import KiliTokenizer
        tokenizer = KiliTokenizer.load(str(tokenizer_path))
    else:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.ckpt_path or ".")
        except Exception:
            log.warning("No tokenizer found. Using default collation.")

    dataloader = build_dataloader(dataset, tokenizer, config)

    eval_dataloader = None
    if config.eval_data:
        eval_dataset = TrainDataset(config.eval_data, max_seq_len=config.max_seq_len)
        eval_dataloader = build_dataloader(eval_dataset, tokenizer, config, shuffle=False)

    trainer = KiliTrainer(
        model=model,
        config=config,
        train_dataloader=dataloader,
        eval_dataloader=eval_dataloader,
        tokenizer=tokenizer,
    )
    trainer.train()


def cmd_tokenizer(args: argparse.Namespace) -> None:
    from tokenizer.core import KiliTokenizer, TokenizerConfig, TokenizerMode
    from tokenizer.trainer import TokenizerTrainer, TrainerConfig

    if args.action == "train":
        mode = TokenizerMode(args.mode)
        trainer_config = TrainerConfig(
            vocab_size=args.vocab_size,
            min_frequency=args.min_freq,
            mode=mode,
            split_pattern=args.split_pattern,
            chat_template=args.chat_template,
        )
        trainer = TokenizerTrainer(trainer_config)

        for data_path in args.data.split(","):
            path = Path(data_path)
            if path.is_dir():
                trainer.feed_directory(str(path))
            elif path.is_file():
                trainer.feed_file(str(path))
            else:
                log.warning("Data path not found: %s", data_path)

        tokenizer = trainer.train()
        tokenizer.save(args.output)
        log.info("Tokenizer saved to %s (vocab_size=%d)", args.output, tokenizer.vocab_size)
        print(f"\n  Tokenizer trained and saved to: {args.output}")
        print(f"  Vocab size: {tokenizer.vocab_size}")
        print(f"  Mode: {mode.value}")

    elif args.action == "test":
        tokenizer = KiliTokenizer.load(args.path)
        text = args.text or "Hello, this is a test of the Kili tokenizer."
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        print(f"\n  Input:    {text}")
        print(f"  Tokens:   {ids}")
        print(f"  Count:    {len(ids)}")
        print(f"  Decoded:  {decoded}")
        print(f"  Stats:    {tokenizer.get_stats()}")

    elif args.action == "info":
        tokenizer = KiliTokenizer.load(args.path)
        stats = tokenizer.get_stats()
        print(f"\n  Tokenizer Info: {args.path}")
        for k, v in stats.items():
            print(f"    {k:<20}: {v}")


def cmd_align(args: argparse.Namespace) -> None:
    if args.method == "dpo":
        from alignment.dpo import DPOTrainer, DPOConfig
        from training.config import Precision

        dpo_config = DPOConfig(
            beta=args.beta,
            loss_type=args.loss_type,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            output_dir=args.output_dir,
            precision=Precision(args.precision),
        )
        log.info("DPO alignment: %s", vars(dpo_config))
        log.info("DPO training requires model, reference model, and preference dataset.")
        log.info("Use the DPOTrainer API directly for full control.")

    elif args.method == "reward":
        from alignment.reward import RewardTrainer, RewardConfig

        reward_config = RewardConfig(
            learning_rate=args.lr,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            output_dir=args.output_dir,
        )
        log.info("Reward model training: %s", vars(reward_config))
        log.info("Use the RewardTrainer API directly for full control.")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from evaluation.harness import EvalHarness, EvalConfig, EvalTask

    tasks = []
    for task_name in args.tasks.split(","):
        task_name = task_name.strip()
        task = EvalTask(
            name=task_name,
            data_path=args.data,
            metric=args.metric,
            max_seq_len=args.max_seq_len,
            n_samples=args.n_samples,
        )
        tasks.append(task)

    eval_config = EvalConfig(
        tasks=tasks,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        output_dir=args.output_dir,
        device=args.device,
        precision=args.precision,
    )

    log.info("Evaluation config: tasks=%s metric=%s", args.tasks, args.metric)

    import torch
    from model import ModelArgs, Transformer

    cfg_path = Path(args.config) if args.config else CONFIG_DIR / "config_671B.json"
    model_cfg = json.loads(cfg_path.read_text())
    model_args = ModelArgs(**model_cfg)

    tokenizer = None
    tokenizer_path = Path(args.tokenizer_path) if args.tokenizer_path else None
    if tokenizer_path and tokenizer_path.exists():
        from tokenizer.core import KiliTokenizer
        tokenizer = KiliTokenizer.load(str(tokenizer_path))
    else:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.ckpt_path or ".")
        except Exception:
            log.error("No tokenizer available. Provide --tokenizer-path or --ckpt-path.")
            sys.exit(1)

    with torch.device(args.device):
        model = Transformer(model_args)

    if args.ckpt_path:
        from safetensors.torch import load_model
        load_model(model, args.ckpt_path)

    model.eval()
    harness = EvalHarness(model, tokenizer, eval_config)
    results = harness.evaluate()
    print(harness.summary())
    harness.save_results()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kili",
        description="Kili 2.1 Flash — Open-source MoE LLM framework: train, align, evaluate, and deploy frontier models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"  Documentation: {REPO}",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    sub.add_parser("info",    help="Print architecture info and supported model catalogue")
    sub.add_parser("check",   help="Validate dependencies and GPU environment")

    p_cfg = sub.add_parser("configs",  help="List available model configuration files")
    p_cfg.add_argument("-v", "--verbose", action="store_true")

    p_est = sub.add_parser("estimate", help="Estimate VRAM requirements for a model config")
    p_est.add_argument("config")

    p_run = sub.add_parser("run",      help="Launch inference via torchrun")
    p_run.add_argument("--ckpt-path",           required=True)
    p_run.add_argument("--config",              default=None)
    p_run.add_argument("--nproc",               type=int,   default=8)
    p_run.add_argument("--input-file",          default="")
    p_run.add_argument("--max-new-tokens",      type=int,   default=256)
    p_run.add_argument("--temperature",         type=float, default=0.7)
    p_run.add_argument("--top-k",               type=int,   default=50)
    p_run.add_argument("--top-p",               type=float, default=0.9)
    p_run.add_argument("--repetition-penalty",  type=float, default=1.1)
    p_run.add_argument("--system-prompt",       default="")

    p_conv = sub.add_parser("convert",  help="Convert HuggingFace weights to Kili format")
    p_conv.add_argument("--hf-ckpt-path",   required=True)
    p_conv.add_argument("--save-path",       required=True)
    p_conv.add_argument("--n-experts",       type=int, default=0)
    p_conv.add_argument("--model-parallel",  type=int, required=True)
    p_conv.add_argument("--family", choices=["deepseek", "qwen", "llama", "gemma", "mistral", "phi"], default=None)

    p_train = sub.add_parser("train", help="Train a frontier LLM from scratch or fine-tune")
    p_train.add_argument("--config",          default=None)
    p_train.add_argument("--data",            required=True)
    p_train.add_argument("--eval-data",       default=None)
    p_train.add_argument("--output-dir",      default="./checkpoints")
    p_train.add_argument("--run-name",        default="kili_run")
    p_train.add_argument("--ckpt-path",       default=None)
    p_train.add_argument("--tokenizer-path",  default=None)
    p_train.add_argument("--max-seq-len",     type=int, default=4096)
    p_train.add_argument("--batch-size",      type=int, default=1)
    p_train.add_argument("--grad-accum",      type=int, default=32)
    p_train.add_argument("--max-steps",       type=int, default=100000)
    p_train.add_argument("--warmup-steps",    type=int, default=2000)
    p_train.add_argument("--lr",              type=float, default=3e-4)
    p_train.add_argument("--weight-decay",    type=float, default=0.1)
    p_train.add_argument("--max-grad-norm",   type=float, default=1.0)
    p_train.add_argument("--precision",       default="bf16", choices=["bf16", "fp16", "fp32", "fp8"])
    p_train.add_argument("--parallel",        default="fsdp", choices=["none", "ddp", "fsdp", "tensor", "pipeline", "full_3d"])
    p_train.add_argument("--optimizer",       default="adamw", choices=["adamw", "lion", "adafactor", "sgd"])
    p_train.add_argument("--scheduler",       default="cosine", choices=["cosine", "linear", "constant", "wsd", "one_cycle", "inverse_sqrt"])
    p_train.add_argument("--no-grad-ckpt",    action="store_true")
    p_train.add_argument("--mtp",             action="store_true")
    p_train.add_argument("--mtp-depth",       type=int, default=2)
    p_train.add_argument("--seed",            type=int, default=42)
    p_train.add_argument("--resume",          default=None)
    p_train.add_argument("--family",          default=None)

    p_tok = sub.add_parser("tokenizer", help="Train, test, or inspect a Kili tokenizer")
    tok_sub = p_tok.add_subparsers(dest="action", metavar="<action>")
    tok_sub.required = True

    p_tok_train = tok_sub.add_parser("train", help="Train a new tokenizer on data")
    p_tok_train.add_argument("--data",            required=True)
    p_tok_train.add_argument("--output",          default="./tokenizer_output")
    p_tok_train.add_argument("--vocab-size",      type=int, default=128000)
    p_tok_train.add_argument("--min-freq",        type=int, default=2)
    p_tok_train.add_argument("--mode",            default="bpe", choices=["bpe", "unigram", "hybrid"])
    p_tok_train.add_argument("--split-pattern",   default="gpt4")
    p_tok_train.add_argument("--chat-template",   default="chatml")

    p_tok_test = tok_sub.add_parser("test", help="Test a trained tokenizer")
    p_tok_test.add_argument("--path",   required=True)
    p_tok_test.add_argument("--text",   default=None)

    p_tok_info = tok_sub.add_parser("info", help="Show tokenizer stats")
    p_tok_info.add_argument("--path",   required=True)

    p_align = sub.add_parser("align", help="Alignment training (DPO, reward model)")
    p_align.add_argument("--method",          default="dpo", choices=["dpo", "reward"])
    p_align.add_argument("--beta",            type=float, default=0.1)
    p_align.add_argument("--loss-type",       default="sigmoid", choices=["sigmoid", "hinge", "ipo"])
    p_align.add_argument("--lr",              type=float, default=5e-7)
    p_align.add_argument("--batch-size",      type=int, default=4)
    p_align.add_argument("--max-steps",       type=int, default=10000)
    p_align.add_argument("--warmup-steps",    type=int, default=100)
    p_align.add_argument("--output-dir",      default="./align_checkpoints")
    p_align.add_argument("--precision",       default="bf16")

    p_eval = sub.add_parser("evaluate", help="Evaluate model on benchmarks")
    p_eval.add_argument("--tasks",            required=True)
    p_eval.add_argument("--data",             default=None)
    p_eval.add_argument("--config",           default=None)
    p_eval.add_argument("--ckpt-path",        default=None)
    p_eval.add_argument("--tokenizer-path",   default=None)
    p_eval.add_argument("--metric",           default="perplexity", choices=["perplexity", "accuracy", "bleu", "rouge", "generation", "classification"])
    p_eval.add_argument("--max-seq-len",      type=int, default=4096)
    p_eval.add_argument("--batch-size",       type=int, default=8)
    p_eval.add_argument("--n-samples",        type=int, default=0)
    p_eval.add_argument("--output-dir",       default="./eval_results")
    p_eval.add_argument("--device",           default="cuda")
    p_eval.add_argument("--precision",        default="bf16")

    return parser


COMMAND_MAP = {
    "info":      cmd_info,
    "check":     cmd_check,
    "configs":   cmd_configs,
    "estimate":  cmd_estimate,
    "run":       cmd_run,
    "convert":   cmd_convert,
    "train":     cmd_train,
    "tokenizer": cmd_tokenizer,
    "align":     cmd_align,
    "evaluate":  cmd_evaluate,
}


def main() -> None:
    parser  = build_parser()
    args    = parser.parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    handler = COMMAND_MAP.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)
    handler(args)


if __name__ == "__main__":
    main()
