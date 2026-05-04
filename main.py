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
log = logging.getLogger("krave")

BANNER = r"""
 ██╗  ██╗██████╗  █████╗ ██╗   ██╗███████╗    ██╗  ██╗
 ██║ ██╔╝██╔══██╗██╔══██╗██║   ██║██╔════╝    ██║  ██║
 █████╔╝ ██████╔╝███████║██║   ██║█████╗      ███████║
 ██╔═██╗ ██╔══██╗██╔══██║╚██╗ ██╔╝██╔══╝      ╚════██║
 ██║  ██╗██║  ██║██║  ██║ ╚████╔╝ ███████╗         ██║
 ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚══════╝         ╚═╝
"""

REPO = "https://github.com/kraveorg/krave-4"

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="krave",
        description="Krave 4 — Open-source MoE LLM inference stack",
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

    p_conv = sub.add_parser("convert",  help="Convert HuggingFace weights to Krave format")
    p_conv.add_argument("--hf-ckpt-path",   required=True)
    p_conv.add_argument("--save-path",       required=True)
    p_conv.add_argument("--n-experts",       type=int, default=0)
    p_conv.add_argument("--model-parallel",  type=int, required=True)
    p_conv.add_argument("--family", choices=["deepseek", "qwen", "llama", "gemma", "mistral", "phi"], default=None)

    return parser


COMMAND_MAP = {
    "info":     cmd_info,
    "check":    cmd_check,
    "configs":  cmd_configs,
    "estimate": cmd_estimate,
    "run":      cmd_run,
    "convert":  cmd_convert,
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
