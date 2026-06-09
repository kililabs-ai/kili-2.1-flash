from __future__ import annotations

import json
import logging
import os
import platform
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
import torch.distributed as dist

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")

IS_WINDOWS = platform.system() == "Windows"


def _dist_backend() -> str:
    return "gloo" if IS_WINDOWS else "nccl"


def _setup_distributed() -> tuple[int, int, int]:
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank       = int(os.getenv("RANK",       "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))

    if world_size > 1:
        backend = _dist_backend()
        dist.init_process_group(backend=backend)
        log.info("Distributed: rank %d / %d  local_rank=%d  backend=%s", rank, world_size, local_rank, backend)

    return world_size, rank, local_rank


def _teardown_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def _broadcast_prompt(prompt: str, world_size: int) -> str:
    if world_size == 1:
        return prompt
    obj = [prompt]
    dist.broadcast_object_list(obj, src=0)
    return obj[0]


def main(
    ckpt_path:          str,
    config:             str,
    input_file:         str   = "",
    interactive:        bool  = True,
    max_new_tokens:     int   = 256,
    temperature:        float = 0.7,
    top_k:              int   = 50,
    top_p:              float = 0.9,
    repetition_penalty: float = 1.1,
    system_prompt:      str   = "",
) -> None:
    world_size, rank, local_rank = _setup_distributed()

    _print = print if rank == 0 else (lambda *_, **__: None)
    _log   = log.info if rank == 0 else (lambda *_, **__: None)

    torch.cuda.set_device(local_rank)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    torch.manual_seed(965)

    config_path = Path(config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open() as fh:
        args = ModelArgs(**json.load(fh))
    _log("Config: %d layers, dim=%d", args.n_layers, args.dim)

    _log("Building model architecture...")
    with torch.device("cuda"):
        model = Transformer(args)

    _log("Loading tokenizer from %s", ckpt_path)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)

    _log("Running architecture warm-up pass...")
    _dummy        = tokenizer.encode("Kili")
    _dummy_tokens = torch.tensor([_dummy], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        model.forward(_dummy_tokens, 0)

    weight_file = Path(ckpt_path) / f"model{rank}-mp{world_size}.safetensors"
    if not weight_file.exists():
        raise FileNotFoundError(
            f"Weight file not found: {weight_file}\n"
            f"Run convert.py to generate weights from a HuggingFace checkpoint."
        )
    _log("Loading weights: %s", weight_file)
    load_model(model, str(weight_file))
    model.eval()
    _log("Model ready.")

    sample_kwargs = dict(
        max_new_tokens     = max_new_tokens,
        eos_id             = tokenizer.eos_token_id,
        temperature        = temperature,
        top_k              = top_k,
        top_p              = top_p,
        repetition_penalty = repetition_penalty,
    )

    def _generate(messages: list[dict]) -> str:
        prompt_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        out           = sample_tokens(model, [prompt_tokens], **sample_kwargs)
        return tokenizer.decode(out[0], skip_special_tokens=True)

    if interactive:
        messages: list[dict] = []
        if system_prompt and rank == 0:
            messages.append({"role": "system", "content": system_prompt})

        _print("\n  Kili 2.1 Flash — Interactive Inference")
        _print("  Commands: /exit  /clear  /tokens  /help")
        _print("  " + "─" * 60 + "\n")

        total_tokens = 0

        while True:
            if rank == 0:
                try:
                    prompt = input(">>> ").strip()
                except (EOFError, KeyboardInterrupt):
                    _print("\n  Ended.")
                    break
            else:
                prompt = ""

            prompt = _broadcast_prompt(prompt, world_size)

            if not prompt:
                continue
            if prompt == "/exit":
                _print("  Goodbye.")
                break
            if prompt == "/clear":
                messages.clear()
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                _print("  [Conversation cleared]\n")
                continue
            if prompt == "/tokens":
                _print(f"  Tokens generated this session: {total_tokens}\n")
                continue
            if prompt == "/help":
                _print("  /exit   quit")
                _print("  /clear  reset conversation history")
                _print("  /tokens show generation count")
                _print()
                continue

            messages.append({"role": "user", "content": prompt})
            reply  = _generate(messages)
            messages.append({"role": "assistant", "content": reply})
            total_tokens += len(tokenizer.encode(reply))
            _print(f"\n{reply}\n")

    else:
        if not input_file:
            raise ValueError("--input-file is required when not in interactive mode.")

        input_path = Path(input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        prompts = [line.strip() for line in input_path.read_text().splitlines() if line.strip()]

        if not prompts:
            raise ValueError(f"No prompts found in {input_file}")

        if len(prompts) > args.max_batch_size:
            raise ValueError(f"Prompt count ({len(prompts)}) exceeds max_batch_size ({args.max_batch_size}).")

        _log("Processing %d prompt(s)...", len(prompts))

        all_tokens = [
            tokenizer.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True)
            for p in prompts
        ]

        completions_tokens = sample_tokens(model, all_tokens, **sample_kwargs)
        completions        = tokenizer.batch_decode(completions_tokens, skip_special_tokens=True)

        for i, (prompt, completion) in enumerate(zip(prompts, completions)):
            _print(f"[{i+1}/{len(prompts)}] Prompt   : {prompt}")
            _print(f"[{i+1}/{len(prompts)}] Completion: {completion}")
            _print()

    _teardown_distributed(world_size)


if __name__ == "__main__":
    from safetensors.torch import load_model
    from transformers import AutoTokenizer
    from model import ModelArgs, Transformer
    from sampler import sample_tokens

    parser = ArgumentParser(description="Kili 2.1 Flash — distributed inference entrypoint")
    parser.add_argument("--ckpt-path",          type=str,   required=True)
    parser.add_argument("--config",             type=str,   required=True)
    parser.add_argument("--input-file",         type=str,   default="")
    parser.add_argument("--interactive",        action="store_true")
    parser.add_argument("--max-new-tokens",     type=int,   default=256)
    parser.add_argument("--temperature",        type=float, default=0.7)
    parser.add_argument("--top-k",              type=int,   default=50)
    parser.add_argument("--top-p",              type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--system-prompt",      type=str,   default="")
    a = parser.parse_args()

    if not a.input_file and not a.interactive:
        parser.error("Specify --interactive or --input-file.")

    main(
        ckpt_path          = a.ckpt_path,
        config             = a.config,
        input_file         = a.input_file,
        interactive        = a.interactive,
        max_new_tokens     = a.max_new_tokens,
        temperature        = a.temperature,
        top_k              = a.top_k,
        top_p              = a.top_p,
        repetition_penalty = a.repetition_penalty,
        system_prompt      = a.system_prompt,
    )
