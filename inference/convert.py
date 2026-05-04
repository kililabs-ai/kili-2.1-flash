from __future__ import annotations

import logging
import os
import shutil
from argparse import ArgumentParser
from glob import glob
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from safetensors.torch import safe_open, save_file
from tqdm import tqdm, trange

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")

_COMMON: Dict[str, Tuple[str, Optional[int]]] = {
    "embed_tokens":             ("embed",     0),
    "input_layernorm":          ("attn_norm", None),
    "post_attention_layernorm": ("ffn_norm",  None),
    "norm":                     ("norm",      None),
    "lm_head":                  ("head",      0),
    "scale":                    ("scale",     None),
    "gate_proj":                ("w1",        0),
    "down_proj":                ("w2",        1),
    "up_proj":                  ("w3",        0),
}

FAMILY_MAPPINGS: Dict[str, Dict[str, Tuple[str, Optional[int]]]] = {
    "deepseek": {
        **_COMMON,
        "q_proj":                    ("wq",     0),
        "q_a_proj":                  ("wq_a",   None),
        "q_a_layernorm":             ("q_norm", None),
        "q_b_proj":                  ("wq_b",   0),
        "kv_a_proj_with_mqa":        ("wkv_a",  None),
        "kv_a_layernorm":            ("kv_norm",None),
        "kv_b_proj":                 ("wkv_b",  0),
        "o_proj":                    ("wo",     1),
        "gate":                      ("gate",   None),
        "weight_scale_inv":          ("scale",  None),
        "e_score_correction_bias":   ("bias",   None),
    },
    "qwen": {
        **_COMMON,
        "q_proj":   ("wq",     0),
        "k_proj":   ("wk",     0),
        "v_proj":   ("wv",     0),
        "o_proj":   ("wo",     1),
        "gate":     ("gate",   None),
        "q_norm":   ("q_norm", None),
        "k_norm":   ("k_norm", None),
    },
    "llama": {
        **_COMMON,
        "q_proj":               ("wq",   0),
        "k_proj":               ("wk",   0),
        "v_proj":               ("wv",   0),
        "o_proj":               ("wo",   1),
        "router":               ("gate", None),
        "feed_forward.experts": ("experts", None),
    },
    "gemma": {
        **_COMMON,
        "q_proj":                     ("wq",             0),
        "k_proj":                     ("wk",             0),
        "v_proj":                     ("wv",             0),
        "o_proj":                     ("wo",             1),
        "router":                     ("gate",           None),
        "pre_feedforward_layernorm":  ("ffn_pre_norm",   None),
        "post_feedforward_layernorm": ("ffn_post_norm",  None),
    },
    "mistral": {
        **_COMMON,
        "q_proj": ("wq",   0),
        "k_proj": ("wk",   0),
        "v_proj": ("wv",   0),
        "o_proj": ("wo",   1),
        "router": ("gate", None),
    },
    "phi": {
        **_COMMON,
        "q_proj":          ("wq",       0),
        "k_proj":          ("wk",       0),
        "v_proj":          ("wv",       0),
        "out_proj":        ("wo",       1),
        "fc1":             ("w1",       0),
        "fc2":             ("w2",       1),
        "layernorm":       ("attn_norm",None),
        "final_layernorm": ("norm",     None),
    },
}

_FAMILY_SIGNATURES: Dict[str, list[str]] = {
    "deepseek": ["kv_a_proj_with_mqa", "q_a_layernorm", "e_score_correction_bias"],
    "qwen":     ["q_norm", "k_norm", "mlp.shared_expert"],
    "llama":    ["feed_forward.experts", "Llama", "llama"],
    "gemma":    ["pre_feedforward_layernorm", "gemma", "Gemma"],
    "mistral":  ["sliding_window", "mistral", "Mistral"],
    "phi":      ["phi", "Phi", "fc1", "fc2"],
}


def detect_family(key_sample: list[str]) -> str:
    text = " ".join(key_sample)
    for family, signatures in _FAMILY_SIGNATURES.items():
        if any(sig in text for sig in signatures):
            log.info("Auto-detected weight family: %s", family)
            return family
    log.warning("Could not auto-detect weight family. Defaulting to 'deepseek'.")
    return "deepseek"


def _remap_key(name: str, mapping: Dict[str, Tuple[str, Optional[int]]]) -> Tuple[str, Optional[int]]:
    if name.startswith("model."):
        name = name[len("model."):]
    name = name.replace("self_attn",         "attn")
    name = name.replace("mlp",               "ffn")
    name = name.replace("weight_scale_inv",  "scale")
    name = name.replace("e_score_correction_bias", "bias")
    key  = name.split(".")[-2]
    if key not in mapping:
        raise KeyError(f"Key fragment '{key}' not in mapping. Full name: '{name}'. Check --family.")
    new_key, dim = mapping[key]
    return name.replace(key, new_key), dim


def main(
    hf_ckpt_path:  str,
    save_path:     str,
    n_experts:     int,
    mp:            int,
    family:        Optional[str]       = None,
    skip_layers:   Optional[list[str]] = None,
) -> None:
    torch.set_num_threads(8)
    skip_layers = skip_layers or []
    hf_path     = Path(hf_ckpt_path)
    out_path    = Path(save_path)
    out_path.mkdir(parents=True, exist_ok=True)

    safetensor_files = sorted(glob(str(hf_path / "*.safetensors")))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {hf_ckpt_path}")

    log.info("Found %d shard(s) in %s", len(safetensor_files), hf_ckpt_path)

    if family is None:
        with safe_open(safetensor_files[0], framework="pt", device="cpu") as f:
            key_sample = list(f.keys())[:30]
        family = detect_family(key_sample)
    elif family not in FAMILY_MAPPINGS:
        raise ValueError(f"Unknown family '{family}'. Choose from: {list(FAMILY_MAPPINGS)}")

    log.info("Weight family: %s", family)
    mapping         = FAMILY_MAPPINGS[family]
    n_local_experts = max(1, n_experts // mp)
    state_dicts: list[dict] = [{} for _ in range(mp)]
    errors: list[str]       = []

    for file_path in tqdm(safetensor_files, desc="Converting shards", unit="shard"):
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if any(skip in name for skip in skip_layers):
                    continue
                param: torch.Tensor = f.get_tensor(name)
                try:
                    new_name, dim = _remap_key(name, mapping)
                except KeyError as exc:
                    errors.append(str(exc))
                    continue

                for i in range(mp):
                    if "experts" in new_name and "shared_experts" not in new_name:
                        try:
                            expert_idx = int(new_name.split(".")[-3])
                        except (ValueError, IndexError):
                            state_dicts[i][new_name] = param
                            continue
                        lo, hi = i * n_local_experts, (i + 1) * n_local_experts
                        if not (lo <= expert_idx < hi):
                            continue
                        state_dicts[i][new_name] = param.contiguous()
                    elif dim is not None:
                        if param.size(dim) % mp != 0:
                            errors.append(f"Cannot split '{new_name}' along dim {dim}: size {param.size(dim)} not divisible by mp={mp}")
                            continue
                        shard = param.size(dim) // mp
                        state_dicts[i][new_name] = param.narrow(dim, i * shard, shard).contiguous()
                    else:
                        state_dicts[i][new_name] = param

    if errors:
        log.warning("%d key-mapping error(s):", len(errors))
        for e in errors[:20]:
            log.warning("  %s", e)
        if len(errors) > 20:
            log.warning("  ... and %d more.", len(errors) - 20)

    log.info("Writing %d output shard(s) to %s", mp, out_path)
    for i in trange(mp, desc="Saving shards", unit="shard"):
        out_file = out_path / f"model{i}-mp{mp}.safetensors"
        save_file(state_dicts[i], str(out_file))
        log.info("  Saved %s  (%d tensors)", out_file.name, len(state_dicts[i]))

    token_files = (
        glob(str(hf_path / "*token*")) +
        glob(str(hf_path / "tokenizer*")) +
        glob(str(hf_path / "special_tokens*"))
    )
    for src in set(token_files):
        dst = out_path / Path(src).name
        if not dst.exists():
            shutil.copyfile(src, dst)
            log.info("Copied: %s", Path(src).name)

    log.info("Conversion complete. Output: %s", out_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Convert HuggingFace weights to Krave tensor-parallel format.")
    parser.add_argument("--hf-ckpt-path",   type=str, required=True)
    parser.add_argument("--save-path",       type=str, required=True)
    parser.add_argument("--n-experts",       type=int, default=0)
    parser.add_argument("--model-parallel",  type=int, required=True)
    parser.add_argument("--family",          type=str, default=None, choices=list(FAMILY_MAPPINGS))
    parser.add_argument("--skip-layer",      type=str, action="append", default=[], dest="skip_layers")
    args = parser.parse_args()

    if args.n_experts > 0:
        assert args.n_experts % args.model_parallel == 0, (
            f"--n-experts ({args.n_experts}) must be divisible by --model-parallel ({args.model_parallel})"
        )

    main(
        hf_ckpt_path = args.hf_ckpt_path,
        save_path    = args.save_path,
        n_experts    = args.n_experts,
        mp           = args.model_parallel,
        family       = args.family,
        skip_layers  = args.skip_layers,
    )
