from __future__ import annotations

from typing import Generator, List

import torch
import torch.nn.functional as F


def _apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        return logits
    return logits / max(temperature, 1e-8)


def _apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, top_k)
    return logits.masked_fill(logits < values[..., -1, None], float("-inf"))


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    probs                        = F.softmax(logits, dim=-1)
    sorted_probs, sorted_idx     = torch.sort(probs, descending=True, dim=-1)
    cumulative                   = torch.cumsum(sorted_probs, dim=-1)
    remove_mask                  = (cumulative - sorted_probs) >= top_p
    sorted_probs[remove_mask]    = 0.0
    filtered                     = torch.zeros_like(probs)
    filtered.scatter_(-1, sorted_idx, sorted_probs)
    filtered                     = filtered.log()
    filtered[filtered == float("-inf")] = float("-inf")
    return filtered


def _apply_repetition_penalty(logits: torch.Tensor, input_ids: torch.Tensor, penalty: float) -> torch.Tensor:
    if penalty == 1.0 or input_ids.numel() == 0:
        return logits
    unique_ids = input_ids.unique()
    score      = logits.gather(-1, unique_ids.unsqueeze(0).expand(logits.size(0), -1))
    score      = torch.where(score < 0, score * penalty, score / penalty)
    logits.scatter_(-1, unique_ids.unsqueeze(0).expand(logits.size(0), -1), score)
    return logits


def _sample_token(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits.float(), dim=-1)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


@torch.inference_mode()
def sample_tokens(
    model:              "torch.nn.Module",
    prompt_tokens:      List[List[int]],
    max_new_tokens:     int,
    eos_id:             int,
    temperature:        float = 1.0,
    top_k:              int   = 50,
    top_p:              float = 0.9,
    repetition_penalty: float = 1.1,
) -> List[List[int]]:
    prompt_lens = [len(t) for t in prompt_tokens]
    max_prompt  = max(prompt_lens)

    assert max_prompt <= model.max_seq_len, f"Prompt length {max_prompt} exceeds model.max_seq_len={model.max_seq_len}"

    total_len   = min(model.max_seq_len, max_new_tokens + max_prompt)
    bsz         = len(prompt_tokens)
    tokens      = torch.full((bsz, total_len), fill_value=-1, dtype=torch.long, device="cuda")

    for i, t in enumerate(prompt_tokens):
        tokens[i, : len(t)] = torch.tensor(t, dtype=torch.long, device="cuda")

    prompt_mask = tokens != -1
    finished    = torch.zeros(bsz, dtype=torch.bool, device="cuda")
    prev_pos    = 0

    for cur_pos in range(min(prompt_lens), total_len):
        logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)

        if repetition_penalty != 1.0:
            logits = _apply_repetition_penalty(logits, tokens[:, :cur_pos].flatten(), repetition_penalty)

        logits     = _apply_temperature(logits, temperature)
        logits     = _apply_top_k(logits, top_k)
        logits     = _apply_top_p(logits, top_p)
        next_token = _sample_token(logits, temperature)
        next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
        tokens[:, cur_pos] = next_token

        finished |= (~prompt_mask[:, cur_pos]) & (next_token == eos_id)
        prev_pos  = cur_pos

        if finished.all():
            break

    completions = []
    for i, toks in enumerate(tokens.tolist()):
        gen = toks[prompt_lens[i] : prompt_lens[i] + max_new_tokens]
        if eos_id in gen:
            gen = gen[: gen.index(eos_id)]
        completions.append(gen)

    return completions


@torch.inference_mode()
def stream_tokens(
    model:              "torch.nn.Module",
    prompt_tokens:      List[int],
    max_new_tokens:     int,
    eos_id:             int,
    temperature:        float = 1.0,
    top_k:              int   = 50,
    top_p:              float = 0.9,
    repetition_penalty: float = 1.1,
) -> Generator[int, None, None]:
    prompt_len = len(prompt_tokens)
    assert prompt_len <= model.max_seq_len, f"Prompt length {prompt_len} exceeds model.max_seq_len={model.max_seq_len}"

    total_len = min(model.max_seq_len, max_new_tokens + prompt_len)
    tokens    = torch.full((1, total_len), -1, dtype=torch.long, device="cuda")
    tokens[0, :prompt_len] = torch.tensor(prompt_tokens, dtype=torch.long, device="cuda")

    generated = 0
    prev_pos  = 0

    for cur_pos in range(prompt_len, total_len):
        logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)

        if repetition_penalty != 1.0:
            logits = _apply_repetition_penalty(logits, tokens[0, :cur_pos], repetition_penalty)

        logits     = _apply_temperature(logits, temperature)
        logits     = _apply_top_k(logits, top_k)
        logits     = _apply_top_p(logits, top_p)
        next_token = _sample_token(logits, temperature).item()

        tokens[0, cur_pos] = next_token
        generated += 1
        prev_pos   = cur_pos

        if next_token == eos_id or generated >= max_new_tokens:
            return

        yield next_token
