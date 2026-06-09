from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def cross_entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    vocab_size = logits.size(-1)
    logits = logits.view(-1, vocab_size)
    labels = labels.view(-1)

    ce = F.cross_entropy(
        logits,
        labels,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        reduction="mean",
    )

    if z_loss_weight > 0.0:
        log_z = torch.logsumexp(logits, dim=-1)
        z_loss = z_loss_weight * (log_z ** 2).mean()
        ce = ce + z_loss

    return ce


def mtp_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    depth: int = 2,
    mtp_weight: float = 0.3,
    ignore_index: int = -100,
) -> torch.Tensor:
    bsz, seqlen = input_ids.size()
    logits = model(input_ids, start_pos=0)

    primary_loss = cross_entropy_loss(
        logits.unsqueeze(1).expand(-1, seqlen - 1, -1) if logits.dim() == 2 else logits[:, :-1],
        labels[:, 1:] if labels.size(1) > 1 else labels,
        ignore_index=ignore_index,
    )

    if depth <= 1 or mtp_weight <= 0:
        return primary_loss

    aux_losses = []
    for d in range(1, depth):
        if seqlen - d - 1 < 1:
            break
        shifted_labels = labels[:, d + 1:] if labels.size(1) > d + 1 else labels[:, -1:]
        shifted_logits = logits.unsqueeze(1) if logits.dim() == 2 else logits[:, : seqlen - d - 1]
        aux = cross_entropy_loss(shifted_logits, shifted_labels, ignore_index=ignore_index)
        aux_losses.append(aux)

    if aux_losses:
        avg_aux = sum(aux_losses) / len(aux_losses)
        total = primary_loss + mtp_weight * avg_aux
    else:
        total = primary_loss

    return total


def kl_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction=reduction, log_target=False)
    return kl * (temperature ** 2)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.5,
    temperature: float = 2.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    ce = cross_entropy_loss(student_logits, labels, ignore_index=ignore_index)
    kl = kl_divergence_loss(student_logits, teacher_logits, temperature=temperature)
    return alpha * kl + (1 - alpha) * ce


def load_balancing_loss(
    gate_logits: torch.Tensor,
    expert_indices: torch.Tensor,
    n_experts: int,
    top_k: int,
) -> torch.Tensor:
    bsz_seq = gate_logits.size(0)
    probs = F.softmax(gate_logits, dim=-1)
    avg_probs = probs.mean(dim=0)
    freq = torch.zeros(n_experts, device=gate_logits.device)
    for k in range(top_k):
        expert_ids = expert_indices[:, k]
        freq.scatter_add_(0, expert_ids, torch.ones_like(expert_ids, dtype=torch.float))
    freq = freq / (bsz_seq * top_k)
    return (avg_probs * freq).sum() * n_experts
