from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional, Sequence, Tuple


def perplexity(losses: Sequence[float]) -> float:
    if not losses:
        return float("inf")
    avg_loss = sum(losses) / len(losses)
    return math.exp(min(avg_loss, 100))


def accuracy(predictions: Sequence, references: Sequence) -> float:
    if not predictions:
        return 0.0
    correct = sum(1 for p, r in zip(predictions, references) if p == r)
    return correct / len(predictions)


def top_k_accuracy(logits_list: List, labels: List[int], k: int = 5) -> float:
    correct = 0
    for logits, label in zip(logits_list, labels):
        if isinstance(logits, list):
            top_indices = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)[:k]
        else:
            top_indices = logits.topk(k).indices.tolist()
        if label in top_indices:
            correct += 1
    return correct / max(len(labels), 1)


def exact_match(predictions: Sequence[str], references: Sequence[str], normalize: bool = True) -> float:
    if not predictions:
        return 0.0
    correct = 0
    for pred, ref in zip(predictions, references):
        p = pred.strip().lower() if normalize else pred
        r = ref.strip().lower() if normalize else ref
        if p == r:
            correct += 1
    return correct / len(predictions)


def _ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu(
    prediction: str,
    reference: str,
    max_n: int = 4,
    smooth: bool = True,
) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    scores = []
    for n in range(1, max_n + 1):
        pred_ngrams = _ngrams(pred_tokens, n)
        ref_ngrams = _ngrams(ref_tokens, n)

        clipped = sum(min(pred_ngrams[ng], ref_ngrams[ng]) for ng in pred_ngrams)
        total = sum(pred_ngrams.values())

        if total == 0:
            if smooth:
                scores.append(1.0 / (len(pred_tokens) + 1))
            else:
                return 0.0
        else:
            precision = clipped / total
            if precision == 0 and smooth:
                precision = 1.0 / (total + 1)
            scores.append(precision)

    log_avg = sum(math.log(max(s, 1e-10)) for s in scores) / len(scores)

    bp = 1.0
    if len(pred_tokens) < len(ref_tokens):
        bp = math.exp(1 - len(ref_tokens) / max(len(pred_tokens), 1))

    return bp * math.exp(log_avg)


def bleu_corpus(
    predictions: List[str],
    references: List[str],
    max_n: int = 4,
) -> float:
    if not predictions:
        return 0.0
    scores = [bleu(p, r, max_n=max_n) for p, r in zip(predictions, references)]
    return sum(scores) / len(scores)


def _lcs_length(x: List[str], y: List[str]) -> int:
    m, n = len(x), len(y)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(curr[j - 1], prev[j])
        prev = curr
    return prev[n]


def rouge_l(prediction: str, reference: str) -> dict:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens) if pred_tokens else 0.0
    recall = lcs / len(ref_tokens) if ref_tokens else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def f1_score(prediction: str, reference: str) -> float:
    pred_tokens = set(prediction.lower().split())
    ref_tokens = set(reference.lower().split())

    if not pred_tokens or not ref_tokens:
        return 0.0

    common = pred_tokens & ref_tokens
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(range(n - c, n - c - k, -1)) / math.prod(range(n, n - k, -1))


def bits_per_byte(cross_entropy_loss: float, vocab_size: int = 128000) -> float:
    return cross_entropy_loss / math.log(2)


def tokens_per_second(n_tokens: int, elapsed_seconds: float) -> float:
    if elapsed_seconds <= 0:
        return 0.0
    return n_tokens / elapsed_seconds
