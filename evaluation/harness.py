from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluation.metrics import (
    perplexity,
    accuracy,
    bleu_corpus,
    rouge_l,
    exact_match,
    f1_score,
    bits_per_byte,
    tokens_per_second,
)

log = logging.getLogger(__name__)


@dataclass
class EvalResult:
    task: str
    metrics: Dict[str, float]
    n_samples: int
    elapsed_seconds: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalTask:
    name: str
    data_path: Optional[str] = None
    metric: str = "perplexity"
    n_samples: int = 0
    max_seq_len: int = 4096
    few_shot: int = 0
    text_key: str = "text"
    label_key: str = "label"
    prompt_template: Optional[str] = None


@dataclass
class EvalConfig:
    tasks: List[EvalTask] = field(default_factory=list)
    batch_size: int = 8
    max_seq_len: int = 4096
    output_dir: str = "./eval_results"
    device: str = "cuda"
    precision: str = "bf16"
    seed: int = 42


class EvalHarness:
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: Optional[EvalConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or EvalConfig()
        self._results: List[EvalResult] = []

    def _load_data(self, task: EvalTask) -> List[Dict]:
        if task.data_path is None:
            return []

        path = Path(task.data_path)
        samples = []

        if path.is_file():
            files = [path]
        else:
            files = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.json"))

        for filepath in files:
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        samples.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        if task.n_samples > 0:
            samples = samples[: task.n_samples]

        return samples

    @torch.no_grad()
    def _eval_perplexity(self, task: EvalTask) -> EvalResult:
        data = self._load_data(task)
        device = self.config.device
        losses = []
        t0 = time.perf_counter()
        total_tokens = 0

        for sample in data:
            text = sample.get(task.text_key, "")
            if not text:
                continue

            ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
            ids = ids[: task.max_seq_len]
            input_tensor = torch.tensor([ids], device=device)

            logits = self.model(input_tensor, start_pos=0)

            if logits.dim() == 3:
                shift_logits = logits[:, :-1].contiguous()
                shift_labels = input_tensor[:, 1:].contiguous()
            else:
                shift_logits = logits.unsqueeze(0)
                shift_labels = input_tensor[:, -1:]

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="mean",
            )
            losses.append(loss.item())
            total_tokens += len(ids)

        elapsed = time.perf_counter() - t0
        ppl = perplexity(losses)
        avg_loss = sum(losses) / max(len(losses), 1)

        return EvalResult(
            task=task.name,
            metrics={
                "perplexity": ppl,
                "loss": avg_loss,
                "bits_per_byte": bits_per_byte(avg_loss),
                "tokens_per_second": tokens_per_second(total_tokens, elapsed),
            },
            n_samples=len(losses),
            elapsed_seconds=elapsed,
        )

    @torch.no_grad()
    def _eval_generation(self, task: EvalTask) -> EvalResult:
        data = self._load_data(task)
        device = self.config.device
        predictions = []
        references = []
        t0 = time.perf_counter()

        for sample in data:
            prompt = sample.get("prompt", sample.get(task.text_key, ""))
            reference = sample.get("reference", sample.get(task.label_key, ""))
            if not prompt:
                continue

            ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
            ids = ids[: task.max_seq_len // 2]
            input_tensor = torch.tensor([ids], device=device)

            generated = []
            for _ in range(min(256, task.max_seq_len - len(ids))):
                logits = self.model(input_tensor, start_pos=0)
                if logits.dim() == 3:
                    next_logits = logits[:, -1]
                else:
                    next_logits = logits

                next_id = next_logits.argmax(dim=-1).item()
                if next_id == self.tokenizer.eos_id:
                    break
                generated.append(next_id)
                input_tensor = torch.cat([
                    input_tensor,
                    torch.tensor([[next_id]], device=device),
                ], dim=1)

            pred_text = self.tokenizer.decode(generated)
            predictions.append(pred_text)
            references.append(reference)

        elapsed = time.perf_counter() - t0

        metrics = {}
        if references and references[0]:
            metrics["bleu"] = bleu_corpus(predictions, references)
            rouge_scores = [rouge_l(p, r) for p, r in zip(predictions, references)]
            metrics["rouge_l_f1"] = sum(s["f1"] for s in rouge_scores) / max(len(rouge_scores), 1)
            metrics["exact_match"] = exact_match(predictions, references)
            metrics["f1"] = sum(f1_score(p, r) for p, r in zip(predictions, references)) / max(len(predictions), 1)

        return EvalResult(
            task=task.name,
            metrics=metrics,
            n_samples=len(predictions),
            elapsed_seconds=elapsed,
        )

    @torch.no_grad()
    def _eval_classification(self, task: EvalTask) -> EvalResult:
        data = self._load_data(task)
        device = self.config.device
        preds = []
        labels = []
        t0 = time.perf_counter()

        for sample in data:
            text = sample.get(task.text_key, "")
            label = sample.get(task.label_key, None)
            choices = sample.get("choices", [])

            if not text or label is None:
                continue

            ids = self.tokenizer.encode(text, add_bos=True, add_eos=False)
            ids = ids[: task.max_seq_len]
            input_tensor = torch.tensor([ids], device=device)

            logits = self.model(input_tensor, start_pos=0)
            if logits.dim() == 3:
                last_logits = logits[:, -1]
            else:
                last_logits = logits

            if choices:
                choice_ids = [self.tokenizer.encode(c, add_bos=False, add_eos=False) for c in choices]
                choice_scores = []
                for cids in choice_ids:
                    if cids:
                        score = last_logits[0, cids[0]].item()
                    else:
                        score = float("-inf")
                    choice_scores.append(score)
                pred = choice_scores.index(max(choice_scores))
            else:
                pred = last_logits.argmax(dim=-1).item()

            preds.append(pred)
            labels.append(label)

        elapsed = time.perf_counter() - t0

        return EvalResult(
            task=task.name,
            metrics={"accuracy": accuracy(preds, labels)},
            n_samples=len(preds),
            elapsed_seconds=elapsed,
        )

    def evaluate(self, task: Optional[EvalTask] = None, tasks: Optional[List[EvalTask]] = None) -> List[EvalResult]:
        task_list = tasks or self.config.tasks
        if task is not None:
            task_list = [task]

        self.model.eval()
        device = self.config.device
        if torch.cuda.is_available() and device == "cuda":
            self.model.to(device)

        results = []
        for t in task_list:
            log.info("Evaluating: %s (metric=%s)", t.name, t.metric)

            if t.metric == "perplexity":
                result = self._eval_perplexity(t)
            elif t.metric in ("bleu", "rouge", "generation"):
                result = self._eval_generation(t)
            elif t.metric in ("accuracy", "classification"):
                result = self._eval_classification(t)
            else:
                result = self._eval_perplexity(t)

            results.append(result)
            log.info("  %s: %s (%d samples, %.1fs)",
                     t.name, result.metrics, result.n_samples, result.elapsed_seconds)

        self._results.extend(results)
        return results

    def save_results(self, path: Optional[str] = None) -> str:
        output_dir = Path(path or self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "eval_results.json"
        data = []
        for r in self._results:
            data.append({
                "task": r.task,
                "metrics": r.metrics,
                "n_samples": r.n_samples,
                "elapsed_seconds": r.elapsed_seconds,
                "metadata": r.metadata,
            })

        output_file.write_text(json.dumps(data, indent=2))
        log.info("Saved evaluation results to %s", output_file)
        return str(output_file)

    def summary(self) -> str:
        lines = ["=== Evaluation Summary ==="]
        for r in self._results:
            metrics_str = "  ".join(f"{k}={v:.4f}" for k, v in r.metrics.items())
            lines.append(f"  {r.task}: {metrics_str} (n={r.n_samples})")
        return "\n".join(lines)
