from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Any

import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader

log = logging.getLogger(__name__)


class TrainDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        max_seq_len: int = 4096,
        format: str = "jsonl",
        text_key: str = "text",
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.max_seq_len = max_seq_len
        self.text_key = text_key
        self.samples: List[str] = []
        self._load(data_path, format)
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(self.samples)

    def _load(self, data_path: str, format: str) -> None:
        path = Path(data_path)

        if path.is_file():
            files = [path]
        else:
            exts = {
                "jsonl": [".jsonl", ".json"],
                "txt": [".txt"],
                "parquet": [".parquet"],
            }
            valid_exts = exts.get(format, [".jsonl", ".json", ".txt"])
            files = sorted(f for ext in valid_exts for f in path.rglob(f"*{ext}"))

        for filepath in files:
            self._load_file(filepath, format)

        log.info("Loaded %d samples from %s", len(self.samples), data_path)

    def _load_file(self, filepath: Path, format: str) -> None:
        if format == "jsonl" or filepath.suffix in (".jsonl", ".json"):
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        text = obj.get(self.text_key, "")
                        if text:
                            self.samples.append(text)
                    except json.JSONDecodeError:
                        continue
        elif format == "txt" or filepath.suffix == ".txt":
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
                chunks = self._chunk_text(text, self.max_seq_len * 4)
                self.samples.extend(chunks)

    def _chunk_text(self, text: str, chunk_chars: int) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_chars, len(text))
            if end < len(text):
                nl = text.rfind("\n", start, end)
                if nl > start:
                    end = nl + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end
        return chunks

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> str:
        return self.samples[idx]


class StreamingDataset(IterableDataset):
    def __init__(
        self,
        data_paths: List[str],
        max_seq_len: int = 4096,
        format: str = "jsonl",
        text_key: str = "text",
        seed: int = 42,
        buffer_size: int = 10000,
    ):
        self.data_paths = data_paths
        self.max_seq_len = max_seq_len
        self.format = format
        self.text_key = text_key
        self.seed = seed
        self.buffer_size = buffer_size

    def _file_iterator(self) -> Iterator[str]:
        rng = random.Random(self.seed)
        paths = list(self.data_paths)
        rng.shuffle(paths)

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            n_workers = worker_info.num_workers
            worker_id = worker_info.id
            paths = [p for i, p in enumerate(paths) if i % n_workers == worker_id]

        for data_path in paths:
            path = Path(data_path)
            if path.is_file():
                files = [path]
            else:
                files = sorted(path.rglob("*.*"))

            for filepath in files:
                if filepath.suffix not in (".jsonl", ".json", ".txt"):
                    continue
                try:
                    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            if filepath.suffix in (".jsonl", ".json"):
                                try:
                                    obj = json.loads(line)
                                    text = obj.get(self.text_key, "")
                                    if text:
                                        yield text
                                except json.JSONDecodeError:
                                    continue
                            else:
                                yield line
                except Exception as exc:
                    log.warning("Error reading %s: %s", filepath, exc)

    def __iter__(self) -> Iterator[str]:
        buffer: List[str] = []
        rng = random.Random(self.seed)

        for text in self._file_iterator():
            buffer.append(text)
            if len(buffer) >= self.buffer_size:
                rng.shuffle(buffer)
                for item in buffer:
                    yield item
                buffer.clear()

        if buffer:
            rng.shuffle(buffer)
            for item in buffer:
                yield item


class Collator:
    def __init__(
        self,
        tokenizer: Any,
        max_seq_len: int = 4096,
        pad_id: int = 0,
        dynamic_padding: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id
        self.dynamic_padding = dynamic_padding

    def __call__(self, batch: List[str]) -> Dict[str, torch.Tensor]:
        encoded = []
        for text in batch:
            if hasattr(self.tokenizer, "encode"):
                ids = self.tokenizer.encode(text)
            else:
                ids = self.tokenizer(text, add_special_tokens=True)["input_ids"]
            ids = ids[: self.max_seq_len]
            encoded.append(ids)

        if self.dynamic_padding:
            max_len = max(len(ids) for ids in encoded)
        else:
            max_len = self.max_seq_len

        input_ids = torch.full((len(encoded), max_len), self.pad_id, dtype=torch.long)
        labels = torch.full((len(encoded), max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros(len(encoded), max_len, dtype=torch.bool)

        for i, ids in enumerate(encoded):
            seq_len = len(ids)
            input_ids[i, :seq_len] = torch.tensor(ids, dtype=torch.long)
            labels[i, : seq_len - 1] = torch.tensor(ids[1:], dtype=torch.long)
            attention_mask[i, :seq_len] = True

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


def build_dataloader(
    dataset: Dataset,
    tokenizer: Any,
    config: Any,
    shuffle: bool = True,
) -> DataLoader:
    collator = Collator(
        tokenizer=tokenizer,
        max_seq_len=config.max_seq_len,
        pad_id=getattr(tokenizer, "pad_id", 0),
    )

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle if not isinstance(dataset, IterableDataset) else False,
        collate_fn=collator,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True,
    )
