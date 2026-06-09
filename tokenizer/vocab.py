from __future__ import annotations

import json
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Iterator


SPECIAL_TOKENS_DEFAULT = {
    "<|pad|>": 0,
    "<|unk|>": 1,
    "<|bos|>": 2,
    "<|eos|>": 3,
    "<|sep|>": 4,
    "<|cls|>": 5,
    "<|mask|>": 6,
    "<|system|>": 7,
    "<|user|>": 8,
    "<|assistant|>": 9,
    "<|tool_call|>": 10,
    "<|tool_result|>": 11,
    "<|thinking|>": 12,
    "<|/thinking|>": 13,
    "<|code|>": 14,
    "<|/code|>": 15,
}


@dataclass
class Vocab:
    token_to_id: Dict[str, int] = field(default_factory=dict)
    id_to_token: Dict[int, str] = field(default_factory=dict)
    merges: List[Tuple[str, str]] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)
    special_tokens: Dict[str, int] = field(default_factory=dict)
    byte_fallback: bool = True

    def __post_init__(self):
        if not self.special_tokens:
            self.special_tokens = dict(SPECIAL_TOKENS_DEFAULT)
            for token, idx in self.special_tokens.items():
                self.token_to_id[token] = idx
                self.id_to_token[idx] = token

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.special_tokens.get("<|pad|>", 0)

    @property
    def unk_id(self) -> int:
        return self.special_tokens.get("<|unk|>", 1)

    @property
    def bos_id(self) -> int:
        return self.special_tokens.get("<|bos|>", 2)

    @property
    def eos_id(self) -> int:
        return self.special_tokens.get("<|eos|>", 3)

    def add_token(self, token: str, score: float = 0.0) -> int:
        if token in self.token_to_id:
            return self.token_to_id[token]
        idx = len(self.token_to_id)
        self.token_to_id[token] = idx
        self.id_to_token[idx] = token
        if score != 0.0:
            self.scores[token] = score
        return idx

    def add_merge(self, a: str, b: str) -> None:
        self.merges.append((a, b))

    def contains(self, token: str) -> bool:
        return token in self.token_to_id

    def encode_token(self, token: str) -> int:
        if token in self.token_to_id:
            return self.token_to_id[token]
        if self.byte_fallback:
            return self.unk_id
        return self.unk_id

    def decode_token(self, idx: int) -> str:
        return self.id_to_token.get(idx, "<|unk|>")

    def save(self, path: str) -> None:
        out = {
            "version": "kili-vocab-v1",
            "size": self.size,
            "byte_fallback": self.byte_fallback,
            "special_tokens": self.special_tokens,
            "tokens": [
                {
                    "id": idx,
                    "token": token,
                    "score": self.scores.get(token, 0.0),
                }
                for token, idx in sorted(self.token_to_id.items(), key=lambda x: x[1])
            ],
            "merges": [f"{a} {b}" for a, b in self.merges],
        }
        Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path: str) -> "Vocab":
        data = json.loads(Path(path).read_text())
        vocab = cls(byte_fallback=data.get("byte_fallback", True))
        vocab.special_tokens = data.get("special_tokens", {})
        vocab.token_to_id = {}
        vocab.id_to_token = {}
        vocab.scores = {}
        for entry in data["tokens"]:
            token = entry["token"]
            idx = entry["id"]
            score = entry.get("score", 0.0)
            vocab.token_to_id[token] = idx
            vocab.id_to_token[idx] = token
            if score != 0.0:
                vocab.scores[token] = score
        vocab.merges = []
        for merge_str in data.get("merges", []):
            parts = merge_str.split(" ", 1)
            if len(parts) == 2:
                vocab.merges.append((parts[0], parts[1]))
        return vocab

    def save_binary(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(b"KRVT")
            f.write(struct.pack("<I", 1))
            f.write(struct.pack("<I", self.size))
            f.write(struct.pack("<I", len(self.merges)))
            f.write(struct.pack("<B", int(self.byte_fallback)))
            for idx in range(self.size):
                token = self.id_to_token.get(idx, "")
                token_bytes = token.encode("utf-8")
                score = self.scores.get(token, 0.0)
                is_special = token in self.special_tokens
                f.write(struct.pack("<I", len(token_bytes)))
                f.write(token_bytes)
                f.write(struct.pack("<f", score))
                f.write(struct.pack("<B", int(is_special)))
            for a, b in self.merges:
                a_bytes = a.encode("utf-8")
                b_bytes = b.encode("utf-8")
                f.write(struct.pack("<I", len(a_bytes)))
                f.write(a_bytes)
                f.write(struct.pack("<I", len(b_bytes)))
                f.write(b_bytes)

    @classmethod
    def load_binary(cls, path: str) -> "Vocab":
        vocab = cls()
        vocab.token_to_id = {}
        vocab.id_to_token = {}
        vocab.special_tokens = {}
        vocab.scores = {}
        vocab.merges = []
        with open(path, "rb") as f:
            magic = f.read(4)
            assert magic == b"KRVT", f"Invalid vocab file magic: {magic}"
            version = struct.unpack("<I", f.read(4))[0]
            assert version == 1
            n_tokens = struct.unpack("<I", f.read(4))[0]
            n_merges = struct.unpack("<I", f.read(4))[0]
            vocab.byte_fallback = bool(struct.unpack("<B", f.read(1))[0])
            for idx in range(n_tokens):
                token_len = struct.unpack("<I", f.read(4))[0]
                token = f.read(token_len).decode("utf-8")
                score = struct.unpack("<f", f.read(4))[0]
                is_special = bool(struct.unpack("<B", f.read(1))[0])
                vocab.token_to_id[token] = idx
                vocab.id_to_token[idx] = token
                if score != 0.0:
                    vocab.scores[token] = score
                if is_special:
                    vocab.special_tokens[token] = idx
            for _ in range(n_merges):
                a_len = struct.unpack("<I", f.read(4))[0]
                a = f.read(a_len).decode("utf-8")
                b_len = struct.unpack("<I", f.read(4))[0]
                b = f.read(b_len).decode("utf-8")
                vocab.merges.append((a, b))
        return vocab


class VocabBuilder:
    def __init__(
        self,
        target_size: int = 128000,
        min_frequency: int = 2,
        byte_fallback: bool = True,
        special_tokens: Optional[Dict[str, int]] = None,
    ):
        self.target_size = target_size
        self.min_frequency = min_frequency
        self.byte_fallback = byte_fallback
        self.special_tokens = special_tokens or dict(SPECIAL_TOKENS_DEFAULT)
        self._char_freqs: Counter = Counter()
        self._pair_freqs: Counter = Counter()
        self._word_freqs: Counter = Counter()

    def feed_text(self, text: str) -> None:
        for ch in text:
            self._char_freqs[ch] += 1
        words = text.split()
        for word in words:
            self._word_freqs[word] += 1

    def feed_file(self, path: str, chunk_size: int = 1024 * 1024) -> None:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                self.feed_text(chunk)

    def build_base_vocab(self) -> Vocab:
        vocab = Vocab(byte_fallback=self.byte_fallback)
        vocab.special_tokens = dict(self.special_tokens)
        vocab.token_to_id = {}
        vocab.id_to_token = {}

        for token, idx in self.special_tokens.items():
            vocab.token_to_id[token] = idx
            vocab.id_to_token[idx] = token

        if self.byte_fallback:
            start = len(self.special_tokens)
            for byte_val in range(256):
                token = f"<0x{byte_val:02X}>"
                idx = start + byte_val
                vocab.token_to_id[token] = idx
                vocab.id_to_token[idx] = token

        for ch, freq in self._char_freqs.most_common():
            if freq < self.min_frequency:
                break
            if ch not in vocab.token_to_id:
                vocab.add_token(ch)

        return vocab

    def get_char_coverage(self, threshold: float = 0.9995) -> Set[str]:
        total = sum(self._char_freqs.values())
        covered = 0
        chars: Set[str] = set()
        for ch, freq in self._char_freqs.most_common():
            chars.add(ch)
            covered += freq
            if covered / total >= threshold:
                break
        return chars
