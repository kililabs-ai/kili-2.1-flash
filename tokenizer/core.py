from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import math

from tokenizer.normalizer import Normalizer, NormalizerConfig
from tokenizer.vocab import Vocab, VocabBuilder, SPECIAL_TOKENS_DEFAULT


class TokenizerMode(Enum):
    BPE = "bpe"
    UNIGRAM = "unigram"
    HYBRID = "hybrid"


_GPT4_SPLIT_RE = re.compile(
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

_BYTE_SPLIT_RE = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)|[^\r\n\w]?\w+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]|\s+"""
)


@dataclass
class TokenizerConfig:
    mode: TokenizerMode = TokenizerMode.BPE
    vocab_size: int = 128000
    max_token_length: int = 64
    byte_fallback: bool = True
    split_pattern: str = "gpt4"
    add_bos: bool = True
    add_eos: bool = True
    pad_to_multiple: int = 1
    normalizer_config: Optional[NormalizerConfig] = None
    chat_template: str = "chatml"


def _get_split_pattern(name: str) -> re.Pattern:
    if name == "gpt4":
        return _GPT4_SPLIT_RE
    elif name == "byte":
        return _BYTE_SPLIT_RE
    else:
        return re.compile(name)


class KiliTokenizer:
    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
        self.vocab = Vocab(byte_fallback=self.config.byte_fallback)
        self.normalizer = Normalizer(self.config.normalizer_config)
        self._split_re = _get_split_pattern(self.config.split_pattern)
        self._merge_ranks: Dict[Tuple[str, str], int] = {}
        self._unigram_scores: Dict[str, float] = {}
        self._cache: Dict[str, List[int]] = {}
        self._max_cache_size = 500000
        self._compiled = False

    @property
    def vocab_size(self) -> int:
        return self.vocab.size

    @property
    def bos_id(self) -> int:
        return self.vocab.bos_id

    @property
    def eos_id(self) -> int:
        return self.vocab.eos_id

    @property
    def pad_id(self) -> int:
        return self.vocab.pad_id

    def compile(self) -> None:
        self._merge_ranks = {}
        for rank, (a, b) in enumerate(self.vocab.merges):
            self._merge_ranks[(a, b)] = rank
        self._unigram_scores = dict(self.vocab.scores)
        self._cache = {}
        self._compiled = True

    def _pre_tokenize(self, text: str) -> List[str]:
        return self._split_re.findall(text)

    def _bpe_encode_word(self, word: str) -> List[str]:
        if len(word) <= 1:
            return [word] if word else []

        symbols = list(word)

        while len(symbols) > 1:
            best_pair = None
            best_rank = float("inf")
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self._merge_ranks.get(pair, float("inf"))
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None or best_rank == float("inf"):
                break

            merged = best_pair[0] + best_pair[1]
            new_symbols = []
            i = 0
            while i < len(symbols):
                if (
                    i < len(symbols) - 1
                    and symbols[i] == best_pair[0]
                    and symbols[i + 1] == best_pair[1]
                ):
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        return symbols

    def _unigram_encode_word(self, word: str) -> List[str]:
        n = len(word)
        if n == 0:
            return []
        if n == 1:
            return [word]

        best_score = [float("-inf")] * (n + 1)
        best_split = [0] * (n + 1)
        best_score[0] = 0.0

        for end in range(1, n + 1):
            for start in range(max(0, end - self.config.max_token_length), end):
                substr = word[start:end]
                score = self._unigram_scores.get(substr, None)
                if score is None:
                    if len(substr) == 1:
                        score = -10.0
                    else:
                        continue
                candidate = best_score[start] + score
                if candidate > best_score[end]:
                    best_score[end] = candidate
                    best_split[end] = start

        if best_score[n] == float("-inf"):
            return list(word)

        tokens = []
        pos = n
        while pos > 0:
            start = best_split[pos]
            tokens.append(word[start:pos])
            pos = start
        tokens.reverse()
        return tokens

    def _encode_word(self, word: str) -> List[str]:
        if self.config.mode == TokenizerMode.BPE:
            return self._bpe_encode_word(word)
        elif self.config.mode == TokenizerMode.UNIGRAM:
            return self._unigram_encode_word(word)
        else:
            bpe_tokens = self._bpe_encode_word(word)
            result = []
            for token in bpe_tokens:
                if token in self.vocab.token_to_id:
                    result.append(token)
                else:
                    result.extend(self._unigram_encode_word(token))
            return result

    def _tokens_to_ids(self, tokens: List[str]) -> List[int]:
        ids = []
        for token in tokens:
            if token in self.vocab.token_to_id:
                ids.append(self.vocab.token_to_id[token])
            elif self.config.byte_fallback:
                for byte_val in token.encode("utf-8"):
                    byte_token = f"<0x{byte_val:02X}>"
                    if byte_token in self.vocab.token_to_id:
                        ids.append(self.vocab.token_to_id[byte_token])
                    else:
                        ids.append(self.vocab.unk_id)
            else:
                ids.append(self.vocab.unk_id)
        return ids

    def encode(
        self,
        text: str,
        add_bos: Optional[bool] = None,
        add_eos: Optional[bool] = None,
    ) -> List[int]:
        if not self._compiled:
            self.compile()

        if text in self._cache:
            ids = self._cache[text]
        else:
            normalized = self.normalizer(text)
            words = self._pre_tokenize(normalized)
            all_tokens: List[str] = []
            for word in words:
                all_tokens.extend(self._encode_word(word))
            ids = self._tokens_to_ids(all_tokens)

            if len(self._cache) < self._max_cache_size:
                self._cache[text] = ids

        use_bos = add_bos if add_bos is not None else self.config.add_bos
        use_eos = add_eos if add_eos is not None else self.config.add_eos

        result = []
        if use_bos:
            result.append(self.bos_id)
        result.extend(ids)
        if use_eos:
            result.append(self.eos_id)
        return result

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        special_ids = set(self.vocab.special_tokens.values()) if skip_special else set()
        byte_buffer: List[int] = []
        text_parts: List[str] = []

        def _flush_bytes():
            if byte_buffer:
                try:
                    text_parts.append(bytes(byte_buffer).decode("utf-8", errors="replace"))
                except Exception:
                    text_parts.append("".join(chr(b) for b in byte_buffer))
                byte_buffer.clear()

        for idx in ids:
            if idx in special_ids:
                _flush_bytes()
                continue
            token = self.vocab.decode_token(idx)
            if token.startswith("<0x") and token.endswith(">") and len(token) == 6:
                try:
                    byte_val = int(token[3:5], 16)
                    byte_buffer.append(byte_val)
                    continue
                except ValueError:
                    pass
            _flush_bytes()
            text_parts.append(token)

        _flush_bytes()
        result = "".join(text_parts)
        if result.startswith(" "):
            result = result[1:]
        return result

    def encode_batch(
        self,
        texts: List[str],
        add_bos: Optional[bool] = None,
        add_eos: Optional[bool] = None,
        pad: bool = False,
        max_length: Optional[int] = None,
    ) -> List[List[int]]:
        encoded = [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

        if max_length is not None:
            encoded = [ids[:max_length] for ids in encoded]

        if pad:
            max_len = max(len(ids) for ids in encoded) if encoded else 0
            if self.config.pad_to_multiple > 1:
                max_len = (
                    (max_len + self.config.pad_to_multiple - 1)
                    // self.config.pad_to_multiple
                    * self.config.pad_to_multiple
                )
            encoded = [
                ids + [self.pad_id] * (max_len - len(ids)) for ids in encoded
            ]

        return encoded

    def decode_batch(self, id_lists: List[List[int]], skip_special: bool = True) -> List[str]:
        return [self.decode(ids, skip_special=skip_special) for ids in id_lists]

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        tokenize: bool = True,
    ) -> Union[str, List[int]]:
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if self.config.chat_template == "chatml":
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            elif self.config.chat_template == "kili":
                role_token = f"<|{role}|>"
                parts.append(f"{role_token}\n{content}\n")
            else:
                parts.append(f"[{role}]: {content}\n")

        if add_generation_prompt:
            if self.config.chat_template == "chatml":
                parts.append("<|im_start|>assistant\n")
            elif self.config.chat_template == "kili":
                parts.append("<|assistant|>\n")
            else:
                parts.append("[assistant]: ")

        text = "".join(parts)
        if tokenize:
            return self.encode(text)
        return text

    def token_to_id(self, token: str) -> int:
        return self.vocab.encode_token(token)

    def id_to_token(self, idx: int) -> str:
        return self.vocab.decode_token(idx)

    def save(self, directory: str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        config_data = {
            "mode": self.config.mode.value,
            "vocab_size": self.vocab.size,
            "max_token_length": self.config.max_token_length,
            "byte_fallback": self.config.byte_fallback,
            "split_pattern": self.config.split_pattern,
            "add_bos": self.config.add_bos,
            "add_eos": self.config.add_eos,
            "pad_to_multiple": self.config.pad_to_multiple,
            "chat_template": self.config.chat_template,
        }

        if self.config.normalizer_config:
            nc = self.config.normalizer_config
            config_data["normalizer"] = {
                "unicode_form": nc.unicode_form.value,
                "lowercase": nc.lowercase,
                "strip_accents": nc.strip_accents,
                "collapse_whitespace": nc.collapse_whitespace,
                "strip_control_chars": nc.strip_control_chars,
                "add_prefix_space": nc.add_prefix_space,
                "chinese_char_split": nc.chinese_char_split,
            }

        (path / "tokenizer_config.json").write_text(json.dumps(config_data, indent=2))
        self.vocab.save(str(path / "vocab.json"))
        self.vocab.save_binary(str(path / "vocab.bin"))

    @classmethod
    def load(cls, directory: str) -> "KiliTokenizer":
        path = Path(directory)
        config_data = json.loads((path / "tokenizer_config.json").read_text())

        norm_config = None
        if "normalizer" in config_data:
            from tokenizer.normalizer import NormForm
            nd = config_data["normalizer"]
            norm_config = NormalizerConfig(
                unicode_form=NormForm(nd.get("unicode_form", "NFKC")),
                lowercase=nd.get("lowercase", False),
                strip_accents=nd.get("strip_accents", False),
                collapse_whitespace=nd.get("collapse_whitespace", True),
                strip_control_chars=nd.get("strip_control_chars", True),
                add_prefix_space=nd.get("add_prefix_space", True),
                chinese_char_split=nd.get("chinese_char_split", True),
            )

        config = TokenizerConfig(
            mode=TokenizerMode(config_data.get("mode", "bpe")),
            vocab_size=config_data.get("vocab_size", 128000),
            max_token_length=config_data.get("max_token_length", 64),
            byte_fallback=config_data.get("byte_fallback", True),
            split_pattern=config_data.get("split_pattern", "gpt4"),
            add_bos=config_data.get("add_bos", True),
            add_eos=config_data.get("add_eos", True),
            pad_to_multiple=config_data.get("pad_to_multiple", 1),
            normalizer_config=norm_config,
            chat_template=config_data.get("chat_template", "chatml"),
        )

        tokenizer = cls(config)

        vocab_bin = path / "vocab.bin"
        vocab_json = path / "vocab.json"
        if vocab_bin.exists():
            tokenizer.vocab = Vocab.load_binary(str(vocab_bin))
        elif vocab_json.exists():
            tokenizer.vocab = Vocab.load(str(vocab_json))

        tokenizer.compile()
        return tokenizer

    def get_stats(self) -> Dict:
        return {
            "vocab_size": self.vocab.size,
            "mode": self.config.mode.value,
            "n_merges": len(self.vocab.merges),
            "n_special_tokens": len(self.vocab.special_tokens),
            "byte_fallback": self.config.byte_fallback,
            "cache_size": len(self._cache),
            "compiled": self._compiled,
        }
