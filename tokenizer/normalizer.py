from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Callable


class NormForm(Enum):
    NFC = "NFC"
    NFKC = "NFKC"
    NFD = "NFD"
    NFKD = "NFKD"


@dataclass
class NormalizerConfig:
    unicode_form: NormForm = NormForm.NFKC
    lowercase: bool = False
    strip_accents: bool = False
    collapse_whitespace: bool = True
    strip_control_chars: bool = True
    add_prefix_space: bool = True
    chinese_char_split: bool = True
    custom_replacements: dict = field(default_factory=dict)


_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufdd0-\ufdef"
    r"\ufffe\uffff\U0001fffe\U0001ffff\U0002fffe\U0002ffff"
    r"\U0003fffe\U0003ffff\U0004fffe\U0004ffff\U0005fffe\U0005ffff"
    r"\U0006fffe\U0006ffff\U0007fffe\U0007ffff\U0008fffe\U0008ffff"
    r"\U0009fffe\U0009ffff\U000afffe\U000affff\U000bfffe\U000bffff"
    r"\U000cfffe\U000cffff\U000dfffe\U000dffff\U000efffe\U000effff"
    r"\U000ffffe\U000fffff\U0010fffe\U0010ffff]"
)

_WHITESPACE_RE = re.compile(r"\s+")


def _is_chinese_char(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


class Normalizer:
    def __init__(self, config: Optional[NormalizerConfig] = None):
        self.config = config or NormalizerConfig()
        self._pipeline: List[Callable[[str], str]] = []
        self._build_pipeline()

    def _build_pipeline(self) -> None:
        cfg = self.config

        if cfg.custom_replacements:
            def _replacer(text: str) -> str:
                for old, new in cfg.custom_replacements.items():
                    text = text.replace(old, new)
                return text
            self._pipeline.append(_replacer)

        if cfg.strip_control_chars:
            self._pipeline.append(lambda text: _CONTROL_RE.sub("", text))

        self._pipeline.append(
            lambda text: unicodedata.normalize(cfg.unicode_form.value, text)
        )

        if cfg.strip_accents:
            def _strip_accents(text: str) -> str:
                text = unicodedata.normalize("NFD", text)
                return "".join(c for c in text if unicodedata.category(c) != "Mn")
            self._pipeline.append(_strip_accents)

        if cfg.lowercase:
            self._pipeline.append(str.lower)

        if cfg.chinese_char_split:
            def _split_chinese(text: str) -> str:
                out = []
                for ch in text:
                    cp = ord(ch)
                    if _is_chinese_char(cp):
                        out.append(f" {ch} ")
                    else:
                        out.append(ch)
                return "".join(out)
            self._pipeline.append(_split_chinese)

        if cfg.collapse_whitespace:
            self._pipeline.append(lambda text: _WHITESPACE_RE.sub(" ", text).strip())

        if cfg.add_prefix_space:
            self._pipeline.append(lambda text: " " + text if text and not text[0].isspace() else text)

    def normalize(self, text: str) -> str:
        for fn in self._pipeline:
            text = fn(text)
        return text

    def __call__(self, text: str) -> str:
        return self.normalize(text)

    def normalize_batch(self, texts: List[str]) -> List[str]:
        return [self.normalize(t) for t in texts]
