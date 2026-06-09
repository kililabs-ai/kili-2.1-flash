from __future__ import annotations

import logging
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

from tokenizer.core import KiliTokenizer, TokenizerConfig, TokenizerMode
from tokenizer.normalizer import Normalizer, NormalizerConfig
from tokenizer.vocab import Vocab, VocabBuilder

log = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    vocab_size: int = 128000
    min_frequency: int = 2
    max_token_length: int = 64
    num_threads: int = 8
    byte_fallback: bool = True
    character_coverage: float = 0.9995
    mode: TokenizerMode = TokenizerMode.BPE
    show_progress: bool = True
    shrinking_factor: float = 0.75
    max_piece_length: int = 16
    seed_vocab_size: int = 1000000
    n_sub_iterations: int = 2
    normalizer_config: Optional[NormalizerConfig] = None
    split_pattern: str = "gpt4"
    chat_template: str = "chatml"


class TokenizerTrainer:
    def __init__(self, config: Optional[TrainerConfig] = None):
        self.config = config or TrainerConfig()
        self._normalizer = Normalizer(self.config.normalizer_config)
        self._corpus_words: Counter = Counter()
        self._corpus_chars: Counter = Counter()
        self._total_chars = 0

    def feed_text(self, text: str) -> None:
        normalized = self._normalizer(text)
        words = normalized.split()
        for word in words:
            self._corpus_words[word] += 1
            for ch in word:
                self._corpus_chars[ch] += 1
                self._total_chars += 1

    def feed_file(self, path: str, encoding: str = "utf-8") -> None:
        with open(path, "r", encoding=encoding, errors="replace") as f:
            chunk_size = 4 * 1024 * 1024
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                self.feed_text(chunk)

    def feed_directory(self, directory: str, extensions: Optional[List[str]] = None) -> None:
        extensions = extensions or [".txt", ".md", ".json", ".jsonl", ".csv"]
        root = Path(directory)
        for ext in extensions:
            for filepath in root.rglob(f"*{ext}"):
                self.feed_file(str(filepath))

    def feed_iterator(self, iterator: Iterator[str]) -> None:
        for text in iterator:
            self.feed_text(text)

    def _build_initial_vocab(self) -> Vocab:
        builder = VocabBuilder(
            target_size=self.config.vocab_size,
            min_frequency=self.config.min_frequency,
            byte_fallback=self.config.byte_fallback,
        )
        builder._char_freqs = Counter(self._corpus_chars)
        builder._word_freqs = Counter(self._corpus_words)
        return builder.build_base_vocab()

    def _train_bpe(self) -> Vocab:
        vocab = self._build_initial_vocab()
        word_splits: Dict[str, List[str]] = {}

        for word in self._corpus_words:
            word_splits[word] = list(word)

        target = self.config.vocab_size
        n_merges = 0

        while vocab.size < target:
            pair_freqs: Counter = Counter()
            for word, freq in self._corpus_words.items():
                symbols = word_splits[word]
                for i in range(len(symbols) - 1):
                    pair_freqs[(symbols[i], symbols[i + 1])] += freq

            if not pair_freqs:
                break

            best_pair = pair_freqs.most_common(1)[0]
            pair, freq = best_pair

            if freq < self.config.min_frequency:
                break

            merged = pair[0] + pair[1]

            if len(merged) > self.config.max_token_length:
                del pair_freqs[pair]
                continue

            vocab.add_token(merged)
            vocab.add_merge(pair[0], pair[1])
            n_merges += 1

            for word in list(word_splits.keys()):
                symbols = word_splits[word]
                new_symbols = []
                i = 0
                while i < len(symbols):
                    if (
                        i < len(symbols) - 1
                        and symbols[i] == pair[0]
                        and symbols[i + 1] == pair[1]
                    ):
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                word_splits[word] = new_symbols

            if self.config.show_progress and n_merges % 1000 == 0:
                log.info("BPE merge %d / %d  vocab_size=%d  latest='%s'",
                         n_merges, target - vocab.size + n_merges, vocab.size, merged)

        log.info("BPE training complete: %d merges, vocab_size=%d", n_merges, vocab.size)
        return vocab

    def _train_unigram(self) -> Vocab:
        vocab = self._build_initial_vocab()

        seed_pieces: Dict[str, float] = {}
        for token in vocab.token_to_id:
            seed_pieces[token] = 0.0

        for word, freq in self._corpus_words.most_common(self.config.seed_vocab_size):
            n = len(word)
            for length in range(1, min(n + 1, self.config.max_piece_length + 1)):
                for start in range(n - length + 1):
                    piece = word[start : start + length]
                    if piece not in seed_pieces:
                        seed_pieces[piece] = 0.0
                    seed_pieces[piece] += freq

        total = sum(seed_pieces.values())
        if total > 0:
            for piece in seed_pieces:
                seed_pieces[piece] = math.log(seed_pieces[piece] / total)

        desired_size = self.config.vocab_size

        for iteration in range(100):
            if len(seed_pieces) <= desired_size:
                break

            sentencepieces = sorted(seed_pieces.items(), key=lambda x: x[1], reverse=True)
            losses: Dict[str, float] = defaultdict(float)

            for word, freq in self._corpus_words.items():
                tokens = self._viterbi_segment(word, seed_pieces)
                for token in tokens:
                    losses[token] += freq

            candidates = []
            for piece, score in sentencepieces:
                if piece in vocab.special_tokens:
                    continue
                if len(piece) == 1:
                    continue
                candidates.append((piece, losses.get(piece, 0.0)))

            candidates.sort(key=lambda x: x[1])
            n_remove = int(len(seed_pieces) * (1.0 - self.config.shrinking_factor))
            n_remove = max(1, min(n_remove, len(seed_pieces) - desired_size))

            removed = set()
            for piece, _ in candidates[:n_remove]:
                removed.add(piece)

            seed_pieces = {p: s for p, s in seed_pieces.items() if p not in removed}

            total = sum(math.exp(s) for s in seed_pieces.values())
            if total > 0:
                log_total = math.log(total)
                for piece in seed_pieces:
                    seed_pieces[piece] -= log_total

            if self.config.show_progress:
                log.info("Unigram iteration %d: pieces=%d target=%d",
                         iteration, len(seed_pieces), desired_size)

        final_vocab = self._build_initial_vocab()
        ranked = sorted(seed_pieces.items(), key=lambda x: x[1], reverse=True)
        for piece, score in ranked:
            if final_vocab.size >= desired_size:
                break
            if piece not in final_vocab.token_to_id:
                final_vocab.add_token(piece, score=score)
                final_vocab.scores[piece] = score

        log.info("Unigram training complete: vocab_size=%d", final_vocab.size)
        return final_vocab

    def _viterbi_segment(self, word: str, pieces: Dict[str, float]) -> List[str]:
        n = len(word)
        if n == 0:
            return []

        best_score = [float("-inf")] * (n + 1)
        best_edge = [0] * (n + 1)
        best_score[0] = 0.0

        for end in range(1, n + 1):
            for start in range(max(0, end - self.config.max_piece_length), end):
                piece = word[start:end]
                if piece in pieces:
                    score = best_score[start] + pieces[piece]
                    if score > best_score[end]:
                        best_score[end] = score
                        best_edge[end] = start

        if best_score[n] == float("-inf"):
            return list(word)

        tokens = []
        pos = n
        while pos > 0:
            start = best_edge[pos]
            tokens.append(word[start:pos])
            pos = start
        tokens.reverse()
        return tokens

    def train(self) -> KiliTokenizer:
        t0 = time.perf_counter()
        log.info("Starting tokenizer training: mode=%s target_vocab=%d corpus_words=%d corpus_chars=%d",
                 self.config.mode.value, self.config.vocab_size,
                 len(self._corpus_words), self._total_chars)

        if self.config.mode == TokenizerMode.BPE:
            vocab = self._train_bpe()
        elif self.config.mode == TokenizerMode.UNIGRAM:
            vocab = self._train_unigram()
        else:
            bpe_vocab = self._train_bpe()
            unigram_vocab = self._train_unigram()
            vocab = bpe_vocab
            for token, score in unigram_vocab.scores.items():
                if token not in vocab.token_to_id:
                    vocab.add_token(token, score=score)
                else:
                    vocab.scores[token] = score

        tok_config = TokenizerConfig(
            mode=self.config.mode,
            vocab_size=vocab.size,
            max_token_length=self.config.max_token_length,
            byte_fallback=self.config.byte_fallback,
            split_pattern=self.config.split_pattern,
            normalizer_config=self.config.normalizer_config,
            chat_template=self.config.chat_template,
        )

        tokenizer = KiliTokenizer(tok_config)
        tokenizer.vocab = vocab
        tokenizer.compile()

        elapsed = time.perf_counter() - t0
        log.info("Tokenizer training complete in %.1fs: vocab_size=%d", elapsed, vocab.size)
        return tokenizer
