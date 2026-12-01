from __future__ import annotations

import re
from collections import Counter

CHUNK_RE = re.compile(r"\S+|\s+")


class BPETokenizer:
    """Word-chunk byte-pair-encoding tokenizer trained from scratch."""

    def __init__(self, vocab: list[str], merges: list[tuple[str, str]]):
        self.vocab = vocab
        self.merges = merges
        self.stoi = {t: i for i, t in enumerate(vocab)}
        self.ranks = {pair: i for i, pair in enumerate(merges)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> "BPETokenizer":
        chunks = CHUNK_RE.findall(text)
        freqs = Counter(chunks)
        words: dict[str, tuple[str, ...]] = {w: tuple(w) for w in freqs}
        vocab = sorted(set(text))
        merges: list[tuple[str, str]] = []
        while len(vocab) < vocab_size:
            pairs: Counter = Counter()
            for word, symbols in words.items():
                f = freqs[word]
                for a, b in zip(symbols, symbols[1:]):
                    pairs[(a, b)] += f
            if not pairs:
                break
            best = max(pairs.items(), key=lambda kv: kv[1])[0]
            merges.append(best)
            vocab.append(best[0] + best[1])
            new_words = {}
            for word, symbols in words.items():
                merged = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                        merged.append(symbols[i] + symbols[i + 1])
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                new_words[word] = tuple(merged)
            words = new_words
        return cls(vocab, merges)

    def _encode_chunk(self, chunk: str) -> list[str]:
        symbols = list(chunk)
        while len(symbols) > 1:
            pairs = [(self.ranks.get((a, b), 10**9), i) for i, (a, b) in enumerate(zip(symbols, symbols[1:]))]
            rank, idx = min(pairs)
            if rank == 10**9:
                break
            symbols = symbols[:idx] + [symbols[idx] + symbols[idx + 1]] + symbols[idx + 2 :]
        return symbols

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in CHUNK_RE.findall(text):
            for tok in self._encode_chunk(chunk):
                if tok in self.stoi:
                    ids.append(self.stoi[tok])
                else:
                    ids.extend(self.stoi[ch] for ch in tok if ch in self.stoi)
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids)
