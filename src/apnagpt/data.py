from __future__ import annotations

from pathlib import Path

import numpy as np

from apnagpt.bpe import BPETokenizer


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)


def load_corpus(path: str | Path) -> tuple[str, BPETokenizer, np.ndarray, np.ndarray]:
    text = Path(path).read_text(encoding="utf-8")
    tok = BPETokenizer.train(text, vocab_size=512)
    data = np.array(tok.encode(text), dtype=np.int64)
    split = int(0.9 * len(data))
    return text, tok, data[:split], data[split:]


def get_batch(data: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i : i + block_size] for i in ix])
    y = np.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y
