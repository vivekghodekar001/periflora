import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from apnagpt.data import CharTokenizer, get_batch
from apnagpt.model import GPT, GPTConfig


def test_tokenizer_round_trip():
    tok = CharTokenizer("hello gpt")
    assert tok.decode(tok.encode("hello")) == "hello"


def test_batch_shapes():
    x, y = get_batch(np.arange(100), 4, 8, np.random.default_rng(0))
    assert x.shape == y.shape == (4, 8)


def test_model_forward_and_loss():
    cfg = GPTConfig(vocab_size=20, block_size=8, n_embd=16, n_head=4, n_layer=1)
    model = GPT(cfg)
    x = torch.zeros((2, 8), dtype=torch.long)
    logits, loss = model(x, x)
    assert logits.shape == (2, 8, 20)
    assert float(loss.item()) > 0


def test_bpe_roundtrip():
    from apnagpt.bpe import BPETokenizer

    tok = BPETokenizer.train("hello hello world\nhello there world\n" * 20, vocab_size=80)
    ids = tok.encode("hello world")
    assert tok.decode(ids) == "hello world"
    assert tok.vocab_size <= 80
