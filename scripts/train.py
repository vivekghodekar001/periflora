from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from apnagpt.data import get_batch, load_corpus
from apnagpt.model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]
STEPS = 1500
BATCH = 32


def evaluate(model: GPT, data: np.ndarray, cfg: GPTConfig, rng: np.random.Generator, batches: int = 20) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            x, y = get_batch(data, BATCH, cfg.block_size, rng)
            _, loss = model(torch.tensor(x), torch.tensor(y))
            losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def main() -> None:
    torch.manual_seed(42)
    text, tok, train_data, val_data = load_corpus(ROOT / "data" / "input.txt")
    cfg = GPTConfig(vocab_size=tok.vocab_size)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=STEPS + 1, pct_start=0.05)
    rng = np.random.default_rng(42)
    start_step = 0
    ckpt = ROOT / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_step = int(state["step"])
        print(f"resumed from checkpoint step {start_step}")

    history = []
    for step in range(start_step, STEPS + 1):
        x, y = get_batch(train_data, BATCH, cfg.block_size, rng)
        _, loss = model(torch.tensor(x), torch.tensor(y))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0:
            vl = evaluate(model, val_data, cfg, rng, batches=10)
            history.append({"step": step, "train_loss": round(float(loss.item()), 4), "val_loss": round(vl, 4)})
            print(f"step {step} train_loss {float(loss.item()):.4f} val_loss {vl:.4f}")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, ckpt)

    val_loss = evaluate(model, val_data, cfg, rng)
    model.eval()
    prompt = torch.tensor([tok.encode("ROMEO:\n")], dtype=torch.long)
    sample = tok.decode(model.generate(prompt, 180)[0].tolist())
    metrics = {
        "corpus_chars": len(text),
        "vocab_size": tok.vocab_size,
        "steps": STEPS,
        "parameters": sum(p.numel() for p in model.parameters()),
        "val_loss": round(val_loss, 4),
        "val_perplexity": round(math.exp(val_loss), 4),
        "sample": sample,
        "history": history,
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    state = {}
    for k, v in model.state_dict().items():
        if k.endswith("mask"):
            continue
        arr = v.detach().cpu().numpy().astype(np.float32)
        scale = float(np.max(np.abs(arr)) / 127.0) if arr.size and np.max(np.abs(arr)) > 0 else 1.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        state[k] = {"shape": list(arr.shape), "scale": scale, "data": base64.b64encode(q.tobytes()).decode()}
    export = {"config": cfg.__dict__, "vocab": tok.vocab, "merges": [list(m) for m in tok.merges], "quantized": True, "state": state, "metrics": metrics}
    (ROOT / "model.json").write_text(json.dumps(export), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ["parameters", "val_loss", "val_perplexity"]}, indent=2))
    print(sample[:400])


if __name__ == "__main__":
    main()
