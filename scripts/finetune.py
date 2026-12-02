"""Fine-tune the trained PERIFLORA checkpoint on the paraphrase-rich corpus,
reusing the exported BPE tokenizer so token ids stay aligned."""
from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from apnagpt.bpe import BPETokenizer
from apnagpt.data import get_batch
from apnagpt.model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]
STEPS = 500
BATCH = 32


def evaluate(model, data, cfg, rng, batches=20):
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
    torch.manual_seed(123)
    export = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
    tok = BPETokenizer(export["vocab"], [tuple(m) for m in export["merges"]])
    text = (ROOT / "data" / "input.txt").read_text(encoding="utf-8")
    ids = np.array(tok.encode(text), dtype=np.int64)
    n = int(0.9 * len(ids))
    train_data, val_data = ids[:n], ids[n:]
    cfg = GPTConfig(vocab_size=tok.vocab_size)
    model = GPT(cfg)
    state = torch.load(ROOT / "ckpt.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    history = list(state.get("history", []))
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, total_steps=STEPS, pct_start=0.05)
    rng = np.random.default_rng(123)
    for step in range(STEPS):
        x, y = get_batch(train_data, BATCH, cfg.block_size, rng)
        _, loss = model(torch.tensor(x), torch.tensor(y))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 175 == 0 or step == STEPS - 1:
            vl = evaluate(model, val_data, cfg, rng, batches=10)
            print(f"finetune step {step} train_loss {float(loss.item()):.4f} val_loss {vl:.4f}", flush=True)
    val_loss = evaluate(model, val_data, cfg, rng)
    model.eval()
    prompt = torch.tensor([tok.encode("Q: How much protein do I need to build muscle?\nA:")], dtype=torch.long)
    sample = tok.decode(model.generate(prompt, 180)[0].tolist())
    metrics = {
        "corpus_chars": len(text),
        "vocab_size": tok.vocab_size,
        "steps": 2500 + STEPS,
        "parameters": sum(p.numel() for p in model.parameters()),
        "val_loss": round(val_loss, 4),
        "val_perplexity": round(math.exp(val_loss), 4),
        "sample": sample,
        "history": history,
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    out_state = {}
    for k, v in model.state_dict().items():
        if k.endswith("mask"):
            continue
        arr = v.detach().cpu().numpy().astype(np.float32)
        scale = float(np.max(np.abs(arr)) / 127.0) if arr.size and np.max(np.abs(arr)) > 0 else 1.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        out_state[k] = {"shape": list(arr.shape), "scale": scale, "data": base64.b64encode(q.tobytes()).decode()}
    export = {"config": cfg.__dict__, "vocab": tok.vocab, "merges": [list(m) for m in tok.merges], "quantized": True, "state": out_state, "metrics": metrics}
    (ROOT / "model.json").write_text(json.dumps(export), encoding="utf-8")
    torch.save({"model": model.state_dict(), "history": history, "step": 2500 + STEPS}, ROOT / "ckpt.pt")
    print(json.dumps({k: metrics[k] for k in ["parameters", "val_loss", "val_perplexity"]}, indent=2))
    print(sample[:400])


if __name__ == "__main__":
    main()
