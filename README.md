# PERIFLORA

A small GPT built from scratch, following Andrej Karpathy's nanoGPT / char-rnn teaching path.

PERIFLORA is a character-level transformer language model implemented in PyTorch: token embeddings, learned positional embeddings, causal multi-head self-attention, residual blocks, layer norm, GELU MLPs, AdamW training, validation perplexity, and autoregressive generation.

## Why this project matters

Most LLM demos hide the model behind an API. PERIFLORA exposes the full path:

- build a character tokenizer from a real corpus
- train a transformer with next-token prediction
- measure held-out loss and perplexity
- generate text from a user prompt
- export the trained weights so the browser demo runs the same model math

## Data

Training uses Tiny Shakespeare (`data/input.txt`, 1,115,394 characters), the standard Karpathy char-rnn corpus.

## Run

```bash
pip install torch numpy pytest
python scripts/train.py
python -m pytest -q
```

Training writes:

- `metrics.json` — corpus size, parameter count, validation loss/perplexity, sample generation
- `model.json` — exported weights used by `index.html`

## Browser demo

Open `index.html` through a local server. Enter a prompt, choose temperature and length, and generate text with the exported PERIFLORA weights running in JavaScript.

## Architecture

- Context length: 32 characters
- Embedding size: 64
- Attention heads: 4
- Transformer layers: 2
- Objective: next-character cross-entropy
- Optimizer: AdamW

## Guide

Built in the spirit of Andrej Karpathy's nanoGPT and char-rnn materials: start small, understand every tensor, then scale the ideas.
