# LangBridge (Toy Reproduction)

This repo is a **small, from-scratch** demo of the core idea from **LangBridge: Multilingual Reasoning Without Multilingual Supervision** (Yoon et al., arXiv:2401.10695):

> **Bridge a multilingual encoder** (good at understanding many languages) **to an English-centric causal LM** (good at reasoning) using a **tiny trainable connector**, trained **only on English**.

Paper: https://arxiv.org/abs/2401.10695  
Official code (reference / credit): https://github.com/kaistAI/LangBridge

## What we implement (simplified)

**Encoder:** `google/mt5-small` (multilingual, encoder-only used)

**LM (frozen):** `distilgpt2` (small causal LM)

**Bridge (trainable):** a single **Linear** projection from encoder hidden size → LM embedding size.

We train a *prefix-LM style* objective:

1. Encode the **prefix text** (the math word problem) with mT5 encoder.
2. Project encoder hidden states into LM embedding space ⇒ **soft prompt**.
3. Feed the soft prompt as **prepended embeddings** to the LM, then train the LM loss on the **target tokens** (the answer) while keeping the LM frozen.

This mirrors the paper's LangBridge setup (linear mapping + frozen LM, trained on English) but on tiny models for classroom demo.

## Dataset

We use **MGSM** (`juletxara/mgsm`) from Hugging Face:

- Train: English subset (we sample e.g. 200 examples)
- Eval: English + 1–3 non-English languages (e.g. `sw`, `bn`, `ja`)

## Quickstart

### 1) Create env

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Train bridge on English

```bash
python -m src.train \
  --lang_train en \
  --n_train 200 \
  --epochs 1 \
  --batch_size 2 \
  --lr 2e-4 \
  --out_dir runs/demo
```

### 3) Evaluate (baseline vs LangBridge)

```bash
python -m src.eval \
  --run_dir runs/demo \
  --langs en sw bn ja \
  --n_eval 50
```

Outputs a JSON with accuracies into `runs/demo/eval.json`.

## Reproducibility

We set static seeds for `random`, `numpy`, and `torch` (including CUDA) and turn on deterministic ops where possible.

## Repo layout

```
langbridge_toy/
  src/
    model.py        # LangBridgeToy module
    data.py         # MGSM loading + prompt formatting
    train.py        # training loop
    eval.py         # baseline + bridge evaluation
    utils.py        # seeding, parsing
  scripts/
    colab_quickstart.sh
  configs/
    demo.yaml
```

## Notes / expected behavior

- This is a **toy** reproduction. With tiny models and minimal training, expect only modest gains.
- The original paper uses much larger LMs (e.g., MetaMath / Orca2) and larger mT5 encoders, and reports large MGSM improvements.

