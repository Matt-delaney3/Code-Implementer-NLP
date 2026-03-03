from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import List

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

from .model import LangBridgeToy, LangBridgeConfig
from .data import load_mgsm, format_train_pair
from .utils import set_seed, ensure_dir, save_json


class PairDataset(Dataset):
    def __init__(self, pairs: List[dict]):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang_train", default="en")
    ap.add_argument("--n_train", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default="runs/demo")
    ap.add_argument("--max_prefix_len", type=int, default=256)
    ap.add_argument("--max_target_len", type=int, default=32)
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = LangBridgeConfig()
    model = LangBridgeToy(cfg).to(device)

    enc_tok = AutoTokenizer.from_pretrained(cfg.encoder_name, use_fast=False)
    lm_tok = AutoTokenizer.from_pretrained(cfg.lm_name, use_fast=True)
    if lm_tok.pad_token is None:
        lm_tok.pad_token = lm_tok.eos_token

    # data
    exs = load_mgsm(args.lang_train, split="train")
    exs = exs[: args.n_train]
    pairs = [format_train_pair(e) for e in exs]
    ds = PairDataset(pairs)

    def collate(batch):
        prefixes = [b["prefix"] for b in batch]
        targets = [b["target"] for b in batch]

        enc = enc_tok(
            prefixes,
            padding=True,
            truncation=True,
            max_length=args.max_prefix_len,
            return_tensors="pt",
        )
        lm = lm_tok(
            targets,
            padding=True,
            truncation=True,
            max_length=args.max_target_len,
            return_tensors="pt",
        )
        labels = lm["input_ids"].clone()
        labels[lm["attention_mask"] == 0] = -100

        return {
            "enc_input_ids": enc["input_ids"],
            "enc_attention_mask": enc["attention_mask"],
            "lm_input_ids": lm["input_ids"],
            "lm_attention_mask": lm["attention_mask"],
            "labels": labels,
        }

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(dl)
    sched = get_linear_schedule_with_warmup(optim, num_warmup_steps=max(10, total_steps // 20), num_training_steps=total_steps)

    model.train()
    pbar = tqdm(total=total_steps, desc="train")
    step = 0
    for _ in range(args.epochs):
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()

            step += 1
            pbar.update(1)
            pbar.set_postfix(loss=float(loss.detach().cpu().item()))

    pbar.close()

    # save
    torch.save(model.state_dict(), f"{args.out_dir}/bridge.pt")
    save_json(f"{args.out_dir}/train_args.json", vars(args))
    save_json(f"{args.out_dir}/model_cfg.json", asdict(cfg))

    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
