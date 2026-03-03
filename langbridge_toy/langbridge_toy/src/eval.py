from __future__ import annotations

import argparse
from typing import Dict, List

import torch
from transformers import AutoTokenizer
from tqdm import tqdm

from .model import LangBridgeToy, LangBridgeConfig
from .data import load_mgsm, format_infer_prefix
from .utils import set_seed, load_json, save_json, extract_final_number


@torch.no_grad()
def eval_lang_baseline(
    lm_name: str,
    lang: str,
    n_eval: int,
    device: torch.device,
    max_new_tokens: int = 32,
) -> Dict:
    """Baseline: feed the raw prompt to LM directly (no encoder)."""
    from transformers import AutoModelForCausalLM

    lm = AutoModelForCausalLM.from_pretrained(lm_name).to(device)
    tok = AutoTokenizer.from_pretrained(lm_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    data = load_mgsm(lang, split="test")[:n_eval]

    correct = 0
    for ex in tqdm(data, desc=f"baseline-{lang}"):
        prompt = format_infer_prefix(ex.question)
        inp = tok(prompt, return_tensors="pt").to(device)
        gen = lm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        text = tok.decode(gen[0], skip_special_tokens=True)
        pred = extract_final_number(text)
        if pred is not None and pred.strip() == str(ex.answer).strip():
            correct += 1

    return {
        "lang": lang,
        "n": len(data),
        "acc": correct / max(1, len(data)),
    }


@torch.no_grad()
def eval_lang_bridge(
    run_dir: str,
    lang: str,
    n_eval: int,
    device: torch.device,
    max_new_tokens: int = 32,
) -> Dict:
    cfg = LangBridgeConfig()
    model = LangBridgeToy(cfg).to(device)
    sd = torch.load(f"{run_dir}/bridge.pt", map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()

    enc_tok = AutoTokenizer.from_pretrained(cfg.encoder_name, use_fast=False)
    lm_tok = AutoTokenizer.from_pretrained(cfg.lm_name, use_fast=True)
    if lm_tok.pad_token is None:
        lm_tok.pad_token = lm_tok.eos_token

    data = load_mgsm(lang, split="test")[:n_eval]

    correct = 0
    for ex in tqdm(data, desc=f"bridge-{lang}"):
        prefix = format_infer_prefix(ex.question)
        enc = enc_tok(prefix, return_tensors="pt", truncation=True, max_length=256).to(device)
        gen_ids = model.generate(
            enc_input_ids=enc["input_ids"],
            enc_attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
        )
        text = lm_tok.decode(gen_ids[0], skip_special_tokens=True)
        pred = extract_final_number(text)
        if pred is not None and pred.strip() == str(ex.answer).strip():
            correct += 1

    return {
        "lang": lang,
        "n": len(data),
        "acc": correct / max(1, len(data)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--langs", nargs="+", default=["en", "sw", "bn", "ja"])
    ap.add_argument("--n_eval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = LangBridgeConfig()

    results = {
        "baseline": [],
        "bridge": [],
    }

    for lang in args.langs:
        results["baseline"].append(
            eval_lang_baseline(cfg.lm_name, lang, args.n_eval, device)
        )
        results["bridge"].append(
            eval_lang_bridge(args.run_dir, lang, args.n_eval, device)
        )

    save_json(f"{args.run_dir}/eval.json", results)
    print(f"Wrote {args.run_dir}/eval.json")


if __name__ == "__main__":
    main()
