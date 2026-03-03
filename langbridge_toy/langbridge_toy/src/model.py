from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM


@dataclass
class LangBridgeConfig:
    encoder_name: str = "google/mt5-small"
    lm_name: str = "distilgpt2"


class LangBridgeToy(nn.Module):
    """A minimal LangBridge-style model.

    - Multilingual encoder (mT5 encoder)
    - Frozen causal LM (distilgpt2)
    - Trainable linear projection from encoder hidden dim -> LM embed dim

    We prepend projected encoder states as a *soft prompt* (embeddings) before LM tokens.
    """

    def __init__(self, cfg: LangBridgeConfig):
        super().__init__()
        self.cfg = cfg

        enc_full = AutoModelForSeq2SeqLM.from_pretrained(cfg.encoder_name)
        self.encoder = enc_full.get_encoder()

        self.lm = AutoModelForCausalLM.from_pretrained(cfg.lm_name)

        # dims
        d_enc = self.encoder.config.d_model
        d_lm = self.lm.config.n_embd

        self.proj = nn.Linear(d_enc, d_lm, bias=True)
        # one learned extra prompt token ("EOS" prompt token in the paper)
        self.extra_prompt = nn.Parameter(torch.zeros(1, 1, d_lm))

        # freeze LM
        for p in self.lm.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def lm_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm.get_input_embeddings()(input_ids)

    def forward(
        self,
        enc_input_ids: torch.Tensor,
        enc_attention_mask: torch.Tensor,
        lm_input_ids: torch.Tensor,
        lm_attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ):
        """Compute LM loss on labels.

        enc_*: prefix tokens for encoder
        lm_*: target tokens for LM (we compute loss on these)

        We concatenate:
          [ projected_encoder_hidden_states , extra_prompt_token , lm_token_embeddings ]

        and build labels such that prompt positions are ignored (-100).
        """

        enc_out = self.encoder(
            input_ids=enc_input_ids,
            attention_mask=enc_attention_mask,
            return_dict=True,
        )
        # [B, S, d_enc] -> [B, S, d_lm]
        soft = self.proj(enc_out.last_hidden_state)
        extra = self.extra_prompt.expand(soft.size(0), -1, -1)
        prompt_embeds = torch.cat([soft, extra], dim=1)  # [B, S+1, d_lm]

        tok_embeds = self.lm.get_input_embeddings()(lm_input_ids)
        inputs_embeds = torch.cat([prompt_embeds, tok_embeds], dim=1)

        # attention mask: prompt all ones except encoder padding
        prompt_mask = torch.cat(
            [enc_attention_mask, torch.ones((enc_attention_mask.size(0), 1), device=enc_attention_mask.device, dtype=enc_attention_mask.dtype)],
            dim=1,
        )
        attn_mask = torch.cat([prompt_mask, lm_attention_mask], dim=1)

        # labels: ignore prompt tokens
        if labels is not None:
            ignore = torch.full((labels.size(0), prompt_embeds.size(1)), -100, device=labels.device, dtype=labels.dtype)
            full_labels = torch.cat([ignore, labels], dim=1)
        else:
            full_labels = None

        out = self.lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            labels=full_labels,
            return_dict=True,
        )
        return out

    @torch.no_grad()
    def generate(
        self,
        enc_input_ids: torch.Tensor,
        enc_attention_mask: torch.Tensor,
        max_new_tokens: int = 32,
        **gen_kwargs,
    ) -> torch.Tensor:
        """Generate from frozen LM, conditioned on encoder soft prompt."""
        enc_out = self.encoder(
            input_ids=enc_input_ids,
            attention_mask=enc_attention_mask,
            return_dict=True,
        )
        soft = self.proj(enc_out.last_hidden_state)
        extra = self.extra_prompt.expand(soft.size(0), -1, -1)
        prompt_embeds = torch.cat([soft, extra], dim=1)

        prompt_mask = torch.cat(
            [enc_attention_mask, torch.ones((enc_attention_mask.size(0), 1), device=enc_attention_mask.device, dtype=enc_attention_mask.dtype)],
            dim=1,
        )

        gen = self.lm.generate(
            inputs_embeds=prompt_embeds,
            attention_mask=prompt_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            **gen_kwargs,
        )
        return gen
