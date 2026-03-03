from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any

from datasets import load_dataset


@dataclass
class Example:
    question: str
    answer: str  # gold final answer (usually a number string)


def load_mgsm(lang: str, split: str = "test") -> List[Example]:
    """Load MGSM for a given language.

    Hugging Face dataset: juletxara/mgsm
    Config name is the language code: en, sw, bn, ja, ...
    """
    ds = load_dataset("juletxara/mgsm", lang, split=split)
    out: List[Example] = []
    for ex in ds:
        q = ex["question"].strip()
        a = str(ex["answer"]).strip()
        out.append(Example(question=q, answer=a))
    return out


def format_train_pair(ex: Example) -> Dict[str, str]:
    """Return (prefix, target) strings.

    We keep it simple: prefix is the question; target is a short answer.
    """
    prefix = f"Question: {ex.question}\nAnswer:"
    target = f" {ex.answer}"
    return {"prefix": prefix, "target": target}


def format_infer_prefix(question: str) -> str:
    return f"Question: {question}\nAnswer:"
