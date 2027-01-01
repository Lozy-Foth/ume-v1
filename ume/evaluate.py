"""Evaluation helpers: perplexity and sample generation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from ume.config import TrainConfig
from ume.data import TokenShardDataset
from ume.model import UmeModel
from ume.trainer import evaluate_loss

DEFAULT_PROMPTS = [
    "The history of",
    "In computer science, a neural network is",
    "The capital city of France is",
    "Machine learning is the study of algorithms that",
    "Water boils at",
]


def perplexity(
    model: UmeModel,
    dataset: TokenShardDataset,
    batch_size: int = 4,
    batches: int = 16,
    device: Optional[torch.device] = None,
) -> float:
    """Token level perplexity over the validation shards."""
    device = device or next(model.parameters()).device
    config = TrainConfig(model=model.config)
    loss = evaluate_loss(model, dataset, batch_size, batches, device, config)
    return float(np.exp(loss))


def sample_texts(
    model: UmeModel,
    tokenizer,
    prompts: Optional[List[str]] = None,
    max_new_tokens: int = 60,
    temperature: float = 0.8,
    seed: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Generate a few continuations for qualitative inspection."""
    from ume.generate import generate_text

    prompts = prompts or DEFAULT_PROMPTS
    results = []
    for prompt in prompts:
        text = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        )
        results.append({"prompt": prompt, "completion": text})
    return results
