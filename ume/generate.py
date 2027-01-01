"""Sampling and checkpoint loading for Ume v1."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch

from ume.config import ModelConfig
from ume.model import UmeModel


def load_checkpoint_model(
    checkpoint_dir: Path, device: Optional[torch.device] = None
) -> Tuple[UmeModel, ModelConfig]:
    """Load a trained model from a checkpoint directory."""
    from safetensors.torch import load_file

    checkpoint_dir = Path(checkpoint_dir)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = {}
    meta_path = checkpoint_dir / "checkpoint.json"
    if meta_path.exists():
        import json

        with open(meta_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    model_config = ModelConfig.from_dict(metadata.get("config", {}).get("model", {}))
    model = UmeModel(model_config)
    state = load_file(str(checkpoint_dir / "model.safetensors"), device="cpu")
    model.load_state_dict_from(state)
    model.to(device)
    model.eval()
    return model, model_config


@torch.no_grad()
def generate_text(
    model: UmeModel,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> str:
    """Generate a continuation for ``prompt``."""
    device = device or next(model.parameters()).device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        ids = [model.config.bos_token_id]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    budget = max(1, model.config.max_seq_len - len(ids))
    new_tokens = model.generate(
        input_ids,
        max_new_tokens=min(max_new_tokens, budget),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        generator=generator,
        stop_token_id=eos_id,
    )
    return tokenizer.decode(new_tokens.tolist(), skip_special_tokens=True)


@torch.no_grad()
def generate_continuation(
    model: UmeModel,
    tokenizer,
    prompt_ids: List[int],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> List[int]:
    """Generate from an explicit token id list (used by the chat REPL)."""
    device = device or next(model.parameters()).device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    out = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        generator=generator,
        stop_token_id=eos_id,
    )
    return out.tolist()
