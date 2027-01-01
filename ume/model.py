"""The Ume v1 decoder-only transformer.

Design notes
------------
* Pre-norm blocks (RMSNorm before attention and before the feed forward net).
* Rotary position embeddings, no absolute position table.
* Grouped query attention to keep the KV cache small.
* Weight tying between the token embedding and the output head.
* No biases anywhere.

The model is a plain language model: it maps a token sequence to next token
logits.  Understanding is delegated entirely to these weights; there is no
auxiliary memory, retrieval or rule based component anywhere in the stack.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ume.config import ModelConfig
from ume.layers import CausalSelfAttention, RMSNorm, SwiGLU, build_rope_cache

HF_KEY_MAP = {
    "model.embed_tokens.weight": "tok_emb.weight",
    "model.norm.weight": "final_norm.weight",
    "lm_head.weight": "lm_head.weight",
}


class TransformerBlock(nn.Module):
    """One pre-norm transformer block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.mlp = SwiGLU(config.d_model, config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        cache: Optional[List[Optional[List[Optional[torch.Tensor]]]]] = None,
        layer_idx: int = 0,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        if use_checkpoint and self.training:
            attn_out = checkpoint(
                self.attn, self.attn_norm(x), cos, sin, positions, cache, use_reentrant=False
            )
            ffn_out = checkpoint(
                self.mlp, self.ffn_norm(x + attn_out), use_reentrant=False
            )
            return x + ffn_out
        attn_out = self.attn(
            self.attn_norm(x), cos, sin, positions, cache[layer_idx] if cache is not None else None
        )
        x = x + attn_out
        return x + self.mlp(self.ffn_norm(x))


class UmeModel(nn.Module):
    """The Ume v1 language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.gradient_checkpointing = False
        self._rope_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.apply(self._init_weights)
        self._scale_residual_init()

    # ---------------------------------------------------------------- setup
    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _scale_residual_init(self) -> None:
        """Scale the two residual output projections by 1/sqrt(2 * n_layers)."""
        std = self.config.initializer_range / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=std)

    def rope_cache(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cache is None or self._rope_cache[0].device != device:
            self._rope_cache = build_rope_cache(
                self.config.head_dim,
                self.config.max_seq_len,
                self.config.rope_theta,
                device,
            )
        return self._rope_cache

    # ------------------------------------------------------------- forward
    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[List[Optional[List[Optional[torch.Tensor]]]]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the model.

        Parameters
        ----------
        input_ids:
            ``(batch, seq)`` token ids.
        targets:
            Optional ``(batch, seq)`` labels.  When given, a mean cross entropy
            loss over the shifted predictions is returned as well.
        cache:
            Optional list with one ``(k, v)`` slot per layer.  It is updated in
            place so that generation can continue from the previous step.
        """
        batch, seq = input_ids.shape
        past_len = 0
        if cache is not None:
            # Every layer slot is a mutable [key, value] pair.
            for index in range(self.config.n_layers):
                if cache[index] is None:
                    cache[index] = [None, None]
            if cache[0][0] is not None:
                past_len = cache[0][0].shape[-2]
        if past_len + seq > self.config.max_seq_len:
            raise ValueError(
                f"context length {past_len + seq} exceeds max_seq_len "
                f"{self.config.max_seq_len}"
            )

        cos, sin = self.rope_cache(input_ids.device)
        positions = torch.arange(past_len, past_len + seq, device=input_ids.device)

        x = self.tok_emb(input_ids)
        for index, block in enumerate(self.blocks):
            x = block(
                x,
                cos,
                sin,
                positions,
                cache=cache,
                layer_idx=index,
                use_checkpoint=self.gradient_checkpointing,
            )
        x = self.final_norm(x)

        if targets is None:
            # Only the last position is needed when sampling.
            logits = self.lm_head(x[:, -1:, :])
            return logits, None

        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss

    # ----------------------------------------------------------- utilities
    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def parameter_breakdown(self) -> Dict[str, int]:
        embedding = self.tok_emb.weight.numel()
        blocks = sum(p.numel() for p in self.blocks.parameters())
        head = 0 if self.config.tie_embeddings else self.lm_head.weight.numel()
        return {
            "embedding": embedding,
            "blocks": blocks,
            "head": head,
            "total": embedding + blocks + head + self.final_norm.weight.numel(),
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        generator: Optional[torch.Generator] = None,
        stop_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy or sampled continuation.  Returns the new tokens only."""
        self.eval()
        device = next(self.parameters()).device
        cache: List[Optional[List[Optional[torch.Tensor]]]] = [None] * self.config.n_layers
        produced: List[int] = []

        for token in range(max_new_tokens):
            logits, _ = self(input_ids, cache=cache)
            next_logits = logits[0, -1, :].float()

            if repetition_penalty and repetition_penalty != 1.0:
                for token_id in set(produced):
                    value = next_logits[token_id]
                    next_logits[token_id] = value / repetition_penalty if value > 0 else value * repetition_penalty

            if temperature <= 0:
                next_id = int(torch.argmax(next_logits).item())
            else:
                scaled = next_logits / temperature
                if top_k and top_k > 0:
                    kth = torch.topk(scaled, min(top_k, scaled.numel())).values[-1]
                    scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                if top_p and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                    sorted_probs = torch.softmax(sorted_logits, dim=-1)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    # Rank space: drop a token once the mass before it passed top_p.
                    remove = (cumulative - sorted_probs) > top_p
                    remove[0] = False
                    # Scatter back onto the original token order.
                    remove = remove.scatter(0, sorted_idx, remove)
                    scaled = scaled.masked_fill(remove, float("-inf"))
                if not bool(torch.isfinite(scaled).any()):
                    scaled = next_logits / max(temperature, 1e-6)
                probs = torch.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())

            produced.append(next_id)
            if stop_token_id is not None and next_id == stop_token_id:
                break
            input_ids = torch.tensor([[next_id]], device=device)

        return torch.tensor(produced, dtype=torch.long, device=device)

    # ------------------------------------------------------- weight files
    def state_dict_for_saving(self) -> Dict[str, torch.Tensor]:
        """State dict without duplicated tied weights (safetensors safe)."""
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        if self.config.tie_embeddings:
            state.pop("lm_head.weight", None)
        return state

    def load_state_dict_from(self, state: Dict[str, torch.Tensor]) -> None:
        if self.config.tie_embeddings and "lm_head.weight" not in state:
            state = dict(state)
            state["lm_head.weight"] = state["tok_emb.weight"]
        self.load_state_dict(state)

    @classmethod
    def from_hf_state_dict(
        cls,
        config: ModelConfig,
        state: Dict[str, torch.Tensor],
    ) -> "UmeModel":
        """Build the model and load Llama style weights into it."""
        model = cls(config)
        converted: Dict[str, torch.Tensor] = {}
        for key, value in state.items():
            target = _convert_hf_key(key)
            if target is None:
                continue
            converted[target] = value

        expected = model.state_dict()
        required = {
            key
            for key in expected
            if not (config.tie_embeddings and key == "lm_head.weight")
        }
        missing = sorted(required - set(converted))
        if missing:
            raise KeyError(f"missing weight '{missing[0]}' in the source checkpoint")
        for key, value in converted.items():
            if key not in expected:
                raise KeyError(f"unexpected weight '{key}' in the source checkpoint")
            if expected[key].shape != value.shape:
                raise ValueError(
                    f"shape mismatch for '{key}': model {tuple(expected[key].shape)} "
                    f"vs checkpoint {tuple(value.shape)}"
                )

        model.load_state_dict_from(converted)
        return model


def _convert_hf_key(key: str) -> Optional[str]:
    """Map a HuggingFace Llama style key onto the Ume module layout."""
    if key in HF_KEY_MAP:
        return HF_KEY_MAP[key]
    if key.startswith("model.layers."):
        parts = key.split(".")
        layer = parts[2]
        leaf = ".".join(parts[3:])
        mapping = {
            "self_attn.q_proj.weight": f"blocks.{layer}.attn.q_proj.weight",
            "self_attn.k_proj.weight": f"blocks.{layer}.attn.k_proj.weight",
            "self_attn.v_proj.weight": f"blocks.{layer}.attn.v_proj.weight",
            "self_attn.o_proj.weight": f"blocks.{layer}.attn.o_proj.weight",
            "mlp.gate_proj.weight": f"blocks.{layer}.mlp.gate_proj.weight",
            "mlp.up_proj.weight": f"blocks.{layer}.mlp.up_proj.weight",
            "mlp.down_proj.weight": f"blocks.{layer}.mlp.down_proj.weight",
            "input_layernorm.weight": f"blocks.{layer}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blocks.{layer}.ffn_norm.weight",
        }
        return mapping.get(leaf)
    return None
