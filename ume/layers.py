"""Neural building blocks for Ume v1.

Only four primitives are used and every one of them is standard modern
transformer practice:

* :class:`RMSNorm`   - root mean square layer norm (no mean subtraction)
* :func:`build_rope_cache` / :func:`apply_rope` - rotary position embedding
* :class:`CausalSelfAttention` - grouped query attention with a KV cache
* :class:`SwiGLU` - gated feed forward network

There is no memory module of any kind: context handling is entirely the
attention window.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ume.config import ModelConfig


class RMSNorm(nn.Module):
    """Root mean square normalisation, numerically identical to the Llama form."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)

    def extra_repr(self) -> str:  # pragma: no cover - debugging helper
        return f"dim={self.weight.numel()}, eps={self.eps}"


def build_rope_cache(
    head_dim: int, max_seq_len: int, theta: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cosine/sine tables for rotary embeddings.

    The layout matches the ``rotate_half`` convention used by Llama style
    checkpoints so that external weights can be loaded without any conversion.
    """
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to query and key tensors."""
    cos = cos[positions].to(query.dtype)
    sin = sin[positions].to(query.dtype)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return query * cos + rotate_half(query) * sin, key * cos + rotate_half(key) * sin


def repeat_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    """Expand grouped key/value heads to the full query head count."""
    if groups == 1:
        return x
    batch, heads, seq, dim = x.shape
    x = x[:, :, None, :, :].expand(batch, heads, groups, seq, dim)
    return x.reshape(batch, heads * groups, seq, dim)


def causal_mask(
    query_len: int, key_len: int, device: torch.device
) -> torch.Tensor:
    """Boolean mask that keeps the causal structure for cached decoding."""
    query_pos = torch.arange(query_len, device=device) + (key_len - query_len)
    key_pos = torch.arange(key_len, device=device)
    return key_pos[None, :] <= query_pos[:, None]


class CausalSelfAttention(nn.Module):
    """Grouped query attention with an optional key/value cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.groups = config.kv_groups

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        cache: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin, positions)

        if cache is not None:
            past_k, past_v = cache[0], cache[1]
            if past_k is not None:
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)
            cache[0], cache[1] = k, v

        k = repeat_kv(k, self.groups)
        v = repeat_kv(v, self.groups)

        past_len = 0 if cache is None or cache[0] is None else int(cache[0].shape[-2])
        if past_len == 0 and seq > 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = causal_mask(seq, k.shape[-2], q.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(batch, seq, -1)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """Gated feed forward network: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
