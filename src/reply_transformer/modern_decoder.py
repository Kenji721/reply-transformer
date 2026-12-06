"""Modern causal decoder (RoPE, pre-RMSNorm, SwiGLU, Flash SDPA, tied embeddings).

Designed for RunPod CUDA BF16 training (`torch.compile`) and local Apple Silicon
post-training / evaluation with optional per-block activation checkpointing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModernDecoderConfig:
    vocab_size: int = 8192
    context: int = 1024
    width: int = 768
    heads: int = 12
    layers: int = 24
    ff_width: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.width % self.heads != 0:
            raise ValueError(f"width ({self.width}) must be divisible by heads ({self.heads})")
        if (self.width // self.heads) % 2 != 0:
            raise ValueError(f"head_dim ({self.width // self.heads}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModernDecoderConfig:
        valid = {field: data[field] for field in cls.__dataclass_fields__ if field in data}
        return cls(**valid)


class RMSNorm(nn.Module):
    """Pre-norm RMSNorm with FP32 variance accumulation for BF16 stability."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(dtype=x.dtype) * self.weight


def precompute_rope_cache(
    context: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 cosine and sine tables of shape `(1, 1, context, head_dim // 2)`."""
    positions = torch.arange(context, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(positions, inv_freq)
    return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to `x` of shape `(batch, heads, seq_len, head_dim)`."""
    half = x.shape[-1] // 2
    x_fp32 = x.float()
    x1 = x_fp32[..., :half]
    x2 = x_fp32[..., half:]
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModernDecoderConfig) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.width = cfg.width
        self.qkv_proj = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.o_proj = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, seq_len, width = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(width, dim=-1)
        q = q.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        merged = attended.transpose(1, 2).contiguous().view(batch, seq_len, width)
        return self.o_proj(merged)

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Incremental attention step using cached `(key, value)` tensors."""
        batch, seq_len, width = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(width, dim=-1)
        q = q.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is None:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            present_kv = (k, v)
        else:
            past_len = past_kv[0].size(2)
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
            present_kv = (k, v)
            if seq_len == 1:
                attended = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            else:
                q_pos = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(past_len + seq_len, device=x.device).unsqueeze(0)
                mask = k_pos <= q_pos
                attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)

        merged = attended.transpose(1, 2).contiguous().view(batch, seq_len, width)
        return self.o_proj(merged), present_kv


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModernDecoderConfig) -> None:
        super().__init__()
        self.ff_width = cfg.ff_width
        self.gate_up_proj = nn.Linear(cfg.width, 2 * cfg.ff_width, bias=False)
        self.down_proj = nn.Linear(cfg.ff_width, cfg.width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).split(self.ff_width, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModernDecoderConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Incremental decoder block forward pass returning updated KV tensors."""
        attn_out, present_kv = self.attn.forward_cached(self.norm1(x), cos, sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, present_kv


class ModernDecoder(nn.Module):
    """Tied-embedding causal Transformer decoder with RoPE, RMSNorm, and SwiGLU."""

    def __init__(self, cfg: ModernDecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False

        self.token = nn.Embedding(cfg.vocab_size, cfg.width)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.layers)])
        self.norm = RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token.weight  # tied input/output embeddings

        cos, sin = precompute_rope_cache(cfg.context, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        base_std = 0.02
        resid_std = base_std / math.sqrt(2.0 * self.cfg.layers)
        nn.init.normal_(self.token.weight, mean=0.0, std=base_std)
        for block in self.blocks:
            nn.init.normal_(block.attn.qkv_proj.weight, mean=0.0, std=base_std)
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.gate_up_proj.weight, mean=0.0, std=base_std)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=resid_std)
            nn.init.ones_(block.norm1.weight)
            nn.init.ones_(block.norm2.weight)
        nn.init.ones_(self.norm.weight)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """Apply weight decay to 2D matrix weights only; exempt 1D RMSNorm weights."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        seen: set[int] = set()
        for param in self.parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.dim() >= 2:
                decay.append(param)
            else:
                no_decay.append(param)
        return [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        seq_len = ids.size(1)
        if seq_len > self.cfg.context:
            raise ValueError(f"Sequence length {seq_len} exceeds model context {self.cfg.context}")

        x = self.token(ids)
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)

        x = self.norm(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits

        loss = F.cross_entropy(
            logits.float().reshape(-1, self.cfg.vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss

    def forward_cached(
        self,
        ids: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental forward pass with KV caching for fast autoregressive decoding."""
        if past_kvs is not None and len(past_kvs) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} KV cache entries, got {len(past_kvs)}")
        past_len = 0 if past_kvs is None else past_kvs[0][0].size(2)
        seq_len = ids.size(1)
        if past_len + seq_len > self.cfg.context:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds model context {self.cfg.context}"
            )

        x = self.token(ids)
        cos = self.rope_cos[:, :, past_len : past_len + seq_len, :]
        sin = self.rope_sin[:, :, past_len : past_len + seq_len, :]

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            past_kv = None if past_kvs is None else past_kvs[idx]
            x, present_kv = block.forward_cached(x, cos, sin, past_kv=past_kv)
            new_kvs.append(present_kv)

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits, new_kvs
