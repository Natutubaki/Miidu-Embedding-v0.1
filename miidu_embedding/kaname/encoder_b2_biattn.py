"""B2a (Final Attention Pool) and B2b (Full-Layer Latent Query Bidirectional Attention)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .byte_features import bytes_to_bits


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(x.dtype) * self.weight


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    base: float = 10000.0,
    skip_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D Rotary Position Embedding to Q and K: (B, H, L, head_dim).

    pos_ids: (B, L) integer/float byte offsets for the sequence (excluding query if skip_first=True).
    If skip_first=True, index 0 is the latent query and receives NO RoPE rotation, while
    indices 1..L-1 receive RoPE using pos_ids[:, :].
    """
    head_dim = q.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half)
    )
    if skip_first:
        q_head, q_rest = q[:, :, :1, :], q[:, :, 1:, :]
        k_head, k_rest = k[:, :, :1, :], k[:, :, 1:, :]
        angles = pos_ids.float().unsqueeze(-1) * inv_freq.view(1, 1, half)
        cos = angles.cos().unsqueeze(1).to(q.dtype)
        sin = angles.sin().unsqueeze(1).to(q.dtype)
        q_rot = _rotate_half_apply(q_rest, cos, sin)
        k_rot = _rotate_half_apply(k_rest, cos, sin)
        return torch.cat([q_head, q_rot], dim=2), torch.cat([k_head, k_rot], dim=2)

    angles = pos_ids.float().unsqueeze(-1) * inv_freq.view(1, 1, half)
    cos = angles.cos().unsqueeze(1).to(q.dtype)
    sin = angles.sin().unsqueeze(1).to(q.dtype)
    return _rotate_half_apply(q, cos, sin), _rotate_half_apply(k, cos, sin)


def _rotate_half_apply(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class BidirectionalRoPEAttention(nn.Module):
    """Bidirectional Multi-Head Self-Attention with RoPE and explicit padding mask."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        pos_ids: torch.Tensor,
        skip_first_rope: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, pos_ids, skip_first=skip_first_rope)

        # attn_mask: True means allowed to attend; shape (B, 1, 1, L) broadcasts over Q and heads
        attn_mask = valid_mask.unsqueeze(1).unsqueeze(2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Bidirectional Transformer block."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = BidirectionalRoPEAttention(d_model, num_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        pos_ids: torch.Tensor,
        skip_first_rope: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            valid_mask=valid_mask,
            pos_ids=pos_ids,
            skip_first_rope=skip_first_rope,
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LocalByteConvStem(nn.Module):
    """Stage 1: 8-bit input projection + parallel depthwise Conv1d (k=3,5) + pointwise + RMSNorm."""

    def __init__(self, d_model: int, use_byte_table: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_byte_table = use_byte_table
        if use_byte_table:
            self.in_proj = nn.Embedding(256, d_model)
        else:
            self.in_proj = nn.Linear(8, d_model, bias=True)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=True)
        self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model, bias=True)
        self.stem_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.stem_norm = RMSNorm(d_model)

    def forward(self, byte_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1)
        if self.use_byte_table:
            x = self.in_proj(byte_ids)
        else:
            phi = bytes_to_bits(byte_ids, dtype=self.in_proj.weight.dtype)
            x = self.in_proj(phi)
        x = x * mask_f.to(x.dtype)
        xt = x.transpose(1, 2)
        c3 = self.conv3(xt)
        c5 = self.conv5(xt)
        cat = torch.cat([c3, c5], dim=1).transpose(1, 2)
        out = self.stem_norm(self.stem_proj(cat))
        return out * mask_f.to(out.dtype)


@dataclass(frozen=True)
class B2Config:
    variant: str  # "B2a" or "B2b"
    d_model: int
    num_layers: int
    num_heads: int
    d_ff: int
    out_dim: int = 768
    use_byte_table: bool = False


MODEL_SCALES: dict[str, dict[str, int]] = {
    "micro": {"d_model": 96, "num_layers": 2, "num_heads": 4, "d_ff": 160},
    "tiny": {"d_model": 160, "num_layers": 3, "num_heads": 4, "d_ff": 252},
    "small": {"d_model": 256, "num_layers": 4, "num_heads": 8, "d_ff": 384},
    "base": {"d_model": 384, "num_layers": 4, "num_heads": 8, "d_ff": 704},
}

EXPECTED_B2_PARAMS: dict[str, int] = {
    "micro": 279_072,
    "tiny": 900_000,
    "small": 2_694_912,
    "base": 6_499_968,
}


class B2Encoder(nn.Module):
    """Bidirectional RoPE Byte Encoder supporting B2a and B2b."""

    def __init__(self, config: B2Config) -> None:
        super().__init__()
        if config.variant not in ("B2a", "B2b"):
            raise ValueError(f"Unsupported B2 variant: {config.variant}")
        self.config = config
        d = config.d_model

        self.stem = LocalByteConvStem(d, use_byte_table=config.use_byte_table)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(d, config.num_heads, config.d_ff)
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = RMSNorm(d)
        self.readout_query = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.readout_query, mean=0.0, std=1.0 / math.sqrt(d))
        self.pool_proj = nn.Linear(2 * d, d, bias=True)
        self.out_proj = nn.Linear(d, config.out_dim, bias=False)

    def encode_stem(self, byte_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Run Stage 1 (In + Conv Stem)."""
        return self.stem(byte_ids, valid_mask)

    def forward_from_tokens(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Stage 2 (Transformer) and Stage 3 (Pool + Out768) from token/patch features."""
        if (valid_mask.sum(dim=1) == 0).any():
            raise ValueError("Empty input sequence (all-False valid_mask row) is not allowed")
        bsz, seq_len, d = h.shape
        if pos_ids is None:
            pos_ids = torch.arange(seq_len, device=h.device).unsqueeze(0).expand(bsz, seq_len)

        if self.config.variant == "B2a":
            x = h
            for layer in self.layers:
                x = layer(x, valid_mask=valid_mask, pos_ids=pos_ids, skip_first_rope=False)
            x = self.final_norm(x)

            # Single-query attention pooling over valid positions
            scores = (x.float() * self.readout_query.float()).sum(dim=-1) / math.sqrt(d)
            scores = scores.masked_fill(~valid_mask, float("-inf"))
            attn_w = torch.softmax(scores, dim=-1).to(x.dtype)
            h_att = (attn_w.unsqueeze(-1) * x).sum(dim=1)
            denom = valid_mask.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
            h_mean = (x * valid_mask.unsqueeze(-1).to(x.dtype)).sum(dim=1) / denom
            pooled = self.pool_proj(torch.cat([h_att, h_mean], dim=-1))
            return F.normalize(self.out_proj(pooled).float(), dim=-1)

        # B2b: Prepend latent query q_emb at index 0 for all L layers
        q_tok = self.readout_query.to(h.dtype).view(1, 1, d).expand(bsz, 1, d)
        x = torch.cat([q_tok, h], dim=1)
        q_valid = torch.ones((bsz, 1), dtype=torch.bool, device=valid_mask.device)
        full_mask = torch.cat([q_valid, valid_mask], dim=1)
        for layer in self.layers:
            x = layer(x, valid_mask=full_mask, pos_ids=pos_ids, skip_first_rope=True)
        x = self.final_norm(x)

        h_q = x[:, 0, :]
        h_bytes = x[:, 1:, :]
        denom = valid_mask.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
        h_mean = (h_bytes * valid_mask.unsqueeze(-1).to(x.dtype)).sum(dim=1) / denom
        pooled = self.pool_proj(torch.cat([h_q, h_mean], dim=-1))
        return F.normalize(self.out_proj(pooled).float(), dim=-1)

    def forward(
        self,
        byte_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.encode_stem(byte_ids, valid_mask)
        return self.forward_from_tokens(h, valid_mask, pos_ids=pos_ids)


def build_b2_model(
    variant: str, scale: str, *, use_byte_table: bool = False
) -> B2Encoder:
    """Instantiate B2a or B2b at a named scale ('micro', 'tiny', 'small', 'base')."""
    if scale not in MODEL_SCALES:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {tuple(MODEL_SCALES)}")
    params = MODEL_SCALES[scale]
    cfg = B2Config(
        variant=variant,
        d_model=params["d_model"],
        num_layers=params["num_layers"],
        num_heads=params["num_heads"],
        d_ff=params["d_ff"],
        use_byte_table=use_byte_table,
    )
    return B2Encoder(cfg)
