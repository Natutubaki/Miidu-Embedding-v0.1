"""Span-Sequence Composer G (G1-Res, G1-Pure, and iso-param Order-Free G0)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from miidu_embedding.kaname.encoder_b2_biattn import RMSNorm, SwiGLU, TransformerBlock


@dataclass(frozen=True)
class ComposerConfig:
    variant: str  # "G1_res", "G1_pure", "G0_res", "G0_pure"
    in_dim: int
    d_model: int
    num_layers: int
    num_heads: int
    d_ff: int
    num_queries: int = 4
    out_dim: int = 768

    def __post_init__(self) -> None:
        if self.variant not in ("G1_res", "G1_pure", "G0_res", "G0_pure"):
            raise ValueError(f"Unsupported composer variant: {self.variant!r}")
        if self.is_attention and (self.d_model % self.num_heads != 0 or (self.d_model // self.num_heads) % 2 != 0):
            raise ValueError("G1 requires d_model % num_heads == 0 and even head_dim for RoPE")

    @property
    def is_attention(self) -> bool:
        return self.variant.startswith("G1")

    @property
    def use_residual_anchor(self) -> bool:
        return self.variant.endswith("_res")


class OrderFreeMLPBlock(nn.Module):
    """Per-span independent RMSNorm + SwiGLU block matching TransformerBlock params."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del pos_ids
        out = x + self.ffn(self.norm(x))
        return out * valid_mask.unsqueeze(-1).to(out.dtype)


def iso_g0_d_ff(d_model: int, d_ff_g1: int) -> int:
    """Compute d_ff for OrderFreeMLPBlock so block param count matches TransformerBlock."""
    g1_block = 2 * d_model + 4 * d_model * d_model + 3 * d_model * d_ff_g1
    rem = g1_block - d_model
    denom = 3 * d_model
    if rem % denom != 0:
        raise ValueError(
            f"Exact G0 iso-param match requires (g1_block - d_model) % (3*d_model) == 0, got rem={rem}"
        )
    return rem // denom


class SpanSequenceComposer(nn.Module):
    """Bidirectional RoPE Span Composer (or Order-Free G0 control) mapping span features to 768-d."""

    def __init__(self, config: ComposerConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        k_q = config.num_queries

        self.in_proj = nn.Linear(config.in_dim, d, bias=True)
        self.in_norm = RMSNorm(d)

        if config.is_attention:
            self.layers = nn.ModuleList(
                [TransformerBlock(d, config.num_heads, config.d_ff) for _ in range(config.num_layers)]
            )
        else:
            self.layers = nn.ModuleList(
                [OrderFreeMLPBlock(d, config.d_ff) for _ in range(config.num_layers)]
            )

        self.final_norm = RMSNorm(d)
        self.readout_queries = nn.Parameter(torch.empty(k_q, d))
        nn.init.normal_(self.readout_queries, mean=0.0, std=1.0 / math.sqrt(d))
        self.pool_proj = nn.Linear((k_q + 1) * d, d, bias=True)
        self.pool_norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, config.out_dim, bias=False)
        if config.use_residual_anchor:
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02 / math.sqrt(d))
            self.alpha_res = nn.Parameter(torch.ones(()))
        else:
            self.alpha_res = None

    def forward(
        self,
        span_feats: torch.Tensor,
        span_mask: torch.Tensor,
        phys_pos: torch.Tensor,
        span_byte_lens: torch.Tensor,
        v_anchor: torch.Tensor | None = None,
        w_st: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compose span sequence [B, M, in_dim] into L2-normalized [B, 768] float32 vectors."""
        if (span_mask.sum(dim=1) == 0).any():
            raise ValueError("All-False span_mask row is not allowed")
        bsz, seq_len, _ = span_feats.shape
        mask_f = span_mask.unsqueeze(-1)

        # Stage 1: input projection + RMSNorm + optional post-RMSNorm ST boundary gate
        x = self.in_norm(self.in_proj(span_feats))
        if w_st is not None:
            x = x * w_st.unsqueeze(-1).to(x.dtype)
        x = x * mask_f.to(x.dtype)

        # Stage 2: Bidirectional RoPE Self-Attention or Order-Free MLP blocks
        if self.config.is_attention:
            for layer in self.layers:
                x = layer(x, valid_mask=span_mask, pos_ids=phys_pos, skip_first_rope=False)
                x = x * mask_f.to(x.dtype)
        else:
            for layer in self.layers:
                x = layer(x, valid_mask=span_mask, pos_ids=phys_pos)

        x = self.final_norm(x) * mask_f.to(x.dtype)

        # Stage 3: Multi-query Attention Readout + byte-length weighted mean
        d = self.config.d_model
        # scores: (B, K_q, M)
        scores = torch.einsum("bmd,qd->bqm", x.float(), self.readout_queries.float()) / math.sqrt(d)
        scores = scores.masked_fill(~span_mask.unsqueeze(1), float("-inf"))
        attn_w = torch.softmax(scores, dim=-1).to(x.dtype)  # (B, K_q, M)
        r_queries = torch.einsum("bqm,bmd->bqd", attn_w, x).reshape(bsz, self.config.num_queries * d)

        weights = (span_byte_lens.float() * span_mask.float()).clamp(min=0.0)
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        r_wmean = ((x.float() * weights.unsqueeze(-1)).sum(dim=1) / denom).to(x.dtype)

        pooled = self.pool_norm(self.pool_proj(torch.cat([r_queries, r_wmean], dim=-1)))
        u_g = self.out_proj(pooled).float()

        if self.alpha_res is not None:
            if v_anchor is None:
                raise ValueError("v_anchor is required for *_res composer variants")
            combined = self.alpha_res.float() * v_anchor.float() + u_g
            return F.normalize(combined, dim=-1)
        return F.normalize(u_g, dim=-1)
