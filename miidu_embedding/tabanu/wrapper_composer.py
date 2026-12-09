"""Long-context wrapper composer W_long (W0_res, W_pure, W_res) with I_vec0 / I_vec1 / I_mq4."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from miidu_embedding.kaname.encoder_b2_biattn import RMSNorm, TransformerBlock
from miidu_embedding.kaname.composer import OrderFreeMLPBlock, iso_g0_d_ff


class MQ4Tap(nn.Module):
    """Key-projected spatial-prior multi-query tap over E_base final_norm hidden states.

    Adds 264,196 parameters (Q_slot: 4x512, W_K: 512x512, log_sigma: 4) with 0 nn.Embedding.
    """

    def __init__(self, d_enc: int = 512, num_slots: int = 4) -> None:
        super().__init__()
        self.d_enc = d_enc
        self.num_slots = num_slots
        self.slot_queries = nn.Parameter(torch.empty(num_slots, d_enc))
        nn.init.normal_(self.slot_queries, mean=0.0, std=1.0 / math.sqrt(d_enc))
        self.k_proj = nn.Linear(d_enc, d_enc, bias=False)
        self.log_sigma = nn.Parameter(torch.zeros(num_slots))
        centers = torch.tensor([(k + 0.5) / float(num_slots) for k in range(num_slots)], dtype=torch.float32)
        self.register_buffer("centers", centers, persistent=False)
        off_diag = ~torch.eye(num_slots, dtype=torch.bool)
        self.register_buffer("off_diag_mask", off_diag, persistent=False)

    def forward(
        self,
        x_norm: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract 4 local slots [N_c, 4, d_enc] and sum of chunk slot-diversity penalties."""
        n_c, l_max, _ = x_norm.shape
        keys = self.k_proj(x_norm).float()  # (N_c, L_max, d_enc)
        content = torch.einsum("kd,nld->nkl", self.slot_queries.float(), keys) / math.sqrt(self.d_enc)

        lengths = valid_mask.sum(dim=1).clamp(min=1).float()  # (N_c,)
        denom = (lengths - 1.0).clamp(min=1.0).unsqueeze(1)  # (N_c, 1)
        pos = torch.arange(l_max, device=x_norm.device, dtype=torch.float32).unsqueeze(0)
        t_tilde = (pos / denom).clamp(0.0, 1.0)  # (N_c, L_max)

        sigma_exp = torch.exp(self.log_sigma.float()).view(1, self.num_slots, 1)
        diff = t_tilde.unsqueeze(1) - self.centers.view(1, self.num_slots, 1)
        spatial_bias = -sigma_exp * (diff * diff)

        scores = (content + spatial_bias).masked_fill(~valid_mask.unsqueeze(1), float("-inf"))
        attn = torch.softmax(scores, dim=-1)  # (N_c, K, L_max) in fp32
        slots = torch.einsum("nkl,nld->nkd", attn, x_norm.float())

        # Chunk-wise slot diversity penalty: mean_{k != k'} <A_k/||A_k||, A_{k'}/||A_{k'}||>^2
        a_norm = attn / attn.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        gram = torch.bmm(a_norm, a_norm.transpose(1, 2))  # (N_c, K, K)
        k_div = float(self.num_slots * (self.num_slots - 1))
        ell_per_chunk = (gram.pow(2) * self.off_diag_mask.unsqueeze(0)).sum(dim=(1, 2)) / k_div
        return slots, ell_per_chunk.sum(), attn


@dataclass(frozen=True)
class WrapperConfig:
    variant: str  # "W_res", "W_pure", "W0_res"
    interface_mode: str  # "I_vec0", "I_vec1", "I_mq4"
    d_model: int = 512
    num_layers: int = 2
    num_heads: int = 8
    d_ff: int = 896
    num_queries: int = 4
    out_dim: int = 768
    d_enc: int = 512
    num_slots: int = 4

    def __post_init__(self) -> None:
        if self.variant not in ("W_res", "W_pure", "W0_res"):
            raise ValueError(f"Unsupported wrapper variant: {self.variant!r}")
        if self.interface_mode not in ("I_vec0", "I_vec1", "I_mq4"):
            raise ValueError(f"Unsupported interface_mode: {self.interface_mode!r}")
        if self.is_attention and (
            self.d_model % self.num_heads != 0 or (self.d_model // self.num_heads) % 2 != 0
        ):
            raise ValueError("Attention wrapper requires d_model % num_heads == 0 and even head_dim for RoPE")

    @property
    def is_attention(self) -> bool:
        return self.variant in ("W_res", "W_pure")

    @property
    def use_residual_anchor(self) -> bool:
        return self.variant in ("W_res", "W0_res")

    @property
    def in_dim(self) -> int:
        if self.interface_mode == "I_vec0":
            return 768 + 5  # 773
        if self.interface_mode == "I_vec1":
            return 768 + self.d_enc + 5  # 1285
        return self.d_enc + 5 + self.num_slots  # 521


class LongWrapperComposer(nn.Module):
    """Bidirectional continuous-RoPE chunk composer W_long (or iso-param Order-Free W0)."""

    def __init__(self, config: WrapperConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        k_q = config.num_queries

        self.mq4_tap: MQ4Tap | None = (
            MQ4Tap(d_enc=config.d_enc, num_slots=config.num_slots)
            if config.interface_mode == "I_mq4"
            else None
        )

        self.in_proj = nn.Linear(config.in_dim, d, bias=True)
        self.in_norm = RMSNorm(d)

        if config.is_attention:
            self.layers = nn.ModuleList(
                [TransformerBlock(d, config.num_heads, config.d_ff) for _ in range(config.num_layers)]
            )
        else:
            d_ff_iso = iso_g0_d_ff(d, config.d_ff)
            self.layers = nn.ModuleList(
                [OrderFreeMLPBlock(d, d_ff_iso) for _ in range(config.num_layers)]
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
        seq_feats: torch.Tensor,
        seq_mask: torch.Tensor,
        phys_pos: torch.Tensor,
        seq_weights: torch.Tensor,
        v_anchor: torch.Tensor | None = None,
        *,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compose [B, M, in_dim] chunk/slot sequences into L2-normalized [B, 768] float32 vectors."""
        if (seq_mask.sum(dim=1) == 0).any():
            raise ValueError("All-False seq_mask row is not allowed")
        bsz, _, _ = seq_feats.shape
        mask_f = seq_mask.unsqueeze(-1)

        x = self.in_norm(self.in_proj(seq_feats)) * mask_f.to(self.in_proj.weight.dtype)

        if self.config.is_attention:
            for layer in self.layers:
                x = layer(x, valid_mask=seq_mask, pos_ids=phys_pos, skip_first_rope=False)
                x = x * mask_f.to(x.dtype)
        else:
            for layer in self.layers:
                x = layer(x, valid_mask=seq_mask, pos_ids=phys_pos)

        x = self.final_norm(x) * mask_f.to(x.dtype)

        d = self.config.d_model
        scores = torch.einsum("bmd,qd->bqm", x.float(), self.readout_queries.float()) / math.sqrt(d)
        scores = scores.masked_fill(~seq_mask.unsqueeze(1), float("-inf"))
        attn_w = torch.softmax(scores, dim=-1).to(x.dtype)
        r_queries = torch.einsum("bqm,bmd->bqd", attn_w, x).reshape(bsz, self.config.num_queries * d)

        weights = (seq_weights.float() * seq_mask.float()).clamp(min=0.0)
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        r_wmean = ((x.float() * weights.unsqueeze(-1)).sum(dim=1) / denom).to(x.dtype)

        pooled = self.pool_norm(self.pool_proj(torch.cat([r_queries, r_wmean], dim=-1)))
        u_w = self.out_proj(pooled).float()

        if self.alpha_res is not None:
            if v_anchor is None:
                raise ValueError("v_anchor is required for residual wrapper variants")
            combined = self.alpha_res.float() * v_anchor.float() + u_w
            out = F.normalize(combined, dim=-1)
        else:
            out = F.normalize(u_w, dim=-1)

        if return_attn_weights:
            return out, attn_w.float()
        return out
