"""Dictionary-free span segmentation: S_cp4, S_cp8, and S_dyn (BoundaryScorer + Constrained DP + ST)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from miidu_embedding.kaname.byte_features import bytes_to_bits
from miidu_embedding.kaname.encoder_b2_biattn import RMSNorm

MAX_SPAN_BYTES = 64


@dataclass(frozen=True)
class SpanSlice:
    """Half-open byte and Unicode codepoint interval for one span."""

    byte_start: int
    byte_end: int
    cp_start: int
    cp_end: int

    @property
    def byte_len(self) -> int:
        return self.byte_end - self.byte_start

    @property
    def cp_len(self) -> int:
        return self.cp_end - self.cp_start

    @property
    def phys_midpoint(self) -> float:
        """Segmentation-invariant RoPE coordinate normalized to 4-cp baseline."""
        return 0.5 * (self.cp_start + self.cp_end) / 4.0


def cp_byte_offsets(raw: bytes) -> list[int]:
    """Return strictly increasing UTF-8 codepoint byte offsets [0, ..., len(raw)]."""
    n = len(raw)
    if n == 0:
        raise ValueError("Empty byte sequence is not allowed")
    # Validate UTF-8 strictly once
    raw.decode("utf-8")
    offsets = [t for t in range(n) if (raw[t] & 0xC0) != 0x80]
    offsets.append(n)
    return offsets


def segment_fixed_cp(raw: bytes, k_cp: int) -> list[SpanSlice]:
    """Split raw UTF-8 bytes into non-empty chunks of at most k_cp codepoints (<= 64B)."""
    if k_cp < 1:
        raise ValueError(f"k_cp must be >= 1, got {k_cp}")
    offsets = cp_byte_offsets(raw)
    c_cp = len(offsets) - 1
    spans: list[SpanSlice] = []
    for cs in range(0, c_cp, k_cp):
        ce = min(c_cp, cs + k_cp)
        bs, be = offsets[cs], offsets[ce]
        if be - bs > MAX_SPAN_BYTES:
            # Should never happen for k_cp <= 16, guard by splitting at codepoint boundary
            cur = cs
            while cur < ce:
                nxt = cur + 1
                while nxt < ce and offsets[nxt + 1] - offsets[cur] <= MAX_SPAN_BYTES:
                    nxt += 1
                spans.append(SpanSlice(offsets[cur], offsets[nxt], cur, nxt))
                cur = nxt
        else:
            spans.append(SpanSlice(bs, be, cs, ce))
    return spans


class _ResidualDWConvBlock(nn.Module):
    """Depthwise Conv1d (k=5, bias=True) + Pointwise Linear + RMSNorm with padding mask."""

    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.dw_conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=dim,
            bias=True,
        )
        self.pw_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        y = self.dw_conv((x * mask_f).transpose(1, 2)).transpose(1, 2)
        y = F.gelu(y) * mask_f
        y = self.norm(self.pw_proj(y)) * mask_f
        return (x + y) * mask_f


class BoundaryScorer(nn.Module):
    """Table-free 9,729-param boundary scorer operating on raw UTF-8 bytes."""

    def __init__(self, d_b: int = 64) -> None:
        super().__init__()
        self.d_b = d_b
        self.in_proj = nn.Linear(8, d_b, bias=True)
        self.block1 = _ResidualDWConvBlock(d_b, dilation=1)
        self.block2 = _ResidualDWConvBlock(d_b, dilation=2)
        self.head = nn.Linear(d_b, 1, bias=True)

    def forward(
        self, byte_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (boundary_logits [B, N], trunk_features [B, N, d_b])."""
        mask_f = valid_mask.unsqueeze(-1).to(self.in_proj.weight.dtype)
        bits = bytes_to_bits(byte_ids, dtype=self.in_proj.weight.dtype)
        h = self.in_proj(bits) * mask_f
        h = self.block1(h, mask_f)
        h = self.block2(h, mask_f)
        logits = self.head(h).squeeze(-1)
        logits = logits.masked_fill(~valid_mask, 0.0)
        return logits, h


def dp_constrained_split(
    cp_offsets: list[int],
    internal_logits: list[float] | torch.Tensor,
    k_target: int,
) -> list[int]:
    """Exact M* = ceil(C_cp / k_target) backward DP maximizing boundary logit sum.

    Constraints per span [c_{m-1}, c_m):
      1 <= c_m - c_{m-1} <= 2 * k_target  AND  cp_offsets[c_m] - cp_offsets[c_{m-1}] <= 64.
    Tie-break: lexicographically earliest codepoint boundaries.
    Complexity: O(M* * C_cp * K).
    """
    if k_target not in (4, 8):
        raise ValueError(f"k_target must be 4 or 8, got {k_target}")
    c_cp = len(cp_offsets) - 1
    if c_cp < 1:
        raise ValueError("Need at least 1 codepoint")
    if isinstance(internal_logits, torch.Tensor):
        u_vals = [float(x) for x in internal_logits.detach().cpu().tolist()]
    else:
        u_vals = [float(x) for x in internal_logits]
    if len(u_vals) != max(0, c_cp - 1):
        raise ValueError(
            f"Expected {max(0, c_cp - 1)} internal logits for C_cp={c_cp}, got {len(u_vals)}"
        )

    m_star = (c_cp + k_target - 1) // k_target
    if m_star <= 1:
        if cp_offsets[c_cp] - cp_offsets[0] > MAX_SPAN_BYTES:
            return [s.cp_start for s in segment_fixed_cp(b"a" * c_cp, k_target)] + [c_cp]
        return [0, c_cp]

    max_cp_span = 2 * k_target
    u_arr = np.asarray(u_vals, dtype=np.float64)
    offs_np = np.asarray(cp_offsets, dtype=np.int64)

    # Precompute valid [i, i + d] transitions (d in 1..max_cp_span) respecting <= MAX_SPAN_BYTES
    d_arr = np.arange(1, max_cp_span + 1, dtype=np.int64)
    i_all = np.arange(c_cp + 1, dtype=np.int64)
    j_mat = i_all[:, None] + d_arr[None, :]
    j_clamped = np.minimum(j_mat, c_cp)
    byte_ok = (j_mat <= c_cp) & ((offs_np[j_clamped] - offs_np[:, None]) <= MAX_SPAN_BYTES)

    dp_next = np.full((c_cp + 1,), -np.inf, dtype=np.float64)
    i_tail_lo = max(0, c_cp - max_cp_span)
    i_tail = np.arange(i_tail_lo, c_cp, dtype=np.int64)
    ok_tail = (offs_np[c_cp] - offs_np[i_tail]) <= MAX_SPAN_BYTES
    dp_next[i_tail] = np.where(ok_tail, 0.0, -np.inf)

    choices = np.full((m_star, c_cp + 1), -1, dtype=np.int64)
    for m in range(m_star - 1, 0, -1):
        rem_min = m_star - m
        if m == 1:
            i_lo, i_hi = 0, 0
        else:
            i_lo = max(m - 1, c_cp - (rem_min + 1) * max_cp_span)
            i_hi = min((m - 1) * max_cp_span, c_cp - (rem_min + 1))
        if i_lo > i_hi:
            continue

        j_sub = j_mat[i_lo : i_hi + 1]
        ok_sub = byte_ok[i_lo : i_hi + 1] & (j_sub <= (c_cp - rem_min))
        j_safe = np.minimum(j_sub, max(0, c_cp - 1))
        u_idx = np.maximum(j_safe - 1, 0)
        cand = np.where(ok_sub, u_arr[u_idx] + dp_next[j_safe], -np.inf)

        best_d = np.argmax(cand, axis=1)
        row_idx = np.arange(cand.shape[0])
        best_val = cand[row_idx, best_d]
        valid_row = np.isfinite(best_val)

        dp_curr = np.full((c_cp + 1,), -np.inf, dtype=np.float64)
        dp_curr[i_lo : i_hi + 1] = np.where(valid_row, best_val, -np.inf)
        choices[m, i_lo : i_hi + 1] = np.where(
            valid_row, i_all[i_lo : i_hi + 1] + best_d + 1, -1
        )
        dp_next = dp_curr

    if not np.isfinite(dp_next[0]):
        raise RuntimeError(f"No feasible DP segmentation for C_cp={c_cp}, k_target={k_target}")

    bounds = [0]
    cur = 0
    for m in range(1, m_star):
        nxt = int(choices[m, cur])
        if nxt <= cur:
            raise RuntimeError(f"Invalid DP backpointer at m={m}, cur={cur}, nxt={nxt}")
        bounds.append(nxt)
        cur = nxt
    bounds.append(c_cp)
    return bounds


def segment_dynamic_single(
    raw: bytes,
    cp_offsets: list[int],
    logits_1d: torch.Tensor,
    trunk_2d: torch.Tensor,
    k_target: int,
) -> tuple[list[SpanSlice], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Segment one text via constrained DP, returning (spans, w_st [M], l_nov, l_bud).

    All tensor outputs are float32 with gradients flowing into BoundaryScorer via
    post-RMSNorm contrastive Straight-Through gates (and optional novelty/budget terms).
    """
    c_cp = len(cp_offsets) - 1
    device = logits_1d.device
    if c_cp <= 1:
        spans = [SpanSlice(0, len(raw), 0, c_cp)]
        w_st = torch.ones((1,), dtype=torch.float32, device=device)
        zero = logits_1d.new_zeros((), dtype=torch.float32)
        return spans, w_st, zero, zero

    internal_byte_idx = torch.tensor(cp_offsets[1:-1], dtype=torch.long, device=device)
    u_internal = logits_1d.float()[internal_byte_idx]  # (C_cp - 1,)
    probs_internal = torch.sigmoid(u_internal)

    bounds = dp_constrained_split(cp_offsets, u_internal, k_target)
    m_star = len(bounds) - 1

    spans = [
        SpanSlice(cp_offsets[bounds[m]], cp_offsets[bounds[m + 1]], bounds[m], bounds[m + 1])
        for m in range(m_star)
    ]

    half = probs_internal.new_tensor(0.5)
    cs_t = torch.tensor(bounds[:-1], dtype=torch.long, device=device)
    ce_t = torch.tensor(bounds[1:], dtype=torch.long, device=device)
    p_left = torch.where(cs_t == 0, half, probs_internal[(cs_t - 1).clamp(min=0)])
    p_right = torch.where(ce_t == c_cp, half, probs_internal[(ce_t - 1).clamp(min=0, max=max(0, c_cp - 2))])
    p_edge = 0.5 * (p_left + p_right)

    pref = torch.cat([probs_internal.new_zeros((1,)), probs_internal.cumsum(dim=0)], dim=0)
    int_cnt = (ce_t - cs_t - 1).clamp(min=0)
    int_sum = pref[(ce_t - 1).clamp(min=0)] - pref[cs_t]
    p_int = torch.where(
        int_cnt > 0,
        int_sum / int_cnt.clamp(min=1).to(torch.float32),
        probs_internal.new_zeros((m_star,)),
    )
    gate_t = p_edge - p_int
    w_st = 1.0 + (gate_t - gate_t.detach())

    # Novelty & budget auxiliary terms (stop-grad on trunk features; C_cp >= 2 guaranteed)
    prev_byte_idx = torch.tensor(cp_offsets[:-2], dtype=torch.long, device=device)
    with torch.no_grad():
        h_prev = trunk_2d[prev_byte_idx].float()
        h_curr = trunk_2d[internal_byte_idx].float()
        cos_adj = F.cosine_similarity(h_prev, h_curr, dim=-1)
        d_t = 0.5 * (1.0 - cos_adj).clamp(min=0.0, max=2.0)
        target_rate = float(m_star - 1) / float(c_cp - 1)
        mean_d = d_t.mean().clamp(min=1e-6)
        d_tilde = (d_t / mean_d * target_rate).clamp(min=0.0, max=1.0)

    l_nov = F.binary_cross_entropy_with_logits(u_internal, d_tilde)
    l_bud = (probs_internal.mean() - target_rate).pow(2)
    return spans, w_st, l_nov, l_bud
