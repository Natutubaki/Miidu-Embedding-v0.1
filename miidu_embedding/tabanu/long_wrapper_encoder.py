"""Unified Phase 20 model M_p20 = W_long o E_base with strict <=1,024B bypass & sorted micro-batching."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from miidu_embedding.kaname.byte_features import pad_byte_batch
from miidu_embedding.kaname.encoder_b2_biattn import B2Config, B2Encoder
from miidu_embedding.kaname.hierarchical_encoder import assert_strictly_table_free

from .chunk_packer import L_BYPASS, PACK_MODES, ChunkSlice, pack_chunks, truncate_utf8_prefix_bytes
from .wrapper_composer import LongWrapperComposer, WrapperConfig

ROOT = Path(__file__).resolve().parents[3]

C1B_CHECKPOINT_REGISTRY: dict[int, dict[str, str]] = {
    11: {
        "path": "experiments/phase19/results/19E/checkpoints/C1b_seed11.pt",
        "sha256": "1f315fd8b8a94eef38fda2590c0ddc26d44f129dc7ec326adc221e6c757bb957",
        "ancestor_sha256": "16fd1486c72f004471688c499f3c22cb9a33d2aee0bfd18b9ca50eeec0fb5fa5",
    },
    22: {
        "path": "experiments/phase19/results/19E/checkpoints/C1b_seed22.pt",
        "sha256": "97ef62c17661c9e771c26adb692b5e668dfd62b270e77a3d3279a744679562a4",
        "ancestor_sha256": "8852db228490691e0b6f395c86e0ae1042f9b062ccea86a96f7c160fce0a9762",
    },
    33: {
        "path": "experiments/phase19/results/19E/checkpoints/C1b_seed33.pt",
        "sha256": "38aa1f8f660816a7ef202b032c2b7920fc494bf6aa4e21d72ed33d32fc833a97",
        "ancestor_sha256": "9f7258179ef66ad5666d4acadaea0a574640e92abbb13160747530e32308e97a",
    },
}

E_BASE_CONFIG = B2Config(
    variant="B2a",
    d_model=512,
    num_layers=5,
    num_heads=8,
    d_ff=1120,
    out_dim=768,
    use_byte_table=False,
)

EXPECTED_PHASE20_PARAMS: dict[str, int] = {
    "C1_Trunc1024": 15_303_168,
    "C0_MeanPool": 15_303_168,
    "C2_DirectLong": 15_303_168,
    "W0_OrderFree_L2_I0": 22_259_201,
    "W_L2_I0_pure": 22_259_200,
    "W_L2_I0": 22_259_201,
    "W_L3_I0": 24_685_057,
    "W_L2_I1": 22_521_345,
    "W_L3_I1": 24_947_201,
    "W_L2_MQ4": 22_394_373,
    "W_L3_MQ4": 24_820_229,
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_c1b_base_weights(
    encoder: B2Encoder,
    seed: int,
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Strictly verify SHA-256 and load Phase 19 C1b weights into E_base."""
    if seed not in C1B_CHECKPOINT_REGISTRY:
        raise ValueError(f"Unsupported C1b seed {seed}; expected {tuple(C1B_CHECKPOINT_REGISTRY)}")
    meta = C1B_CHECKPOINT_REGISTRY[seed]
    ckpt_path = (root / meta["path"]).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing C1b checkpoint: {ckpt_path}")
    actual_sha = _file_sha256(ckpt_path)
    if actual_sha.lower() != meta["sha256"].lower():
        raise ValueError(f"SHA-256 mismatch for {ckpt_path}: {actual_sha} != {meta['sha256']}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw_state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    enc_state = {
        (k[len("encoder.") :] if k.startswith("encoder.") else k): v
        for k, v in raw_state.items()
    }
    encoder.load_state_dict(enc_state, strict=True)
    return {
        "seed": seed,
        "path": meta["path"],
        "checkpoint_sha256": actual_sha,
        "ancestor_sha256": meta["ancestor_sha256"],
    }


def encode_b2_with_hidden_taps(
    encoder: B2Encoder,
    byte_ids: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run B2a E_base returning (z_norm [N,768], u_prenorm [N,768], pooled [N,512], x_final_norm_masked [N,L,512])."""
    if encoder.config.variant != "B2a":
        raise ValueError("encode_b2_with_hidden_taps requires variant='B2a'")
    if (valid_mask.sum(dim=1) == 0).any():
        raise ValueError("Empty sequence row in encode_b2_with_hidden_taps")

    h = encoder.encode_stem(byte_ids, valid_mask)
    bsz, seq_len, d = h.shape
    pos_ids = torch.arange(seq_len, device=h.device).unsqueeze(0).expand(bsz, seq_len)
    x = h
    for layer in encoder.layers:
        x = layer(x, valid_mask=valid_mask, pos_ids=pos_ids, skip_first_rope=False)
    x_norm = encoder.final_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)

    scores = (x_norm.float() * encoder.readout_query.float()).sum(dim=-1) / math.sqrt(d)
    scores = scores.masked_fill(~valid_mask, float("-inf"))
    attn_w = torch.softmax(scores, dim=-1).to(x_norm.dtype)
    h_att = (attn_w.unsqueeze(-1) * x_norm).sum(dim=1)
    denom = valid_mask.sum(dim=1, keepdim=True).clamp(min=1).to(x_norm.dtype)
    h_mean = (x_norm * valid_mask.unsqueeze(-1).to(x_norm.dtype)).sum(dim=1) / denom
    pooled = encoder.pool_proj(torch.cat([h_att, h_mean], dim=-1))
    u_prenorm = encoder.out_proj(pooled).float()
    z_norm = F.normalize(u_prenorm, dim=-1)
    return z_norm, u_prenorm, pooled, x_norm


@dataclass(frozen=True)
class Phase20ModelConfig:
    arch_mode: str  # "trunc1024", "mean_pool", "direct_long", "wrapped"
    pack_mode: str = "sentpack_1024"
    bypass_bytes: int = L_BYPASS
    wrapper_variant: str = "W_res"  # "W_res", "W_pure", "W0_res"
    interface_mode: str = "I_vec0"  # "I_vec0", "I_vec1", "I_mq4"
    wrapper_d: int = 512
    wrapper_layers: int = 2
    wrapper_heads: int = 8
    wrapper_d_ff: int = 896
    wrapper_queries: int = 4

    def __post_init__(self) -> None:
        if self.arch_mode not in ("trunc1024", "mean_pool", "direct_long", "wrapped"):
            raise ValueError(f"Unsupported arch_mode: {self.arch_mode!r}")
        if self.pack_mode not in PACK_MODES:
            raise ValueError(f"Unsupported pack_mode: {self.pack_mode!r}")
        if self.bypass_bytes != L_BYPASS:
            raise ValueError(f"Plan.md fixes L_bypass == {L_BYPASS}, got {self.bypass_bytes}")

    def build_wrapper_config(self) -> WrapperConfig:
        return WrapperConfig(
            variant=self.wrapper_variant,
            interface_mode=self.interface_mode,
            d_model=self.wrapper_d,
            num_layers=self.wrapper_layers,
            num_heads=self.wrapper_heads,
            d_ff=self.wrapper_d_ff,
            num_queries=self.wrapper_queries,
            out_dim=768,
            d_enc=E_BASE_CONFIG.d_model,
            num_slots=4,
        )


def preset_phase20_config(preset_name: str, **overrides: Any) -> Phase20ModelConfig:
    presets: dict[str, dict[str, Any]] = {
        "C1_Trunc1024": dict(arch_mode="trunc1024"),
        "C0_MeanPool": dict(arch_mode="mean_pool", pack_mode="sentpack_1024"),
        "C2_DirectLong": dict(arch_mode="direct_long"),
        "W0_OrderFree_L2_I0": dict(
            arch_mode="wrapped", wrapper_variant="W0_res", interface_mode="I_vec0", wrapper_layers=2
        ),
        "W_L2_I0_pure": dict(
            arch_mode="wrapped", wrapper_variant="W_pure", interface_mode="I_vec0", wrapper_layers=2
        ),
        "W_L2_I0": dict(
            arch_mode="wrapped", wrapper_variant="W_res", interface_mode="I_vec0", wrapper_layers=2
        ),
        "W_L3_I0": dict(
            arch_mode="wrapped", wrapper_variant="W_res", interface_mode="I_vec0", wrapper_layers=3
        ),
        "W_L2_I1": dict(
            arch_mode="wrapped", wrapper_variant="W_res", interface_mode="I_vec1", wrapper_layers=2
        ),
        "W_L3_I1": dict(
            arch_mode="wrapped", wrapper_variant="W_res", interface_mode="I_vec1", wrapper_layers=3
        ),
        "W_L2_MQ4": dict(
            arch_mode="wrapped", wrapper_variant="W_res", interface_mode="I_mq4", wrapper_layers=2
        ),
        "W_L3_MQ4": dict(
            arch_mode="wrapped", wrapper_variant="W_res", interface_mode="I_mq4", wrapper_layers=3
        ),
    }
    if preset_name not in presets:
        raise ValueError(f"Unknown preset {preset_name!r}; expected {tuple(presets)}")
    kw = dict(presets[preset_name])
    kw.update(overrides)
    return Phase20ModelConfig(**kw)


@dataclass
class Phase20ForwardOut:
    embeddings: torch.Tensor
    short_z: torch.Tensor | None = None
    short_z_ref: torch.Tensor | None = None
    short_count: int = 0
    long_chunk_count: int = 0
    wrapper_called_count: int = 0
    slot_div_sum: torch.Tensor | None = None
    long_chunk_ranges: tuple[tuple[tuple[int, int], ...], ...] = ()
    long_chunk_encoded_ranges: tuple[tuple[tuple[int, int], ...], ...] = ()


def build_chunk_geom_features(
    owned_starts: torch.Tensor,
    owned_ends: torch.Tensor,
    doc_totals: torch.Tensor,
    u_norms: torch.Tensor,
) -> torch.Tensor:
    """Build 5-D deterministic chunk geometry features psi_chunk(c_n)."""
    l_n = (owned_ends - owned_starts).float()
    l_tot = doc_totals.float().clamp(min=1.0)
    return torch.stack(
        [
            torch.log2(1.0 + l_n) / 10.0,
            l_n / l_tot,
            owned_starts.float() / l_tot,
            owned_ends.float() / l_tot,
            torch.log1p(u_norms.float()) / 4.0,
        ],
        dim=-1,
    )


class Phase20LongWrapperEncoder(nn.Module):
    """M_p20 = W_long o E_base with strict <=1,024B bypass and sorted chunk micro-batching."""

    def __init__(self, config: Phase20ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = B2Encoder(E_BASE_CONFIG)
        self.wrapper: LongWrapperComposer | None = (
            LongWrapperComposer(config.build_wrapper_config())
            if config.arch_mode == "wrapped"
            else None
        )
        assert_strictly_table_free(self)

    def freeze_encoder(self, freeze: bool = True) -> None:
        self.encoder.requires_grad_(not freeze)
        if freeze:
            self.encoder.eval()

    def _encoder_requires_grad(self) -> bool:
        return any(p.requires_grad for p in self.encoder.parameters())

    def _run_sorted_chunks(
        self,
        chunk_bytes_list: list[bytes],
        device: torch.device,
        *,
        max_chunk_bytes_per_call: int = 16_384,
        max_chunk_items: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Encode flattened chunks sorted by byte length and scatter back to input order."""
        n_c = len(chunk_bytes_list)
        order = sorted(range(n_c), key=lambda i: len(chunk_bytes_list[i]))
        need_p = self.config.arch_mode == "wrapped" and self.config.interface_mode == "I_vec1"
        need_mq4 = (
            self.config.arch_mode == "wrapped"
            and self.config.interface_mode == "I_mq4"
            and self.wrapper is not None
            and self.wrapper.mq4_tap is not None
        )
        enc_grad = self._encoder_requires_grad()

        z_list: list[torch.Tensor] = []
        u_norm_list: list[torch.Tensor] = []
        p_list: list[torch.Tensor] = []
        slots_list: list[torch.Tensor] = []
        div_sums: list[torch.Tensor] = []

        idx = 0
        while idx < n_c:
            cur_max_b = len(chunk_bytes_list[order[idx]])
            bs = 0
            while idx + bs < n_c and bs < max_chunk_items:
                nxt_max_b = max(cur_max_b, len(chunk_bytes_list[order[idx + bs]]))
                if bs > 0 and (bs + 1) * nxt_max_b > max_chunk_bytes_per_call:
                    break
                cur_max_b = nxt_max_b
                bs += 1
            sub_idxs = order[idx : idx + bs]
            sub_bytes = [chunk_bytes_list[i] for i in sub_idxs]
            b_ids, v_mask = pad_byte_batch(sub_bytes, device=device, max_len_bytes=L_BYPASS)
            if enc_grad:
                z_b, u_b, p_b, x_b = encode_b2_with_hidden_taps(self.encoder, b_ids, v_mask)
            else:
                with torch.no_grad():
                    z_b, u_b, p_b, x_b = encode_b2_with_hidden_taps(self.encoder, b_ids, v_mask)
            z_list.append(z_b)
            u_norm_list.append(u_b.norm(dim=-1))
            if need_p:
                p_list.append(p_b.float())
            if need_mq4:
                assert self.wrapper is not None and self.wrapper.mq4_tap is not None
                # Always run mq4_tap outside encoder no_grad() so Q_slot/W_K/log_sigma receive gradients.
                slots_b, div_b, _ = self.wrapper.mq4_tap(x_b, v_mask)
                slots_list.append(slots_b)
                div_sums.append(div_b)
            idx += bs

        inv_order = [0] * n_c
        for sorted_pos, orig_i in enumerate(order):
            inv_order[orig_i] = sorted_pos
        inv_t = torch.tensor(inv_order, dtype=torch.long, device=device)

        z_all = torch.cat(z_list, dim=0)[inv_t]
        u_norm_all = torch.cat(u_norm_list, dim=0)[inv_t]
        p_all = torch.cat(p_list, dim=0)[inv_t] if need_p else None
        slots_all = torch.cat(slots_list, dim=0)[inv_t] if need_mq4 else None
        slot_div_sum = torch.stack(div_sums).sum() if need_mq4 else None
        return z_all, u_norm_all, p_all, slots_all, slot_div_sum

    def forward_texts(
        self,
        raw_bytes_list: list[bytes],
        *,
        return_aux: bool = False,
        ref_encoder: B2Encoder | None = None,
        max_chunk_bytes_per_call: int = 16_384,
        max_chunk_items: int = 32,
    ) -> torch.Tensor | Phase20ForwardOut:
        """Encode arbitrarily long UTF-8 byte strings into L2-normalized [B, 768] float32 vectors."""
        if not raw_bytes_list:
            raise ValueError("raw_bytes_list must be non-empty")
        for idx, b in enumerate(raw_bytes_list):
            if not b:
                raise ValueError(f"Empty byte sequence at index {idx} is not allowed")

        device = next(self.encoder.parameters()).device
        bsz = len(raw_bytes_list)

        if self.config.arch_mode == "trunc1024":
            trunc_list = [truncate_utf8_prefix_bytes(b, L_BYPASS) for b in raw_bytes_list]
            b_ids, v_mask = pad_byte_batch(trunc_list, device=device, max_len_bytes=L_BYPASS)
            z = self.encoder(b_ids, v_mask)
            if return_aux:
                return Phase20ForwardOut(embeddings=z, short_count=bsz)
            return z

        if self.config.arch_mode == "direct_long":
            b_ids, v_mask = pad_byte_batch(raw_bytes_list, device=device, max_len_bytes=None)
            z = self.encoder(b_ids, v_mask)
            short_idxs = [i for i, b in enumerate(raw_bytes_list) if len(b) <= L_BYPASS]
            short_z = z[short_idxs] if short_idxs else None
            short_z_ref: torch.Tensor | None = None
            if ref_encoder is not None and short_idxs:
                if ref_encoder.training:
                    raise RuntimeError("ref_encoder must be in eval() mode")
                with torch.no_grad():
                    sb_ids, sv_mask = pad_byte_batch(
                        [raw_bytes_list[i] for i in short_idxs], device=device, max_len_bytes=L_BYPASS
                    )
                    short_z_ref = ref_encoder(sb_ids, sv_mask)
            if return_aux:
                return Phase20ForwardOut(
                    embeddings=z,
                    short_z=short_z,
                    short_z_ref=short_z_ref,
                    short_count=len(short_idxs),
                )
            return z

        # Strict <= 1,024B bypass separation
        short_idxs = [i for i, b in enumerate(raw_bytes_list) if len(b) <= self.config.bypass_bytes]
        long_idxs = [i for i, b in enumerate(raw_bytes_list) if len(b) > self.config.bypass_bytes]

        short_z: torch.Tensor | None = None
        short_z_ref: torch.Tensor | None = None
        if short_idxs:
            sb_ids, sv_mask = pad_byte_batch(
                [raw_bytes_list[i] for i in short_idxs], device=device, max_len_bytes=L_BYPASS
            )
            if self._encoder_requires_grad():
                short_z = self.encoder(sb_ids, sv_mask)
            else:
                with torch.no_grad():
                    short_z = self.encoder(sb_ids, sv_mask)
            if ref_encoder is not None:
                if ref_encoder.training:
                    raise RuntimeError("ref_encoder must be in eval() mode")
                with torch.no_grad():
                    short_z_ref = ref_encoder(sb_ids, sv_mask)

        long_z: torch.Tensor | None = None
        long_chunk_count = 0
        slot_div_sum: torch.Tensor | None = None
        long_chunk_ranges: tuple[tuple[tuple[int, int], ...], ...] = ()
        long_chunk_encoded_ranges: tuple[tuple[tuple[int, int], ...], ...] = ()

        if long_idxs:
            doc_slices: list[list[ChunkSlice]] = [
                pack_chunks(raw_bytes_list[i], mode=self.config.pack_mode) for i in long_idxs
            ]
            flat_bytes: list[bytes] = []
            row_list: list[int] = []
            col_list: list[int] = []
            os_list: list[int] = []
            oe_list: list[int] = []
            tot_list: list[int] = []
            pos_list: list[float] = []
            owned_ranges_by_doc: list[tuple[tuple[int, int], ...]] | None = (
                [] if return_aux else None
            )
            encoded_ranges_by_doc: list[tuple[tuple[int, int], ...]] | None = (
                [] if return_aux else None
            )

            for local_doc_i, (orig_i, s_list) in enumerate(zip(long_idxs, doc_slices)):
                raw = raw_bytes_list[orig_i]
                tot_b = len(raw)
                if return_aux:
                    assert owned_ranges_by_doc is not None
                    assert encoded_ranges_by_doc is not None
                    owned_ranges_by_doc.append(
                        tuple((sl.owned_start, sl.owned_end) for sl in s_list)
                    )
                    encoded_ranges_by_doc.append(
                        tuple((sl.enc_start, sl.enc_end) for sl in s_list)
                    )
                for col_i, sl in enumerate(s_list):
                    flat_bytes.append(raw[sl.enc_start : sl.enc_end])
                    row_list.append(local_doc_i)
                    col_list.append(col_i)
                    os_list.append(sl.owned_start)
                    oe_list.append(sl.owned_end)
                    tot_list.append(tot_b)
                    pos_list.append(sl.phys_pos)

            long_chunk_count = len(flat_bytes)
            if return_aux:
                assert owned_ranges_by_doc is not None
                assert encoded_ranges_by_doc is not None
                long_chunk_ranges = tuple(owned_ranges_by_doc)
                long_chunk_encoded_ranges = tuple(encoded_ranges_by_doc)
            z_flat, u_norm_flat, p_flat, slots_flat, slot_div_sum = self._run_sorted_chunks(
                flat_bytes,
                device,
                max_chunk_bytes_per_call=max_chunk_bytes_per_call,
                max_chunk_items=max_chunk_items,
            )

            n_long = len(long_idxs)
            row_t = torch.tensor(row_list, dtype=torch.long, device=device)
            col_t = torch.tensor(col_list, dtype=torch.long, device=device)
            os_t = torch.tensor(os_list, dtype=torch.long, device=device)
            oe_t = torch.tensor(oe_list, dtype=torch.long, device=device)
            tot_t = torch.tensor(tot_list, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos_list, dtype=torch.float32, device=device)
            l_bytes = (oe_t - os_t).float()

            v_sum = torch.zeros((n_long, 768), dtype=torch.float32, device=device)
            v_sum.index_add_(0, row_t, z_flat.float() * l_bytes.unsqueeze(-1))
            v_anchor = F.normalize(v_sum, dim=-1)

            if self.config.arch_mode == "mean_pool":
                long_z = v_anchor
            else:
                assert self.wrapper is not None
                psi = build_chunk_geom_features(os_t, oe_t, tot_t, u_norm_flat)
                max_chunks = max(len(s_list) for s_list in doc_slices)
                comp_dtype = self.wrapper.in_proj.weight.dtype
                in_dim = self.wrapper.config.in_dim
                scale_z = math.sqrt(768.0)

                if self.config.interface_mode in ("I_vec0", "I_vec1"):
                    if self.config.interface_mode == "I_vec0":
                        f_flat = torch.cat([scale_z * z_flat.float(), psi], dim=-1)
                    else:
                        assert p_flat is not None
                        f_flat = torch.cat([scale_z * z_flat.float(), p_flat.float(), psi], dim=-1)

                    seq_feats = torch.zeros((n_long, max_chunks, in_dim), dtype=comp_dtype, device=device)
                    seq_mask = torch.zeros((n_long, max_chunks), dtype=torch.bool, device=device)
                    phys_pos = torch.zeros((n_long, max_chunks), dtype=torch.float32, device=device)
                    seq_weights = torch.zeros((n_long, max_chunks), dtype=torch.float32, device=device)

                    seq_feats[row_t, col_t] = f_flat.to(comp_dtype)
                    seq_mask[row_t, col_t] = True
                    phys_pos[row_t, col_t] = pos_t
                    seq_weights[row_t, col_t] = l_bytes
                else:
                    # I_mq4: 4 slots per chunk, sequence length 4 * max_chunks
                    assert slots_flat is not None
                    k_slots = 4
                    eye_k = torch.eye(k_slots, dtype=torch.float32, device=device)
                    psi_exp = psi.unsqueeze(1).expand(long_chunk_count, k_slots, 5)
                    onehot_exp = eye_k.unsqueeze(0).expand(long_chunk_count, k_slots, k_slots)
                    f_slots = torch.cat([slots_flat.float(), psi_exp, onehot_exp], dim=-1)  # (N_c, 4, 521)

                    k_idx = torch.arange(k_slots, dtype=torch.float32, device=device)
                    slot_pos = pos_t.unsqueeze(1) + ((k_idx - 1.5) / 4.0).unsqueeze(0) * (
                        l_bytes.unsqueeze(1) / 1024.0
                    )
                    slot_weights = (l_bytes / 4.0).unsqueeze(1).expand(long_chunk_count, k_slots)

                    slot_cols = col_t.unsqueeze(1) * k_slots + torch.arange(k_slots, device=device).unsqueeze(0)
                    slot_rows = row_t.unsqueeze(1).expand(long_chunk_count, k_slots)

                    max_seq = k_slots * max_chunks
                    seq_feats = torch.zeros((n_long, max_seq, in_dim), dtype=comp_dtype, device=device)
                    seq_mask = torch.zeros((n_long, max_seq), dtype=torch.bool, device=device)
                    phys_pos = torch.zeros((n_long, max_seq), dtype=torch.float32, device=device)
                    seq_weights = torch.zeros((n_long, max_seq), dtype=torch.float32, device=device)

                    seq_feats[slot_rows, slot_cols] = f_slots.to(comp_dtype)
                    seq_mask[slot_rows, slot_cols] = True
                    phys_pos[slot_rows, slot_cols] = slot_pos
                    seq_weights[slot_rows, slot_cols] = slot_weights

                long_z = self.wrapper(
                    seq_feats,
                    seq_mask,
                    phys_pos,
                    seq_weights,
                    v_anchor=v_anchor,
                )

        # Out-of-place merge preserving autograd for both short and long entries
        if short_idxs and not long_idxs:
            assert short_z is not None
            embeddings = short_z.float()
        elif long_idxs and not short_idxs:
            assert long_z is not None
            embeddings = long_z.float()
        else:
            assert short_z is not None and long_z is not None
            short_pos = {orig_i: p for p, orig_i in enumerate(short_idxs)}
            long_pos = {orig_i: p for p, orig_i in enumerate(long_idxs)}
            rows_out = [
                short_z[short_pos[i]].float() if i in short_pos else long_z[long_pos[i]].float()
                for i in range(bsz)
            ]
            embeddings = torch.stack(rows_out, dim=0)

        if not return_aux:
            return embeddings
        wrapper_calls = len(long_idxs) if self.wrapper is not None else 0
        return Phase20ForwardOut(
            embeddings=embeddings,
            short_z=short_z,
            short_z_ref=short_z_ref,
            short_count=len(short_idxs),
            long_chunk_count=long_chunk_count,
            wrapper_called_count=wrapper_calls,
            slot_div_sum=slot_div_sum,
            long_chunk_ranges=long_chunk_ranges,
            long_chunk_encoded_ranges=long_chunk_encoded_ranges,
        )

    def forward(self, raw_bytes_list: list[bytes]) -> torch.Tensor:
        out = self.forward_texts(raw_bytes_list, return_aux=False)
        assert isinstance(out, torch.Tensor)
        return out
