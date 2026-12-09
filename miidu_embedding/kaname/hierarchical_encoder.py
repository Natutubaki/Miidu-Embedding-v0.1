"""Hierarchical table-free encoder H = G o E, Direct-E wrapper, and checkpoint provenance."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from miidu_embedding.kaname.byte_features import pad_byte_batch
from miidu_embedding.kaname.encoder_b2_biattn import B2Config, B2Encoder

from .composer import ComposerConfig, SpanSequenceComposer, iso_g0_d_ff
from .span_segmenter import (
    MAX_SPAN_BYTES,
    BoundaryScorer,
    SpanSlice,
    cp_byte_offsets,
    segment_dynamic_single,
    segment_fixed_cp,
)

ROOT = Path(__file__).resolve().parents[3]

ENCODER_INIT_REGISTRY: dict[str, dict[int, dict[str, Any]]] = {
    "init_p146_large": {
        11: {
            "path": "experiments/phase14_6/results/R5_large_d4x_ep57/seed-11/best_sval.pt",
            "sha256": "16fd1486c72f004471688c499f3c22cb9a33d2aee0bfd18b9ca50eeec0fb5fa5",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
        22: {
            "path": "experiments/phase14_6/results/R5_large_d4x_ep57/seed-22/best_sval.pt",
            "sha256": "8852db228490691e0b6f395c86e0ae1042f9b062ccea86a96f7c160fce0a9762",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
        33: {
            "path": "experiments/phase14_6/results/R5_large_d4x_ep57/seed-33/best_sval.pt",
            "sha256": "9f7258179ef66ad5666d4acadaea0a574640e92abbb13160747530e32308e97a",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
    },
    "init_j18_large": {
        11: {
            "path": "experiments/phase18/results/18D/J18-90M-M6a-W8-seed11/best.pt",
            "sha256": "4a1861c056bafeebc768724549241143de728dcad0d44bfc8294ead0002a2879",
            "source_type": "lm_ckpt",
            "ancestor_sha256": "16fd1486c72f004471688c499f3c22cb9a33d2aee0bfd18b9ca50eeec0fb5fa5",
        },
        22: {
            "path": "experiments/phase18/results/18E/J18-90M-M6a-W8-seed22/best.pt",
            "sha256": "732275847797faee3769dc68876e61c2c377793026dfda476a3b9b1659fcbaaf",
            "source_type": "lm_ckpt",
            "ancestor_sha256": "16fd1486c72f004471688c499f3c22cb9a33d2aee0bfd18b9ca50eeec0fb5fa5",
        },
        33: {
            "path": "experiments/phase18/results/18E/J18-90M-M6a-W8-seed33/best.pt",
            "sha256": "86aeff5941bc3f8a9a7704eeb2fb07ce9456886836f8ec94c1c380e4a005cfcc",
            "source_type": "lm_ckpt",
            "ancestor_sha256": "16fd1486c72f004471688c499f3c22cb9a33d2aee0bfd18b9ca50eeec0fb5fa5",
        },
    },
    "init_p14_base": {
        11: {
            "path": "experiments/phase14/results/stage14b/R3_base_d4x/seed-11/last.pt",
            "sha256": "f1792d6ae0ebb0558d8398bc11cef8c90044bad358c95036a491f5add68c4319",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
        22: {
            "path": "experiments/phase14/results/stage14c/R3_base_d4x/seed-22/last.pt",
            "sha256": "7075dfcb1e2088c64e2f4fcfc4a1783e619e63776e607723339b25961fada9f1",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
        33: {
            "path": "experiments/phase14/results/stage14c/R3_base_d4x/seed-33/last.pt",
            "sha256": "9b52b0d072033cf8d3ec6c9897277e6219c90af284a7c89b03e50c5d430fcfee",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
    },
    "init_p14_small": {
        11: {
            "path": "experiments/phase14/results/stage14b/R0_small_d1x/seed-11/last.pt",
            "sha256": "9939f584c1765ac70f5e54fdbad49cb6551e0c261e8eb56a06648aa9be557b59",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
        22: {
            "path": "experiments/phase14/results/stage14c/R0_small_d1x/seed-22/last.pt",
            "sha256": "ba3897eae71ae1809a73c19db1da951f72e99c6bde34b164ab798a6ff8bbad4a",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
        33: {
            "path": "experiments/phase14/results/stage14c/R0_small_d1x/seed-33/last.pt",
            "sha256": "d2f2ba6db851c67df97ffe857c05f85675307fef71a03e9b7f4487ae8cb6fe0c",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
    },
    "init_p14_small_d4x": {
        11: {
            "path": "experiments/phase14/results/stage14b/R1_small_d4x/seed-11/last.pt",
            "sha256": "396844b9de6a642980addcb7d0d5ad4bd90a98cb8b1403637a0bc229948027ef",
            "source_type": "b2_ckpt",
            "ancestor_sha256": None,
        },
    },
}

B2_SCALE_CONFIGS: dict[str, B2Config] = {
    "large": B2Config(variant="B2a", d_model=512, num_layers=5, num_heads=8, d_ff=1120, out_dim=768, use_byte_table=False),
    "base": B2Config(variant="B2a", d_model=384, num_layers=4, num_heads=8, d_ff=704, out_dim=768, use_byte_table=False),
    "small": B2Config(variant="B2a", d_model=256, num_layers=4, num_heads=8, d_ff=384, out_dim=768, use_byte_table=False),
}

EXPECTED_PHASE19_PARAMS: dict[str, int] = {
    "C0": 15_303_168,
    "Direct_Large": 15_303_168,
    "Direct_Small": 2_694_912,
    "H_Large_I0": 24_684_545,
    "H_Large_I1": 24_946_689,
    "G0_Res_Large_I0": 24_684_545,
    "H_Base_Iso_I0": 15_217_793,
    "H_Small_I0": 6_045_793,
    "H_Small_I1": 6_119_521,
    "BoundaryScorer": 9_729,
    "H_Large_I0_Dyn": 24_694_274,
}


@dataclass(frozen=True)
class Phase19ModelConfig:
    arch_mode: str  # "hierarchical", "pool_only", "direct"
    encoder_scale: str  # "large", "base", "small"
    composer_variant: str = "G1_res"  # "G1_res", "G1_pure", "G0_res", "G0_pure"
    interface_mode: str = "I0"  # "I0" or "I1"
    segmenter_mode: str = "cp4"  # "cp4", "cp8", "dyn4", "dyn8", "none"
    composer_d: int = 512
    composer_layers: int = 3
    composer_heads: int = 8
    composer_d_ff: int = 896
    composer_queries: int = 4

    def __post_init__(self) -> None:
        if self.arch_mode not in ("hierarchical", "pool_only", "direct"):
            raise ValueError(f"Unsupported arch_mode: {self.arch_mode!r}")
        if self.encoder_scale not in B2_SCALE_CONFIGS:
            raise ValueError(f"Unknown encoder_scale: {self.encoder_scale!r}")
        if self.interface_mode not in ("I0", "I1"):
            raise ValueError(f"Unsupported interface_mode: {self.interface_mode!r}")
        if self.segmenter_mode not in ("cp4", "cp8", "dyn4", "dyn8", "none"):
            raise ValueError(f"Unsupported segmenter_mode: {self.segmenter_mode!r}")

    @property
    def encoder_config(self) -> B2Config:
        return B2_SCALE_CONFIGS[self.encoder_scale]

    @property
    def k_cp(self) -> int:
        if self.segmenter_mode in ("cp4", "dyn4"):
            return 4
        if self.segmenter_mode in ("cp8", "dyn8"):
            return 8
        return 0

    @property
    def is_dynamic_seg(self) -> bool:
        return self.segmenter_mode in ("dyn4", "dyn8")

    def build_composer_config(self) -> ComposerConfig:
        d_e = self.encoder_config.d_model
        in_dim = 772 if self.interface_mode == "I0" else (772 + d_e)
        d_ff = (
            self.composer_d_ff
            if self.composer_variant.startswith("G1")
            else iso_g0_d_ff(self.composer_d, self.composer_d_ff)
        )
        return ComposerConfig(
            variant=self.composer_variant,
            in_dim=in_dim,
            d_model=self.composer_d,
            num_layers=self.composer_layers,
            num_heads=self.composer_heads,
            d_ff=d_ff,
            num_queries=self.composer_queries,
            out_dim=768,
        )


def preset_model_config(preset_name: str, **overrides: Any) -> Phase19ModelConfig:
    """Build named architecture presets matching Plan.md Section 3.4."""
    presets: dict[str, dict[str, Any]] = {
        "C0": dict(arch_mode="pool_only", encoder_scale="large", segmenter_mode="cp4"),
        "Direct_Large": dict(arch_mode="direct", encoder_scale="large", segmenter_mode="none"),
        "Direct_Small": dict(arch_mode="direct", encoder_scale="small", segmenter_mode="none"),
        "H_Large_I0": dict(
            arch_mode="hierarchical", encoder_scale="large", composer_variant="G1_res",
            interface_mode="I0", segmenter_mode="cp4", composer_d=512, composer_layers=3,
            composer_heads=8, composer_d_ff=896,
        ),
        "H_Large_I1": dict(
            arch_mode="hierarchical", encoder_scale="large", composer_variant="G1_res",
            interface_mode="I1", segmenter_mode="cp4", composer_d=512, composer_layers=3,
            composer_heads=8, composer_d_ff=896,
        ),
        "G0_Res_Large_I0": dict(
            arch_mode="hierarchical", encoder_scale="large", composer_variant="G0_res",
            interface_mode="I0", segmenter_mode="cp4", composer_d=512, composer_layers=3,
            composer_heads=8, composer_d_ff=896,
        ),
        "H_Base_Iso_I0": dict(
            arch_mode="hierarchical", encoder_scale="base", composer_variant="G1_res",
            interface_mode="I0", segmenter_mode="cp4", composer_d=512, composer_layers=3,
            composer_heads=8, composer_d_ff=752,
        ),
        "H_Small_I0": dict(
            arch_mode="hierarchical", encoder_scale="small", composer_variant="G1_res",
            interface_mode="I0", segmenter_mode="cp4", composer_d=288, composer_layers=3,
            composer_heads=6, composer_d_ff=576,
        ),
        "H_Small_I1": dict(
            arch_mode="hierarchical", encoder_scale="small", composer_variant="G1_res",
            interface_mode="I1", segmenter_mode="cp4", composer_d=288, composer_layers=3,
            composer_heads=6, composer_d_ff=576,
        ),
        "H_Large_I0_Dyn": dict(
            arch_mode="hierarchical", encoder_scale="large", composer_variant="G1_res",
            interface_mode="I0", segmenter_mode="dyn4", composer_d=512, composer_layers=3,
            composer_heads=8, composer_d_ff=896,
        ),
    }
    if preset_name not in presets:
        raise ValueError(f"Unknown preset {preset_name!r}; expected {tuple(presets)}")
    kw = dict(presets[preset_name])
    kw.update(overrides)
    return Phase19ModelConfig(**kw)


def assert_strictly_table_free(model: nn.Module) -> None:
    """Enforce zero nn.Embedding modules and use_byte_table == False everywhere."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            raise AssertionError(f"Forbidden nn.Embedding found at {name!r}")
        if hasattr(mod, "use_byte_table") and getattr(mod, "use_byte_table"):
            raise AssertionError(f"Forbidden use_byte_table=True found at {name!r}")


def encode_b2_with_taps(
    encoder: B2Encoder, byte_ids: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run B2a encoder returning (z_norm [N, 768], u_prenorm [N, 768], pooled_hidden [N, d_E])."""
    if encoder.config.variant != "B2a":
        raise ValueError("encode_b2_with_taps requires variant='B2a'")
    if (valid_mask.sum(dim=1) == 0).any():
        raise ValueError("Empty sequence row in encode_b2_with_taps")

    h = encoder.encode_stem(byte_ids, valid_mask)
    bsz, seq_len, d = h.shape
    pos_ids = torch.arange(seq_len, device=h.device).unsqueeze(0).expand(bsz, seq_len)
    x = h
    for layer in encoder.layers:
        x = layer(x, valid_mask=valid_mask, pos_ids=pos_ids, skip_first_rope=False)
    x = encoder.final_norm(x)

    scores = (x.float() * encoder.readout_query.float()).sum(dim=-1) / math.sqrt(d)
    scores = scores.masked_fill(~valid_mask, float("-inf"))
    attn_w = torch.softmax(scores, dim=-1).to(x.dtype)
    h_att = (attn_w.unsqueeze(-1) * x).sum(dim=1)
    denom = valid_mask.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
    h_mean = (x * valid_mask.unsqueeze(-1).to(x.dtype)).sum(dim=1) / denom
    pooled = encoder.pool_proj(torch.cat([h_att, h_mean], dim=-1))
    u_prenorm = encoder.out_proj(pooled).float()
    z_norm = F.normalize(u_prenorm, dim=-1)
    return z_norm, u_prenorm, pooled


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pretrained_encoder_weights(
    encoder: B2Encoder,
    init_preset: str,
    seed: int,
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Strictly verify SHA-256 and load pretrained E weights for matching seed."""
    if init_preset not in ENCODER_INIT_REGISTRY:
        raise ValueError(f"Unknown init_preset {init_preset!r}")
    if seed not in ENCODER_INIT_REGISTRY[init_preset]:
        raise ValueError(f"No checkpoint for init_preset={init_preset!r}, seed={seed}")
    meta = ENCODER_INIT_REGISTRY[init_preset][seed]
    ckpt_path = (root / meta["path"]).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing encoder checkpoint: {ckpt_path}")
    actual_sha = _file_sha256(ckpt_path)
    if actual_sha.lower() != meta["sha256"].lower():
        raise ValueError(f"SHA-256 mismatch for {ckpt_path}: {actual_sha} != {meta['sha256']}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if meta["source_type"] == "b2_ckpt":
        state = ckpt["model_state"]
    elif meta["source_type"] == "lm_ckpt":
        lm_state = ckpt["model_state"] if "model_state" in ckpt else ckpt["model"]
        state = {
            k[len("encoder."):]: v
            for k, v in lm_state.items()
            if k.startswith("encoder.")
        }
        if not state:
            raise ValueError(f"No 'encoder.' keys found in LM checkpoint: {ckpt_path}")
    else:
        raise ValueError(f"Unsupported source_type: {meta['source_type']}")

    encoder.load_state_dict(state, strict=True)
    return {
        "init_preset": init_preset,
        "seed": seed,
        "path": meta["path"],
        "checkpoint_sha256": actual_sha,
        "ancestor_sha256": meta["ancestor_sha256"],
    }


@dataclass
class Phase19ForwardOut:
    embeddings: torch.Tensor
    span_z: torch.Tensor | None = None
    span_z_ref: torch.Tensor | None = None
    span_count: int = 0
    l_nov: torch.Tensor | None = None
    l_bud: torch.Tensor | None = None


class Phase19TextEncoder(nn.Module):
    """Unified table-free Phase 19 text encoder (C0, Direct-E, and H = G o E)."""

    def __init__(self, config: Phase19ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = B2Encoder(config.encoder_config)
        self.composer: SpanSequenceComposer | None = None
        self.boundary_scorer: BoundaryScorer | None = None

        if config.arch_mode == "hierarchical":
            self.composer = SpanSequenceComposer(config.build_composer_config())
            if config.is_dynamic_seg:
                self.boundary_scorer = BoundaryScorer(d_b=64)

        assert_strictly_table_free(self)

    def freeze_encoder(self, freeze: bool = True) -> None:
        self.encoder.requires_grad_(not freeze)
        if freeze:
            self.encoder.eval()

    def forward_texts(
        self,
        raw_bytes_list: list[bytes],
        *,
        return_aux: bool = False,
        ref_encoder: B2Encoder | None = None,
    ) -> torch.Tensor | Phase19ForwardOut:
        """Encode raw UTF-8 byte strings (1..1024B) into [B, 768] L2-normalized float32 embeddings."""
        if not raw_bytes_list:
            raise ValueError("raw_bytes_list must be non-empty")
        device = next(self.encoder.parameters()).device

        if self.config.arch_mode == "direct":
            b_ids, v_mask = pad_byte_batch(raw_bytes_list, device=device, max_len_bytes=None)
            z = self.encoder(b_ids, v_mask)
            if return_aux:
                return Phase19ForwardOut(embeddings=z, span_count=len(raw_bytes_list))
            return z

        # Segmentation: fixed (S_cp4 / S_cp8) or dynamic (S_dyn)
        bsz = len(raw_bytes_list)
        all_spans: list[list[SpanSlice]] = []
        w_st_list: list[torch.Tensor] | None = [] if self.boundary_scorer is not None else None
        nov_losses: list[torch.Tensor] = []
        bud_losses: list[torch.Tensor] = []

        if self.boundary_scorer is not None:
            b_ids_full, v_mask_full = pad_byte_batch(
                raw_bytes_list, device=device, max_len_bytes=None
            )
            b_logits, b_trunk = self.boundary_scorer(b_ids_full, v_mask_full)
            k_target = self.config.k_cp
            for i, raw in enumerate(raw_bytes_list):
                offs = cp_byte_offsets(raw)
                n_b = len(raw)
                spans_i, w_st_i, l_nov_i, l_bud_i = segment_dynamic_single(
                    raw, offs, b_logits[i, :n_b], b_trunk[i, :n_b], k_target
                )
                all_spans.append(spans_i)
                assert w_st_list is not None
                w_st_list.append(w_st_i)
                nov_losses.append(l_nov_i)
                bud_losses.append(l_bud_i)
        else:
            k_cp = self.config.k_cp
            for raw in raw_bytes_list:
                all_spans.append(segment_fixed_cp(raw, k_cp))

        # Flatten all spans across the batch for one vectorized E forward pass
        flat_span_bytes: list[bytes] = []
        span_counts = [len(s_list) for s_list in all_spans]
        for raw, s_list in zip(raw_bytes_list, all_spans):
            for sp in s_list:
                flat_span_bytes.append(raw[sp.byte_start : sp.byte_end])

        sp_ids, sp_mask = pad_byte_batch(
            flat_span_bytes, device=device, max_len_bytes=MAX_SPAN_BYTES
        )
        z_flat, u_flat, p_flat = encode_b2_with_taps(self.encoder, sp_ids, sp_mask)
        z_ref_flat: torch.Tensor | None = None
        if ref_encoder is not None:
            if ref_encoder.training:
                raise RuntimeError("ref_encoder must be in eval() mode for frozen span anchor")
            with torch.no_grad():
                z_ref_flat = ref_encoder(sp_ids, sp_mask)

        max_m = max(span_counts)
        total_spans = len(flat_span_bytes)

        row_idx_list: list[int] = []
        col_idx_list: list[int] = []
        byte_len_list: list[float] = []
        cp_len_list: list[float] = []
        total_bytes_list: list[float] = []
        phys_pos_list: list[float] = []
        for i, s_list in enumerate(all_spans):
            tot_b = float(max(sum(sp.byte_len for sp in s_list), 1))
            for j, sp in enumerate(s_list):
                row_idx_list.append(i)
                col_idx_list.append(j)
                byte_len_list.append(float(sp.byte_len))
                cp_len_list.append(float(sp.cp_len))
                total_bytes_list.append(tot_b)
                phys_pos_list.append(sp.phys_midpoint)

        row_t = torch.tensor(row_idx_list, dtype=torch.long, device=device)
        col_t = torch.tensor(col_idx_list, dtype=torch.long, device=device)
        l_bytes = torch.tensor(byte_len_list, dtype=torch.float32, device=device)

        v_sum = torch.zeros((bsz, 768), dtype=torch.float32, device=device)
        v_sum.index_add_(0, row_t, z_flat.float() * l_bytes.unsqueeze(-1))
        v_anchor_t = F.normalize(v_sum, dim=-1)

        if self.config.arch_mode == "pool_only":
            if return_aux:
                return Phase19ForwardOut(
                    embeddings=v_anchor_t,
                    span_z=z_flat,
                    span_z_ref=z_ref_flat,
                    span_count=total_spans,
                )
            return v_anchor_t

        assert self.composer is not None
        comp_dtype = self.composer.in_proj.weight.dtype
        in_dim = self.composer.config.in_dim

        c_lens = torch.tensor(cp_len_list, dtype=torch.float32, device=device)
        l_total = torch.tensor(total_bytes_list, dtype=torch.float32, device=device)
        phys_flat = torch.tensor(phys_pos_list, dtype=torch.float32, device=device)
        u_norm = u_flat.float().norm(dim=-1)
        scale_z = math.sqrt(768.0)

        psi = torch.stack(
            [
                torch.log2(1.0 + l_bytes) / 6.0,
                torch.log2(1.0 + c_lens) / 4.0,
                l_bytes / l_total,
                torch.log1p(u_norm) / 4.0,
            ],
            dim=-1,
        )
        if self.config.interface_mode == "I0":
            f_flat = torch.cat([scale_z * z_flat.float(), psi], dim=-1)
        else:
            f_flat = torch.cat([scale_z * z_flat.float(), p_flat.float(), psi], dim=-1)

        span_feats = torch.zeros((bsz, max_m, in_dim), dtype=comp_dtype, device=device)
        span_mask = torch.zeros((bsz, max_m), dtype=torch.bool, device=device)
        phys_pos = torch.zeros((bsz, max_m), dtype=torch.float32, device=device)
        span_byte_lens = torch.zeros((bsz, max_m), dtype=torch.float32, device=device)

        span_feats[row_t, col_t] = f_flat.to(comp_dtype)
        span_mask[row_t, col_t] = True
        phys_pos[row_t, col_t] = phys_flat
        span_byte_lens[row_t, col_t] = l_bytes

        w_st_pad: torch.Tensor | None = None
        if w_st_list is not None:
            w_st_pad = torch.ones((bsz, max_m), dtype=torch.float32, device=device)
            w_st_pad[row_t, col_t] = torch.cat(w_st_list, dim=0)
        embeddings = self.composer(
            span_feats,
            span_mask,
            phys_pos,
            span_byte_lens,
            v_anchor=v_anchor_t,
            w_st=w_st_pad,
        )
        if not return_aux:
            return embeddings

        l_nov = torch.stack(nov_losses).mean() if nov_losses else None
        l_bud = torch.stack(bud_losses).mean() if bud_losses else None
        return Phase19ForwardOut(
            embeddings=embeddings,
            span_z=z_flat,
            span_z_ref=z_ref_flat,
            span_count=total_spans,
            l_nov=l_nov,
            l_bud=l_bud,
        )

    def forward(self, raw_bytes_list: list[bytes]) -> torch.Tensor:
        out = self.forward_texts(raw_bytes_list, return_aux=False)
        assert isinstance(out, torch.Tensor)
        return out
