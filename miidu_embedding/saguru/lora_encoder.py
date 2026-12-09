"""Table-free short retrieval modes built on the verified Phase 19 B2a encoder."""

from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from miidu_embedding.kaname.byte_features import pad_byte_batch
from miidu_embedding.kaname.hierarchical_encoder import assert_strictly_table_free
from miidu_embedding.tabanu.chunk_packer import L_BYPASS, truncate_utf8_prefix_bytes
from miidu_embedding.tabanu.long_wrapper_encoder import B2Encoder, E_BASE_CONFIG


OFFICIAL = {"query": "task: search result | query: ", "doc": "title: none | text: "}
SHORT = {"query": "Q: ", "doc": "D: "}
PREFIX_BUDGET = L_BYPASS - max(len(value.encode("utf-8")) for value in OFFICIAL.values())
_MODE = ContextVar("phase24_lora_mode", default="sym")


class OutputAdapter(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, dim))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, vector):
        return F.normalize(vector + self.gate * self.net(vector).float(), dim=-1)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.down = nn.ModuleDict({role: nn.Linear(base.in_features, rank, bias=False) for role in OFFICIAL})
        self.up = nn.ModuleDict({role: nn.Linear(rank, base.out_features, bias=False) for role in OFFICIAL})
        for layer in self.up.values():
            nn.init.zeros_(layer.weight)

    def forward(self, value):
        base = self.base(value)
        mode = _MODE.get()
        if mode == "sym":
            return base
        return base + self.up[mode](self.down[mode](value))


class ShortEncoder(nn.Module):
    def __init__(self, architecture: str, rank: int = 0):
        super().__init__()
        if architecture not in {"base", "adapter", "lora", "prefix_official", "prefix_short"}:
            raise ValueError(f"Unknown architecture {architecture}")
        if (architecture == "lora" and rank < 1) or (architecture != "lora" and rank):
            raise ValueError(f"Unexpected rank {rank} for {architecture}")
        self.architecture = architecture
        self.rank = rank
        self.encoder = B2Encoder(E_BASE_CONFIG)

    def configure(self):
        """Install adapters after strictly loading the unmodified base checkpoint."""
        self.encoder.requires_grad_(self.architecture.startswith("prefix"))
        if self.architecture == "adapter":
            self.adapters = nn.ModuleDict({role: OutputAdapter(E_BASE_CONFIG.out_dim) for role in OFFICIAL})
        if self.architecture == "lora":
            for layer in self.encoder.layers:
                for module in (layer.attn, layer.ffn):
                    for name, linear in list(module.named_children()):
                        if isinstance(linear, nn.Linear):
                            setattr(module, name, LoRALinear(linear, self.rank))
        assert_strictly_table_free(self)

    def forward_texts(self, raws: list[bytes], *, mode: str = "sym", return_aux: bool = False):
        if return_aux or mode not in {"sym", *OFFICIAL}:
            raise ValueError(f"Unsupported short encoder call mode={mode!r}, return_aux={return_aux}")
        if not raws or not all(0 < len(raw) <= L_BYPASS for raw in raws):
            raise ValueError("Short encoder received an empty or >1,024-byte input")
        if mode != "sym" and self.architecture.startswith("prefix"):
            prefix = (SHORT if self.architecture == "prefix_short" else OFFICIAL)[mode].encode("utf-8")
            raws = [prefix + truncate_utf8_prefix_bytes(raw, PREFIX_BUDGET) for raw in raws]
        ids, valid = pad_byte_batch(raws, max_len_bytes=None, device=next(self.parameters()).device)
        if self.architecture == "lora":
            token = _MODE.set(mode)
            try:
                z = self.encoder(ids, valid)
            finally:
                _MODE.reset(token)
        else:
            z = self.encoder(ids, valid)
        if self.architecture == "adapter" and mode != "sym":
            return self.adapters[mode](z)
        return z
