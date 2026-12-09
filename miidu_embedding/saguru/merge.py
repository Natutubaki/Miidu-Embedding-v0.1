"""Static role-specific LoRA merges for Phase 25 inference."""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
from torch import nn

from miidu_embedding.kaname.byte_features import pad_byte_batch
from miidu_embedding.tabanu.chunk_packer import L_BYPASS
from miidu_embedding.saguru.lora_encoder import OFFICIAL, LoRALinear


MODES = ("sym", *OFFICIAL)


def _replace_lora(module: nn.Module, mode: str) -> int:
    """Replace LoRA children in an encoder copy with plain linear layers."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            linear = child.base
            if mode != "sym":
                with torch.no_grad():
                    base_weight = linear.weight.detach().to(device="cpu", dtype=torch.float32)
                    down = child.down[mode].weight.detach().to(device="cpu", dtype=torch.float32)
                    up = child.up[mode].weight.detach().to(device="cpu", dtype=torch.float32)
                    merged_weight = base_weight + up @ down
                    linear.weight.copy_(merged_weight.to(device=linear.weight.device,
                                                         dtype=linear.weight.dtype))
            linear.requires_grad_(False)
            setattr(module, name, linear)
            replaced += 1
        else:
            replaced += _replace_lora(child, mode)
    return replaced


class MergedShortEncoder(nn.Module):
    """Three immutable B2 encoders with static symmetric, query, and doc weights."""

    def __init__(self, encoders: dict[str, nn.Module], architecture: str, rank: int):
        super().__init__()
        self.encoders = nn.ModuleDict(encoders)
        self.architecture = architecture
        self.rank = rank
        self.eval()
        self.requires_grad_(False)

    @staticmethod
    def _validate_raws(raws: Sequence[bytes]) -> None:
        if not raws or any(not isinstance(raw, bytes) or not 0 < len(raw) <= L_BYPASS for raw in raws):
            raise ValueError("Short encoder inputs must be nonempty UTF-8 byte strings of at most 1,024 bytes")

    @staticmethod
    def _validate_mode(mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"Unsupported short encoder mode {mode!r}")

    def forward_texts(self, raws: list[bytes], *, mode: str = "sym", return_aux: bool = False):
        if return_aux:
            raise ValueError("Merged short encoder does not produce auxiliary outputs")
        self._validate_mode(mode)
        self._validate_raws(raws)
        encoder = self.encoders[mode]
        ids, valid = pad_byte_batch(raws, max_len_bytes=None, device=next(encoder.parameters()).device)
        return encoder(ids, valid)

    def forward_mixed(self, raws: list[bytes], modes: Sequence[str]) -> torch.Tensor:
        """Encode mixed query/doc/sym rows in separate batches and restore input order."""
        self._validate_raws(raws)
        if len(modes) != len(raws):
            raise ValueError("There must be one mode for each input row")
        for mode in modes:
            self._validate_mode(mode)

        result = None
        for mode in MODES:
            indices = [index for index, item_mode in enumerate(modes) if item_mode == mode]
            if not indices:
                continue
            rows = self.forward_texts([raws[index] for index in indices], mode=mode)
            if result is None:
                result = rows.new_empty((len(raws), rows.shape[1]))
            result.index_copy_(0, torch.tensor(indices, device=rows.device), rows)
        return result


def merge_lora(model: nn.Module) -> MergedShortEncoder:
    """Create independent FP32-merged query/doc copies without modifying ``model``."""
    if getattr(model, "architecture", None) != "lora":
        raise ValueError("Static LoRA merging requires a Phase 24 LoRA ShortEncoder")
    if not hasattr(model, "encoder"):
        raise TypeError("Expected a ShortEncoder with an encoder module")

    encoders = {}
    for mode in MODES:
        encoder = deepcopy(model.encoder)
        replaced = _replace_lora(encoder, mode)
        if replaced == 0:
            raise ValueError("No LoRALinear modules were found in the source encoder")
        encoders[mode] = encoder
    return MergedShortEncoder(encoders, model.architecture, model.rank)
