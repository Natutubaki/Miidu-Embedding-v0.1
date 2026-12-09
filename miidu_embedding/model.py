"""Phase 27 short/long unified byte embedding model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch import nn

from miidu_embedding.kaname.hierarchical_encoder import assert_strictly_table_free
from miidu_embedding.tabanu.chunk_packer import L_BYPASS, truncate_utf8_prefix_bytes
from miidu_embedding.tabanu.long_wrapper_encoder import Phase20LongWrapperEncoder, preset_phase20_config
from miidu_embedding.saguru.lora_encoder import ShortEncoder
from miidu_embedding.saguru.merge import MODES, MergedShortEncoder, merge_lora


ProfileName = Literal["deploy_8k", "extrap_16k", "stress_32k", "unbounded"]
LongQueryRule = Literal["w_long", "trunc1024"]

PROFILE_MAX_BYTES: dict[str, int | None] = {
    "deploy_8k": 8_192,
    "extrap_16k": 16_384,
    "stress_32k": 32_768,
    "unbounded": None,
}
MAX_CHUNK_ITEMS = 32
MAX_CHUNK_BYTES_PER_CALL = 16_384
PHASE27_PACK_MODE = "fixed_1024"


@dataclass(frozen=True)
class Phase27EncodeDiagnostics:
    """Per-input byte consumption and long-path coverage for an encoding call."""

    raw_bytes: tuple[int, ...]
    consumed_bytes: tuple[int, ...]
    profile_cap_truncated_count: int
    long_query_trunc1024_count: int
    long_chunk_counts: tuple[int, ...]
    chunk_count_range: tuple[int, int] | None
    long_chunk_ranges: tuple[tuple[tuple[int, int], ...], ...]


def build_trainable_short_encoder(
    rank: int,
    *,
    base_state_dict: dict[str, torch.Tensor] | None = None,
    base_encoder: nn.Module | None = None,
) -> ShortEncoder:
    """Build Phase 24's role-specific LoRA model, loading the frozen base before injection."""
    if rank not in (8, 16):
        raise ValueError("Phase 27 supports LoRA ranks 8 and 16")
    if base_state_dict is not None and base_encoder is not None:
        raise ValueError("Pass either base_state_dict or base_encoder, not both")

    model = ShortEncoder(architecture="lora", rank=rank)
    if base_encoder is not None:
        model.encoder.load_state_dict(base_encoder.state_dict(), strict=True)
    elif base_state_dict is not None:
        model.encoder.load_state_dict(base_state_dict, strict=True)
    model.configure()
    assert_strictly_table_free(model)
    return model


def build_phase27_long_encoder(
    base_encoder: nn.Module | None = None,
) -> Phase20LongWrapperEncoder:
    """Create the adopted W_L3_I1 wrapper with Phase 27's fixed 1,024-byte packing."""
    config = preset_phase20_config(
        "W_L3_I1",
        pack_mode=PHASE27_PACK_MODE,
    )
    model = Phase20LongWrapperEncoder(config)
    if base_encoder is not None:
        model.encoder.load_state_dict(base_encoder.state_dict(), strict=True)
    model.freeze_encoder(True)
    assert_strictly_table_free(model)
    return model


class Phase27UnifiedEmbedder(nn.Module):
    """Route byte strings through symmetric, merged retrieval, and long-document paths."""

    def __init__(
        self,
        short_encoder: MergedShortEncoder,
        long_encoder: Phase20LongWrapperEncoder,
        *,
        long_query_rule: LongQueryRule | None = None,
    ) -> None:
        super().__init__()
        if set(short_encoder.encoders.keys()) != set(MODES):
            raise ValueError(f"Short encoder must contain exactly {MODES}")
        if long_query_rule not in (None, "w_long", "trunc1024"):
            raise ValueError(f"Unsupported long query rule {long_query_rule!r}")
        config = long_encoder.config
        if (
            config.arch_mode != "wrapped"
            or config.pack_mode != PHASE27_PACK_MODE
            or config.wrapper_variant != "W_res"
            or config.interface_mode != "I_vec1"
            or config.wrapper_layers != 3
        ):
            raise ValueError("Phase 27 requires W_L3_I1 with fixed_1024 chunk packing")
        if long_encoder.wrapper is None:
            raise ValueError("The long encoder must include W_long")

        self.short_encoder = short_encoder
        self.long_encoder = long_encoder
        self.long_query_rule = long_query_rule
        # The long path always encodes chunks with the exact same symmetric P26 base.
        adopted_base = self.short_encoder.encoders["sym"]
        if self.long_encoder.encoder is not adopted_base:
            adopted_state = adopted_base.state_dict()
            long_state = self.long_encoder.encoder.state_dict()
            if adopted_state.keys() != long_state.keys() or any(
                not torch.equal(adopted_state[key].cpu(), long_state[key].cpu())
                for key in adopted_state
            ):
                raise ValueError("W_long chunk encoder weights must exactly match the symmetric base")
        # Register the shared base once so saved state and parameter counts do not duplicate it.
        self.long_encoder._modules.pop("encoder", None)
        object.__setattr__(self.long_encoder, "encoder", adopted_base)
        self.long_encoder.freeze_encoder(True)
        assert_strictly_table_free(self)
        self.eval()

    def train(self, mode: bool = True) -> Phase27UnifiedEmbedder:
        super().train(mode)
        self.short_encoder.eval()
        self.long_encoder.encoder.eval()
        return self

    @staticmethod
    def _normalize_inputs(inputs: Sequence[str | bytes]) -> tuple[list[bytes], list[int]]:
        if not inputs:
            raise ValueError("At least one input is required")
        normalized: list[bytes] = []
        lengths: list[int] = []
        for index, item in enumerate(inputs):
            if isinstance(item, str):
                try:
                    raw = item.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise ValueError(f"Input {index} contains an invalid Unicode surrogate") from exc
            elif isinstance(item, bytes):
                raw = item
                try:
                    raw.decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"Input {index} is not valid UTF-8") from exc
            else:
                raise TypeError(f"Input {index} must be str or bytes")
            lengths.append(len(raw))
            normalized.append(raw or b" ")
        return normalized, lengths

    @staticmethod
    def _normalize_modes(mode: str | Sequence[str], count: int) -> list[str]:
        if isinstance(mode, str):
            modes = [mode] * count
        else:
            modes = list(mode)
            if len(modes) != count:
                raise ValueError("There must be one mode for every input")
        if any(item not in MODES for item in modes):
            raise ValueError(f"Modes must be selected from {MODES}")
        return modes

    @staticmethod
    def _validate_profile(profile: str) -> int | None:
        if profile not in PROFILE_MAX_BYTES:
            raise ValueError(f"Unsupported input profile {profile!r}")
        return PROFILE_MAX_BYTES[profile]

    def forward_texts(
        self,
        inputs: Sequence[str | bytes],
        *,
        mode: str | Sequence[str] = "sym",
        profile: ProfileName = "deploy_8k",
        return_aux: bool = False,
        max_chunk_items: int | None = None,
        max_chunk_bytes_per_call: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Phase27EncodeDiagnostics]:
        """Encode str/UTF-8 inputs while restoring order across mixed routing buckets."""
        max_bytes = self._validate_profile(profile)
        raw_inputs, raw_lengths = self._normalize_inputs(inputs)
        modes = self._normalize_modes(mode, len(raw_inputs))

        effective: list[bytes] = []
        profile_truncated = 0
        for raw in raw_inputs:
            if max_bytes is not None and len(raw) > max_bytes:
                profile_truncated += 1
                raw = truncate_utf8_prefix_bytes(raw, max_bytes)
            effective.append(raw)

        short_indices: dict[str, list[int]] = {key: [] for key in MODES}
        long_indices: list[int] = []
        query_trunc_indices: list[int] = []
        consumed = [0] * len(effective)

        for index, (raw, item_mode) in enumerate(zip(effective, modes)):
            if item_mode == "query" and len(raw) > L_BYPASS:
                if self.long_query_rule is None:
                    raise RuntimeError("Stage 27C must freeze long_query_rule before long query encoding")
                if self.long_query_rule == "trunc1024":
                    query_trunc_indices.append(index)
                    short_indices["query"].append(index)
                    consumed[index] = len(truncate_utf8_prefix_bytes(raw, L_BYPASS))
                    continue
            if len(raw) <= L_BYPASS:
                short_indices[item_mode].append(index)
            else:
                long_indices.append(index)
            consumed[index] = len(raw)

        vectors: torch.Tensor | None = None
        for item_mode, indices in short_indices.items():
            if not indices:
                continue
            short_inputs = [
                truncate_utf8_prefix_bytes(effective[index], L_BYPASS)
                if index in query_trunc_indices
                else effective[index]
                for index in indices
            ]
            encoded = self.short_encoder.forward_texts(short_inputs, mode=item_mode)
            if vectors is None:
                vectors = encoded.new_empty((len(raw_inputs), encoded.shape[-1]))
            vectors.index_copy_(0, torch.tensor(indices, device=encoded.device), encoded)

        long_chunk_counts: list[int] = []
        long_chunk_ranges: list[tuple[tuple[int, int], ...]] = []
        if long_indices:
            long_inputs = [effective[index] for index in long_indices]
            long_result = self.long_encoder.forward_texts(
                long_inputs,
                return_aux=True,
                max_chunk_items=MAX_CHUNK_ITEMS if max_chunk_items is None else max_chunk_items,
                max_chunk_bytes_per_call=(
                    MAX_CHUNK_BYTES_PER_CALL if max_chunk_bytes_per_call is None else max_chunk_bytes_per_call
                ),
            )
            required_fields = (
                "embeddings",
                "long_chunk_count",
                "long_chunk_ranges",
                "long_chunk_encoded_ranges",
            )
            if any(not hasattr(long_result, field) for field in required_fields):
                raise RuntimeError("W_long must report the ranges it actually encoded and composed")
            encoded = long_result.embeddings
            owned_ranges = long_result.long_chunk_ranges
            encoded_ranges = long_result.long_chunk_encoded_ranges
            if len(owned_ranges) != len(long_inputs) or len(encoded_ranges) != len(long_inputs):
                raise RuntimeError("W_long range records do not match the routed long inputs")
            if sum(len(ranges) for ranges in owned_ranges) != long_result.long_chunk_count:
                raise RuntimeError("W_long chunk count does not match its recorded ranges")

            for input_index, (raw, ranges, encoded_spans) in enumerate(
                zip(long_inputs, owned_ranges, encoded_ranges)
            ):
                if not ranges or len(ranges) != len(encoded_spans):
                    raise RuntimeError("W_long returned an empty or inconsistent chunk range record")
                cursor = 0
                for (start, end), encoded_span in zip(ranges, encoded_spans):
                    if start != cursor or end <= start or end > len(raw):
                        raise RuntimeError("W_long chunks do not tile the consumed input in order")
                    if encoded_span != (start, end):
                        raise RuntimeError("Phase 27 fixed_1024 requires exact non-overlapping chunk ranges")
                    cursor = end
                if cursor != len(raw):
                    raise RuntimeError("W_long did not consume the full profile-capped input")
                router_index = long_indices[input_index]
                consumed[router_index] = sum(end - start for start, end in ranges)
                long_chunk_counts.append(len(ranges))
                long_chunk_ranges.append(tuple(ranges))

            if vectors is None:
                vectors = encoded.new_empty((len(raw_inputs), encoded.shape[-1]))
            vectors.index_copy_(0, torch.tensor(long_indices, device=encoded.device), encoded)

        if vectors is None:
            raise RuntimeError("No model route produced embeddings")
        if vectors.shape != (len(raw_inputs), 768):
            raise RuntimeError(f"Expected [batch, 768] embeddings, got {tuple(vectors.shape)}")

        if not return_aux:
            return vectors
        chunk_range = (
            (min(long_chunk_counts), max(long_chunk_counts)) if long_chunk_counts else None
        )
        return vectors, Phase27EncodeDiagnostics(
            raw_bytes=tuple(raw_lengths),
            consumed_bytes=tuple(consumed),
            profile_cap_truncated_count=profile_truncated,
            long_query_trunc1024_count=len(query_trunc_indices),
            long_chunk_counts=tuple(long_chunk_counts),
            chunk_count_range=chunk_range,
            long_chunk_ranges=tuple(long_chunk_ranges),
        )

    def forward(self, inputs: Sequence[str | bytes]) -> torch.Tensor:
        result = self.forward_texts(inputs)
        assert isinstance(result, torch.Tensor)
        return result


def build_phase27_embedder(
    short_state_dict: dict[str, torch.Tensor],
    long_wrapper_state_dict: dict[str, torch.Tensor],
    *,
    rank: int,
    long_query_rule: LongQueryRule | None = None,
) -> Phase27UnifiedEmbedder:
    """Load the short state and wrapper-only state, storing the frozen base once."""
    trainable_short = build_trainable_short_encoder(rank)
    trainable_short.load_state_dict(short_state_dict, strict=True)
    merged = merge_lora(trainable_short)
    long_encoder = build_phase27_long_encoder(merged.encoders["sym"])
    if long_encoder.wrapper is None:
        raise RuntimeError("Phase 27 requires W_long")
    long_encoder.wrapper.load_state_dict(long_wrapper_state_dict, strict=True)
    return Phase27UnifiedEmbedder(
        merged,
        long_encoder,
        long_query_rule=long_query_rule,
    )
