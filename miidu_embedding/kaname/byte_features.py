"""Table-free UTF-8 byte features, boundary masks, and span alignment utilities."""

from __future__ import annotations

import unicodedata
from typing import Iterable

import torch

ASCII_SEPARATORS = frozenset("/.:-_+=@&|#")
MIDDLE_DOT = "・"
SKIPPABLE_CHARS = ASCII_SEPARATORS | {MIDDLE_DOT}
MAX_SPAN_BYTES = 256


def normal_form(text: str) -> str:
    """Canonical NFKC + casefold + whitespace-collapsed normalization (matches Phase 7)."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def encode_utf8_bytes(text: str) -> bytes:
    """Encode text as UTF-8 bytes."""
    return text.encode("utf-8")


def bytes_to_bits(byte_ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert uint8/int64 byte tensor (..., L) to fixed 8-bit bipolar features in {-1, +1}^8."""
    shifts = torch.arange(8, device=byte_ids.device, dtype=torch.int64)
    bits = (byte_ids.to(torch.int64).unsqueeze(-1) >> shifts) & 1
    return bits.to(dtype) * 2.0 - 1.0


def utf8_internal_boundary_mask(
    byte_ids: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    """Return boolean mask of valid internal UTF-8 codepoint boundaries V.

    V = {t in {1, ..., N-1} : (b_t & 0xC0) != 0x80}.
    byte_ids: (B, L) integer tensor, valid_mask: (B, L) boolean tensor.
    """
    bsz, seq_len = byte_ids.shape
    if seq_len <= 1:
        return torch.zeros((bsz, seq_len), dtype=torch.bool, device=byte_ids.device)
    is_not_cont = (byte_ids & 0xC0) != 0x80
    pos = torch.arange(seq_len, device=byte_ids.device).unsqueeze(0)
    internal = (pos >= 1) & valid_mask & is_not_cont
    return internal


def utf8_valid_boundaries_bytes(data: bytes) -> list[int]:
    """Return sorted list of valid internal UTF-8 codepoint boundary indices in data."""
    n = len(data)
    return [t for t in range(1, n) if (data[t] & 0xC0) != 0x80]


def cap_span_256_bytes(data: bytes, start: int, end: int) -> list[tuple[int, int]]:
    """Split [start, end) into sub-spans of at most 256 bytes at UTF-8 codepoint boundaries."""
    if end - start <= MAX_SPAN_BYTES:
        return [(start, end)]
    out: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        if end - cur <= MAX_SPAN_BYTES:
            out.append((cur, end))
            break
        limit = cur + MAX_SPAN_BYTES
        # Step back to the last valid UTF-8 codepoint start <= limit
        cut = limit
        while cut > cur and (data[cut] & 0xC0) == 0x80:
            cut -= 1
        if cut == cur:
            # Should never happen for valid UTF-8, fallback to advancing 1 codepoint
            cut = cur + 1
            while cut < end and (data[cut] & 0xC0) == 0x80:
                cut += 1
        out.append((cur, cut))
        cur = cut
    return out


def _is_skippable_char(ch: str) -> bool:
    return ch.isspace() or ch in SKIPPABLE_CHARS


def align_partition_spans(
    norm_text: str, partition_pieces: Iterable[str]
) -> tuple[list[tuple[int, int]] | None, str | None]:
    """Align external partition_text strings to half-open UTF-8 byte intervals in norm_text.

    Follows Plan.md Section 3.3:
    - Searches each non-empty piece sequentially in norm_text by exact match.
    - Only whitespace, middle dot ('・'), and _ASCII_SEPARATORS may be skipped between pieces.
    - Leading skippable chars are merged into the first span; inter-span and trailing
      skippable chars are merged into the preceding span.
    - Input with only skippable chars becomes one span (0, len(B)).
    - Any span > 256 bytes is split at the last UTF-8 codepoint boundary within 256 bytes.
    """
    data = norm_text.encode("utf-8")
    n_bytes = len(data)
    if n_bytes == 0:
        return None, "empty_input"

    pieces = [p for p in partition_pieces if p]
    if not pieces:
        if all(_is_skippable_char(ch) for ch in norm_text):
            return cap_span_256_bytes(data, 0, n_bytes), None
        return None, "empty_partition_on_non_skippable"

    # Precompute char -> byte offset map
    char_to_byte = [0] * (len(norm_text) + 1)
    b_off = 0
    for idx, ch in enumerate(norm_text):
        char_to_byte[idx] = b_off
        b_off += len(ch.encode("utf-8"))
    char_to_byte[len(norm_text)] = b_off

    matched_char_ranges: list[tuple[int, int]] = []
    cursor = 0
    for p in pieces:
        pos = norm_text.find(p, cursor)
        if pos == -1:
            return None, "piece_not_found"
        skipped = norm_text[cursor:pos]
        if any(not _is_skippable_char(ch) for ch in skipped):
            return None, "non_skippable_gap"
        matched_char_ranges.append((pos, pos + len(p)))
        cursor = pos + len(p)

    trailing = norm_text[cursor:]
    if any(not _is_skippable_char(ch) for ch in trailing):
        return None, "non_skippable_trailing"

    # Build contiguous half-open byte intervals tiling [0, n_bytes)
    intervals: list[tuple[int, int]] = []
    for i, (c_start, c_end) in enumerate(matched_char_ranges):
        b_start = 0 if i == 0 else char_to_byte[c_start]
        if i + 1 < len(matched_char_ranges):
            b_end = char_to_byte[matched_char_ranges[i + 1][0]]
        else:
            b_end = n_bytes
        intervals.extend(cap_span_256_bytes(data, b_start, b_end))

    return intervals, None


def pad_byte_batch(
    byte_seqs: list[bytes],
    pad_value: int = 0,
    device: torch.device | None = None,
    max_len_bytes: int | None = MAX_SPAN_BYTES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a list of non-empty UTF-8 byte sequences into (byte_ids [B, L], valid_mask [B, L])."""
    if not byte_seqs:
        raise ValueError("byte_seqs must be non-empty")
    for idx, b in enumerate(byte_seqs):
        n = len(b)
        if n == 0:
            raise ValueError(f"Empty byte sequence at index {idx} is not allowed")
        if max_len_bytes is not None and n > max_len_bytes:
            raise ValueError(f"Byte sequence at index {idx} has length {n} > max_len_bytes {max_len_bytes}")
    bsz = len(byte_seqs)
    max_len = max(len(b) for b in byte_seqs)
    if 0 <= pad_value <= 255:
        buf = bytearray([pad_value]) * (bsz * max_len)
        lengths: list[int] = []
        for i, b in enumerate(byte_seqs):
            n = len(b)
            start = i * max_len
            buf[start : start + n] = b
            lengths.append(n)
        byte_ids_u8 = torch.frombuffer(buf, dtype=torch.uint8).view(bsz, max_len)
        if device is not None:
            byte_ids = byte_ids_u8.to(device=device, dtype=torch.long, non_blocking=True)
            lens_t = torch.tensor(lengths, dtype=torch.long, device=device)
            valid_mask = torch.arange(max_len, device=device).unsqueeze(0) < lens_t.unsqueeze(1)
        else:
            byte_ids = byte_ids_u8.to(dtype=torch.long)
            lens_t = torch.tensor(lengths, dtype=torch.long)
            valid_mask = torch.arange(max_len).unsqueeze(0) < lens_t.unsqueeze(1)
        return byte_ids, valid_mask

    byte_ids = torch.full((bsz, max_len), pad_value, dtype=torch.long)
    valid_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    for i, b in enumerate(byte_seqs):
        n = len(b)
        byte_ids[i, :n] = torch.tensor(list(b), dtype=torch.long)
        valid_mask[i, :n] = True
    if device is not None:
        byte_ids = byte_ids.to(device)
        valid_mask = valid_mask.to(device)
    return byte_ids, valid_mask
