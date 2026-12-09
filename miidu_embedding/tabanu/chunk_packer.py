"""Deterministic dictionary-free sentence-boundary chunk packing and strict <=1,024B bypass helpers."""

from __future__ import annotations

from dataclasses import dataclass

L_BYPASS = 1024
OVERLAP_MAX_BYTES = 128

PACK_MODES: tuple[str, ...] = (
    "fixed_1024",
    "sentpack_1024",
    "sentpack_512",
    "sentpack_256",
    "sentpack_1024_overlap",
)

_CLOSING_CHARS = frozenset("」』）)”’\"'】》〕〉］｝）】")
_JA_SENT_ENDS = frozenset("。！？")


@dataclass(frozen=True)
class ChunkSlice:
    owned_start: int
    owned_end: int
    enc_start: int
    enc_end: int

    @property
    def owned_len(self) -> int:
        return self.owned_end - self.owned_start

    @property
    def enc_len(self) -> int:
        return self.enc_end - self.enc_start

    @property
    def phys_pos(self) -> float:
        return (self.owned_start + self.owned_end) / (2.0 * 1024.0)


def _char_to_byte_offsets(text: str) -> list[int]:
    offs = [0] * (len(text) + 1)
    acc = 0
    for i, ch in enumerate(text):
        acc += len(ch.encode("utf-8"))
        offs[i + 1] = acc
    return offs


def split_atomic_sentences_bytes(raw: bytes) -> list[tuple[int, int]]:
    """Deterministically partition raw UTF-8 bytes into contiguous atomic sentence byte intervals.

    Uses only Unicode punctuation/newline rules (no dictionaries, regex tables, or tokenizers).
    Every returned [s, e) is a valid UTF-8 codepoint boundary, tiling [0, len(raw)) with zero gaps.
    """
    if not raw:
        raise ValueError("raw bytes must be non-empty")
    text = raw.decode("utf-8", errors="strict")
    b_offs = _char_to_byte_offsets(text)
    n_chars = len(text)

    intervals: list[tuple[int, int]] = []
    start_c = 0
    i = 0
    while i < n_chars:
        ch = text[i]
        is_boundary = False
        if ch == "\n":
            is_boundary = True
        elif ch in _JA_SENT_ENDS:
            while i + 1 < n_chars and text[i + 1] in _CLOSING_CHARS:
                i += 1
            is_boundary = True
        elif ch in ".!?":
            j = i
            while j + 1 < n_chars and text[j + 1] in _CLOSING_CHARS:
                j += 1
            if j + 1 >= n_chars or text[j + 1].isspace():
                i = j
                is_boundary = True

        if is_boundary:
            end_c = i + 1
            # Absorb horizontal whitespace right after sentence end into the same segment
            while end_c < n_chars and text[end_c] in (" ", "\t", "\u3000"):
                end_c += 1
            b_s, b_e = b_offs[start_c], b_offs[end_c]
            if b_e > b_s:
                intervals.append((b_s, b_e))
            start_c = end_c
            i = end_c
        else:
            i += 1

    if start_c < n_chars:
        b_s, b_e = b_offs[start_c], b_offs[n_chars]
        if b_e > b_s:
            intervals.append((b_s, b_e))

    return intervals


def split_utf8_range(raw: bytes, start: int, end: int, max_bytes: int) -> list[tuple[int, int]]:
    """Split [start, end) at valid UTF-8 codepoint boundaries so each piece <= max_bytes."""
    if max_bytes < 4:
        raise ValueError(f"max_bytes must be >= 4, got {max_bytes}")
    out: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        if end - cur <= max_bytes:
            out.append((cur, end))
            break
        cut = cur + max_bytes
        while cut > cur and (raw[cut] & 0xC0) == 0x80:
            cut -= 1
        if cut == cur:
            cut = cur + 1
            while cut < end and (raw[cut] & 0xC0) == 0x80:
                cut += 1
        out.append((cur, cut))
        cur = cut
    return out


def truncate_utf8_prefix_bytes(raw: bytes, max_bytes: int) -> bytes:
    """Truncate raw UTF-8 bytes to a valid codepoint boundary <= max_bytes."""
    if not raw:
        raise ValueError("raw bytes must be non-empty")
    if len(raw) <= max_bytes:
        return raw
    cut = max_bytes
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    if cut == 0:
        cut = 1
        while cut < len(raw) and (raw[cut] & 0xC0) == 0x80:
            cut += 1
    out = raw[:cut]
    out.decode("utf-8", errors="strict")
    return out


def truncate_utf8_prefix_sentence_or_cp(
    raw: bytes,
    min_bytes: int = 8193,
    max_bytes: int = 16384,
) -> bytes:
    """For >16,384B articles, cut at the largest valid UTF-8 sentence boundary in [min_bytes, max_bytes]
    (falling back to largest valid UTF-8 codepoint boundary <= max_bytes)."""
    if len(raw) <= max_bytes:
        raw.decode("utf-8", errors="strict")
        return raw
    atoms = split_atomic_sentences_bytes(raw)
    best_end: int | None = None
    for _, ae in atoms:
        if ae <= max_bytes:
            if ae >= min_bytes:
                best_end = ae
        else:
            break
    if best_end is not None:
        out = raw[:best_end]
        out.decode("utf-8", errors="strict")
        return out
    return truncate_utf8_prefix_bytes(raw, max_bytes)


def _overlap_suffix_start(
    raw: bytes,
    cand_start: int,
    owned_start: int,
    b_ov: int,
) -> int:
    """Find largest valid UTF-8 suffix start in [cand_start, owned_start] of byte length <= b_ov."""
    if b_ov <= 0 or owned_start <= cand_start:
        return owned_start
    avail = owned_start - cand_start
    if avail <= b_ov:
        return cand_start
    pos = owned_start - b_ov
    while pos < owned_start and (raw[pos] & 0xC0) == 0x80:
        pos += 1
    return pos


def pack_chunks(raw: bytes, mode: str = "sentpack_1024") -> list[ChunkSlice]:
    """Pack raw UTF-8 bytes into deterministic ChunkSlice list according to mode."""
    if not raw:
        raise ValueError("raw bytes must be non-empty")
    if mode not in PACK_MODES:
        raise ValueError(f"Unsupported pack mode {mode!r}; expected one of {PACK_MODES}")

    n_total = len(raw)
    if mode == "fixed_1024":
        spans = split_utf8_range(raw, 0, n_total, 1024)
        return [ChunkSlice(s, e, s, e) for s, e in spans]

    if mode == "sentpack_256":
        l_chunk = 256
    elif mode == "sentpack_512":
        l_chunk = 512
    else:
        l_chunk = 1024

    atoms = split_atomic_sentences_bytes(raw)
    # Break any single oversized atomic sentence into <= l_chunk valid UTF-8 units
    units: list[tuple[int, int]] = []
    for s, e in atoms:
        if e - s <= l_chunk:
            units.append((s, e))
        else:
            units.extend(split_utf8_range(raw, s, e, l_chunk))

    # Greedy packing: each chunk tracks (owned_start, owned_end, last_unit_start)
    packed: list[tuple[int, int, int]] = []
    cur_s = units[0][0]
    cur_e = units[0][1]
    last_u_s = units[0][0]
    for u_s, u_e in units[1:]:
        if u_e - cur_s <= l_chunk:
            cur_e = u_e
            last_u_s = u_s
        else:
            packed.append((cur_s, cur_e, last_u_s))
            cur_s = u_s
            cur_e = u_e
            last_u_s = u_s
    packed.append((cur_s, cur_e, last_u_s))

    use_overlap = mode == "sentpack_1024_overlap"
    slices: list[ChunkSlice] = []
    for idx, (os_i, oe_i, _) in enumerate(packed):
        if not use_overlap or idx == 0:
            slices.append(ChunkSlice(os_i, oe_i, os_i, oe_i))
        else:
            prev_os, _, prev_last_u_s = packed[idx - 1]
            cand_start = max(prev_os, prev_last_u_s)
            b_ov = min(OVERLAP_MAX_BYTES, l_chunk - (oe_i - os_i))
            enc_s = _overlap_suffix_start(raw, cand_start, os_i, b_ov)
            slices.append(ChunkSlice(os_i, oe_i, enc_s, oe_i))

    return slices
