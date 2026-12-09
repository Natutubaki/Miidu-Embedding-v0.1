"""JMTEB v1 adapter for P27_Full_s22 with unbounded long routing and verifiable sharded cache recovery."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
_ENV_JMTEB_SRC = os.environ.get("JMTEB_SRC_DIR")
JMTEB_SRC = Path(_ENV_JMTEB_SRC) if _ENV_JMTEB_SRC else (ROOT / "experiments/phase19_5/vendor/JMTEB/src")


def ensure_jmteb_importable(jmteb_src: Path = JMTEB_SRC) -> None:
    """Make official JMTEB v1 evaluators importable without sentence_transformers/openai."""
    src_str = str(jmteb_src)
    if jmteb_src.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)
    if "jmteb.embedders" in sys.modules:
        return
    base_path = jmteb_src / "jmteb" / "embedders" / "base.py"
    if not base_path.is_file():
        return
    jmteb_pkg = sys.modules.get("jmteb")
    if jmteb_pkg is None:
        jmteb_pkg = types.ModuleType("jmteb")
        jmteb_pkg.__path__ = [str(jmteb_src / "jmteb")]
        sys.modules["jmteb"] = jmteb_pkg
    embedders_pkg = types.ModuleType("jmteb.embedders")
    embedders_pkg.__path__ = [str(jmteb_src / "jmteb" / "embedders")]
    sys.modules["jmteb.embedders"] = embedders_pkg
    spec = importlib.util.spec_from_file_location("jmteb.embedders.base", base_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load JMTEB base embedder from {base_path}")
    base_mod = importlib.util.module_from_spec(spec)
    sys.modules["jmteb.embedders.base"] = base_mod
    spec.loader.exec_module(base_mod)
    embedders_pkg.TextEmbedder = base_mod.TextEmbedder  # type: ignore[attr-defined]


ensure_jmteb_importable()
from jmteb.embedders.base import TextEmbedder  # noqa: E402

from phase20.src.chunk_packer import L_BYPASS, pack_chunks, truncate_utf8_prefix_bytes
from phase27.src.models import PROFILE_MAX_BYTES, Phase27UnifiedEmbedder, ProfileName

MODE_PREFIX_QUERY = "__p27_mode__:query"
MODE_PREFIX_DOC = "__p27_mode__:doc"
MODE_PREFIX_SYM = "__p27_mode__:sym"

_PREFIX_TO_MODE: dict[str | None, str] = {
    None: "sym",
    "": "sym",
    MODE_PREFIX_SYM: "sym",
    MODE_PREFIX_QUERY: "query",
    MODE_PREFIX_DOC: "doc",
}


def resolve_mode(prefix: str | None = None, mode: str | None = None) -> str:
    """Resolve Phase 27 routing mode from official JMTEB prefix argument or explicit mode kwarg."""
    if mode is not None:
        if mode not in ("sym", "query", "doc"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if prefix is not None and prefix != "" and _PREFIX_TO_MODE.get(prefix) != mode:
            raise ValueError(f"Conflicting prefix={prefix!r} and mode={mode!r}")
        return mode
    if prefix not in _PREFIX_TO_MODE:
        raise ValueError(
            f"Unsupported raw text prefix {prefix!r}; P27_Full_s22 uses mode tokens only "
            f"({MODE_PREFIX_QUERY!r}, {MODE_PREFIX_DOC!r}, {MODE_PREFIX_SYM!r})"
        )
    return _PREFIX_TO_MODE[prefix]


def normalize_text_to_utf8(text: str | None) -> tuple[bytes, int, bool]:
    """Encode a JMTEB text item to valid UTF-8 bytes; empty strings fall back to b' '."""
    s = "" if text is None else str(text)
    raw = s.encode("utf-8", errors="replace")
    if len(raw) == 0:
        return b" ", 0, True
    return raw, len(raw), False


def compute_ordered_input_sha256(texts: Sequence[str | None]) -> str:
    """Order-sensitive SHA-256 over the exact input sequence for shard/cache verification."""
    h = hashlib.sha256()
    h.update(f"count={len(texts)}\n".encode("utf-8"))
    for idx, t in enumerate(texts):
        s = "" if t is None else str(t)
        b = s.encode("utf-8", errors="replace")
        h.update(f"{idx}:{len(b)}:".encode("utf-8"))
        h.update(b)
        h.update(b"\n")
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def compute_logical_input_stats(
    texts: Sequence[str | None],
    *,
    mode: str,
    profile: ProfileName,
    long_query_rule: str,
) -> dict[str, Any]:
    """Compute exact logical routing/byte/truncation statistics independent of cache hit/miss."""
    max_bytes = PROFILE_MAX_BYTES[profile]
    total = len(texts)
    empty_count = 0
    truncated_count = 0
    long_query_trunc1024_count = 0
    short_count = 0
    long_count = 0
    max_raw_bytes = 0
    sum_raw_bytes = 0
    sum_consumed_bytes = 0
    max_chunk_count = 0
    route_counts = {"short_sym": 0, "short_query": 0, "short_doc": 0, "long_w_long": 0}

    for text in texts:
        raw, raw_len, is_empty = normalize_text_to_utf8(text)
        if is_empty:
            empty_count += 1
        sum_raw_bytes += raw_len
        if raw_len > max_raw_bytes:
            max_raw_bytes = raw_len

        eff = raw
        if max_bytes is not None and len(eff) > max_bytes:
            truncated_count += 1
            eff = truncate_utf8_prefix_bytes(eff, max_bytes)

        if mode == "query" and len(eff) > L_BYPASS and long_query_rule == "trunc1024":
            long_query_trunc1024_count += 1
            eff = truncate_utf8_prefix_bytes(eff, L_BYPASS)
            short_count += 1
            route_counts["short_query"] += 1
            sum_consumed_bytes += len(eff)
        elif len(eff) <= L_BYPASS:
            short_count += 1
            route_counts[f"short_{mode}"] += 1
            sum_consumed_bytes += len(eff)
        else:
            long_count += 1
            route_counts["long_w_long"] += 1
            chunks = pack_chunks(eff, "fixed_1024")
            n_chunks = len(chunks)
            if n_chunks > max_chunk_count:
                max_chunk_count = n_chunks
            sum_consumed_bytes += sum(c.owned_len for c in chunks)

    return {
        "total_texts": total,
        "mode": mode,
        "profile": profile,
        "max_bytes_cap": max_bytes,
        "empty_texts": empty_count,
        "truncated_texts": truncated_count,
        "long_query_trunc1024_count": long_query_trunc1024_count,
        "short_count": short_count,
        "long_count": long_count,
        "max_raw_bytes": max_raw_bytes,
        "sum_raw_bytes": sum_raw_bytes,
        "sum_consumed_bytes": sum_consumed_bytes,
        "max_chunk_count": max_chunk_count,
        "route_counts": route_counts,
    }


@dataclass(frozen=True)
class CacheKeyContext:
    bundle_sha256: str
    code_git_diff_sha256: str = "local_dev"
    preprocessing_id: str = "utf8_raw_empty_space_v1"
    hf_dataset_revision: str = "6064d6d00e3eccca0f9673621022b409f79d1a18"


class Phase27JMTEBEmbedder(TextEmbedder):
    """JMTEB v1 TextEmbedder wrapping Phase27UnifiedEmbedder with verifiable sharded cache recovery."""

    def __init__(
        self,
        router: Phase27UnifiedEmbedder,
        *,
        profile: ProfileName = "unbounded",
        infer_dtype: str = "bf16",
        short_batch_bytes: int = 16_384,
        short_batch_items: int = 64,
        long_batch_chunks: int = 64,
        long_chunk_bytes_per_call: int = 16_384,
        shard_size: int = 100_000,
        cache_context: CacheKeyContext | None = None,
    ) -> None:
        if profile not in PROFILE_MAX_BYTES:
            raise ValueError(f"Unsupported profile: {profile!r}")
        if infer_dtype not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported infer_dtype: {infer_dtype!r}")
        self.router = router.eval()
        self.profile: ProfileName = profile
        self.infer_dtype = infer_dtype
        self.short_batch_bytes = short_batch_bytes
        self.short_batch_items = short_batch_items
        self.long_batch_chunks = long_batch_chunks
        self.long_chunk_bytes_per_call = long_chunk_bytes_per_call
        self.shard_size = shard_size
        self.cache_context = cache_context or CacheKeyContext(bundle_sha256="untracked")
        self._output_dim = 768
        self._chunk_size = shard_size
        self.set_output_numpy()
        self.reset_stats()

    def get_output_dim(self) -> int:
        return self._output_dim

    def _device(self) -> torch.device:
        return next(self.router.parameters()).device

    def reset_stats(self) -> None:
        self._stats: dict[str, Any] = {
            "calls": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "shards_reused": 0,
            "shards_computed": 0,
            "total_texts": 0,
            "empty_texts": 0,
            "truncated_texts": 0,
            "long_query_trunc1024_count": 0,
            "short_count": 0,
            "long_count": 0,
            "max_raw_bytes": 0,
            "sum_raw_bytes": 0,
            "sum_consumed_bytes": 0,
            "max_chunk_count": 0,
            "route_counts": {"short_sym": 0, "short_query": 0, "short_doc": 0, "long_w_long": 0},
            "modes_seen": {"sym": 0, "query": 0, "doc": 0},
        }

    def _accumulate_logical_stats(self, logical: dict[str, Any]) -> None:
        self._stats["calls"] += 1
        self._stats["total_texts"] += logical["total_texts"]
        self._stats["empty_texts"] += logical["empty_texts"]
        self._stats["truncated_texts"] += logical["truncated_texts"]
        self._stats["long_query_trunc1024_count"] += logical["long_query_trunc1024_count"]
        self._stats["short_count"] += logical["short_count"]
        self._stats["long_count"] += logical["long_count"]
        self._stats["max_raw_bytes"] = max(self._stats["max_raw_bytes"], logical["max_raw_bytes"])
        self._stats["sum_raw_bytes"] += logical["sum_raw_bytes"]
        self._stats["sum_consumed_bytes"] += logical["sum_consumed_bytes"]
        self._stats["max_chunk_count"] = max(self._stats["max_chunk_count"], logical["max_chunk_count"])
        for k, v in logical["route_counts"].items():
            self._stats["route_counts"][k] += v
        self._stats["modes_seen"][logical["mode"]] += logical["total_texts"]

    def get_stats(self) -> dict[str, Any]:
        return {
            **self._stats,
            "route_counts": dict(self._stats["route_counts"]),
            "modes_seen": dict(self._stats["modes_seen"]),
        }

    def _autocast_ctx(self):
        dev = self._device()
        if self.infer_dtype == "bf16" and dev.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _encode_batch_raw(self, texts: Sequence[str], *, mode: str) -> np.ndarray:
        """Encode a list of texts with length-sorted short/long bucketing and exact order restoration."""
        if not texts:
            return np.zeros((0, self._output_dim), dtype=np.float32)

        max_bytes = PROFILE_MAX_BYTES[self.profile]
        long_query_rule = self.router.long_query_rule or "w_long"

        # Classify each item into short or long bucket with effective byte length.
        short_items: list[tuple[int, bytes]] = []
        long_items: list[tuple[int, bytes, int]] = []
        for idx, text in enumerate(texts):
            raw, _, _ = normalize_text_to_utf8(text)
            eff = truncate_utf8_prefix_bytes(raw, max_bytes) if (max_bytes is not None and len(raw) > max_bytes) else raw
            if mode == "query" and len(eff) > L_BYPASS and long_query_rule == "trunc1024":
                eff = truncate_utf8_prefix_bytes(eff, L_BYPASS)
                short_items.append((idx, eff))
            elif len(eff) <= L_BYPASS:
                short_items.append((idx, eff))
            else:
                n_chunks = (len(eff) + L_BYPASS - 1) // L_BYPASS
                long_items.append((idx, eff, n_chunks))

        out = np.empty((len(texts), self._output_dim), dtype=np.float32)

        # Process short bucket sorted by byte length to minimize padding waste.
        if short_items:
            short_items.sort(key=lambda x: (len(x[1]), x[0]))
            batch_idx: list[int] = []
            batch_raw: list[bytes] = []
            batch_bytes = 0

            def _flush_short() -> None:
                nonlocal batch_idx, batch_raw, batch_bytes
                if not batch_raw:
                    return
                with torch.inference_mode(), self._autocast_ctx():
                    vecs = self.router.forward_texts(
                        batch_raw,
                        mode=mode,
                        profile=self.profile,
                        return_aux=False,
                        max_chunk_items=self.long_batch_chunks,
                        max_chunk_bytes_per_call=self.long_chunk_bytes_per_call,
                    )
                arr = vecs.detach().float().cpu().numpy()
                if not np.isfinite(arr).all():
                    raise RuntimeError("Non-finite values detected in short encoding output")
                norms = np.linalg.norm(arr, axis=-1)
                if not np.allclose(norms, 1.0, atol=1e-5, rtol=0.0):
                    raise RuntimeError(f"Unit-norm violation in short encoding: min={norms.min()}, max={norms.max()}")
                out[batch_idx] = arr
                batch_idx, batch_raw, batch_bytes = [], [], 0

            for idx, raw in short_items:
                if batch_raw and (
                    len(batch_raw) >= self.short_batch_items
                    or batch_bytes + len(raw) > self.short_batch_bytes
                ):
                    _flush_short()
                batch_idx.append(idx)
                batch_raw.append(raw)
                batch_bytes += len(raw)
            _flush_short()

        # Process long bucket sorted by chunk count; ultra-long docs (> long_batch_chunks) run solo.
        if long_items:
            long_items.sort(key=lambda x: (x[2], len(x[1]), x[0]))
            batch_idx = []
            batch_raw = []
            batch_chunks = 0

            def _flush_long() -> None:
                nonlocal batch_idx, batch_raw, batch_chunks
                if not batch_raw:
                    return
                with torch.inference_mode(), self._autocast_ctx():
                    vecs = self.router.forward_texts(
                        batch_raw,
                        mode=mode,
                        profile=self.profile,
                        return_aux=False,
                        max_chunk_items=self.long_batch_chunks,
                        max_chunk_bytes_per_call=self.long_chunk_bytes_per_call,
                    )
                arr = vecs.detach().float().cpu().numpy()
                if not np.isfinite(arr).all():
                    raise RuntimeError("Non-finite values detected in long encoding output")
                norms = np.linalg.norm(arr, axis=-1)
                if not np.allclose(norms, 1.0, atol=1e-5, rtol=0.0):
                    raise RuntimeError(f"Unit-norm violation in long encoding: min={norms.min()}, max={norms.max()}")
                out[batch_idx] = arr
                batch_idx, batch_raw, batch_chunks = [], [], 0

            for idx, raw, n_chunks in long_items:
                if batch_raw and (batch_chunks + n_chunks > self.long_batch_chunks):
                    _flush_long()
                batch_idx.append(idx)
                batch_raw.append(raw)
                batch_chunks += n_chunks
                if batch_chunks >= self.long_batch_chunks:
                    _flush_long()
            _flush_long()

        return out

    def encode(
        self,
        text: str | list[str],
        prefix: str | None = None,
        **kwargs,
    ) -> np.ndarray | torch.Tensor:
        mode = resolve_mode(prefix=prefix, mode=kwargs.get("mode"))
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        logical = compute_logical_input_stats(
            texts,
            mode=mode,
            profile=self.profile,
            long_query_rule=self.router.long_query_rule or "w_long",
        )
        self._accumulate_logical_stats(logical)
        arr = self._encode_batch_raw(texts, mode=mode)
        result = arr[0] if single else arr
        if self.convert_to_tensor:
            return torch.from_numpy(result)
        return result

    def _shard_dir_for_cache(self, cache_path: Path) -> Path:
        return cache_path.parent / f"{cache_path.stem}.shards"

    def _expected_shard_meta(
        self,
        shard_texts: Sequence[str],
        *,
        mode: str,
        save_dtype: str,
        start: int,
        end: int,
    ) -> dict[str, Any]:
        return {
            "bundle_sha256": self.cache_context.bundle_sha256,
            "code_git_diff_sha256": self.cache_context.code_git_diff_sha256,
            "infer_dtype": self.infer_dtype,
            "save_dtype": save_dtype,
            "preprocessing_id": self.cache_context.preprocessing_id,
            "role_mode": mode,
            "r_q_long_rule": self.router.long_query_rule or "w_long",
            "profile": self.profile,
            "max_bytes_cap": PROFILE_MAX_BYTES[self.profile],
            "hf_dataset_revision": self.cache_context.hf_dataset_revision,
            "ordered_id_text_input_sha256": compute_ordered_input_sha256(shard_texts),
            "shard_range": [start, end],
            "shard_count": end - start,
            "shard_shape": [end - start, self._output_dim],
        }

    def _try_load_verified_shard(
        self,
        shard_npy: Path,
        shard_meta_path: Path,
        expected_meta: dict[str, Any],
        save_dtype: str,
    ) -> np.ndarray | None:
        if not shard_npy.is_file() or not shard_meta_path.is_file():
            return None
        try:
            meta = json.loads(shard_meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        for key, val in expected_meta.items():
            if meta.get(key) != val:
                return None
        expected_out_sha = meta.get("output_sha256")
        if not isinstance(expected_out_sha, str) or len(expected_out_sha) != 64:
            return None
        try:
            arr = np.load(shard_npy, allow_pickle=False)
        except Exception:
            return None
        if list(arr.shape) != expected_meta["shard_shape"]:
            return None
        if str(arr.dtype) != str(np.dtype(save_dtype)):
            return None
        if not np.isfinite(arr).all():
            return None
        if array_sha256(arr) != expected_out_sha:
            return None
        return arr

    def _write_verified_shard(
        self,
        arr: np.ndarray,
        shard_npy: Path,
        shard_meta_path: Path,
        expected_meta: dict[str, Any],
        save_dtype: str,
    ) -> None:
        arr_cast = np.ascontiguousarray(arr.astype(save_dtype, copy=False))
        if not np.isfinite(arr_cast).all():
            raise RuntimeError("Refusing to persist non-finite shard embeddings")
        out_sha = array_sha256(arr_cast)

        # Atomic write for .npy (write tmp -> fsync -> replace) and reread verification.
        tmp_npy = shard_npy.with_suffix(".tmp.npy")
        with tmp_npy.open("wb") as f:
            np.save(f, arr_cast, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_npy, shard_npy)

        # Read back and verify shape, finiteness, and SHA-256 before committing meta.json.
        reread = np.load(shard_npy, allow_pickle=False)
        if list(reread.shape) != expected_meta["shard_shape"] or not np.isfinite(reread).all():
            raise RuntimeError(f"Reread verification failed for {shard_npy}")
        if array_sha256(reread) != out_sha:
            raise RuntimeError(f"Reread SHA-256 mismatch for {shard_npy}")

        full_meta = {**expected_meta, "output_sha256": out_sha, "status": "verified"}
        tmp_meta = shard_meta_path.with_suffix(".tmp.json")
        tmp_meta.write_text(json.dumps(full_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_meta, shard_meta_path)

    def batch_encode_with_cache(
        self,
        text_list: list[str],
        prefix: str | None = None,
        cache_path: str | os.PathLike[str] | None = None,
        overwrite_cache: bool = False,
        dtype: str = "float32",
        **kwargs,
    ) -> np.ndarray | torch.Tensor:
        """Encode with sharded atomic persistence, corruption recovery, and cache-invariant logical stats."""
        mode = resolve_mode(prefix=prefix, mode=kwargs.get("mode"))
        logical = compute_logical_input_stats(
            text_list,
            mode=mode,
            profile=self.profile,
            long_query_rule=self.router.long_query_rule or "w_long",
        )
        self._accumulate_logical_stats(logical)

        if cache_path is None:
            self._stats["cache_misses"] += 1
            arr = self._encode_batch_raw(text_list, mode=mode).astype(dtype, copy=False)
            return torch.from_numpy(arr) if self.convert_to_tensor else arr

        shard_dir = self._shard_dir_for_cache(Path(cache_path))
        shard_dir.mkdir(parents=True, exist_ok=True)
        n_total = len(text_list)
        result = np.empty((n_total, self._output_dim), dtype=dtype)

        all_reused = True
        shard_idx = 0
        for start in range(0, n_total, self.shard_size):
            end = min(start + self.shard_size, n_total)
            shard_texts = text_list[start:end]
            shard_npy = shard_dir / f"shard_{shard_idx:04d}.npy"
            shard_meta = shard_dir / f"shard_{shard_idx:04d}.meta.json"
            expected_meta = self._expected_shard_meta(
                shard_texts,
                mode=mode,
                save_dtype=dtype,
                start=start,
                end=end,
            )
            loaded = None
            if not overwrite_cache:
                loaded = self._try_load_verified_shard(shard_npy, shard_meta, expected_meta, dtype)
            if loaded is not None:
                result[start:end] = loaded
                self._stats["shards_reused"] += 1
            else:
                all_reused = False
                computed = self._encode_batch_raw(shard_texts, mode=mode).astype(dtype, copy=False)
                self._write_verified_shard(computed, shard_npy, shard_meta, expected_meta, dtype)
                result[start:end] = computed
                self._stats["shards_computed"] += 1
            shard_idx += 1

        if all_reused and n_total > 0:
            self._stats["cache_hits"] += 1
        else:
            self._stats["cache_misses"] += 1

        if self.convert_to_tensor:
            return torch.from_numpy(result)
        return result
