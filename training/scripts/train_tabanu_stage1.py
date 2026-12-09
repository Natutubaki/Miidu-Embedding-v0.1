"""Train the fixed Phase 27C Stage 1 long-wrapper candidates for seeds 11/22/33.

The script builds one frozen E_sym chunk cache per seed from the inherited Wiki
long-main training rows and the audited Phase 27 non-Wiki long-main rows. It
reads only train assets and their public audit receipts.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments"
PHASE = EXPERIMENTS / "phase27"
P20_DATA = EXPERIMENTS / "phase20" / "data"
P27_TRAIN = PHASE / "data" / "train"
STAGE27A = PHASE / "results" / "stage27a1"
STAGE27C = PHASE / "results" / "stage27c" / "stage1"
TEACHER_CACHE = PHASE / "results" / "stage27c" / "teacher_cache"
CHECKPOINTS = STAGE27C / "checkpoints"
TRAINING_RECEIPTS = STAGE27C / "training"

P20_MAIN_JSONL = P20_DATA / "train_p20_main.jsonl"
P20_MAIN_PT = P20_DATA / "train_p20_main.pt"
P20_AUDIT = P20_DATA / "dataset_audit_phase20.json"
P20_TEACHER_MANIFEST = P20_DATA / "teacher_cache_manifest.json"
P27_MAIN_JSONL = P27_TRAIN / "train_p27_nonwiki_long_main.jsonl"
P27_TRAIN_SUMMARY = STAGE27A / "train_prep_summary.json"
P27_G1_RECEIPT = STAGE27A / "dataset_audit_phase27.json"

FEATURE_CACHE = STAGE27C / "frozen_chunk_cache_seed11.pt"
FEATURE_MANIFEST = STAGE27C / "frozen_chunk_cache_seed11.json"

P26_BASES = {
    11: {
        "path": "experiments/phase26/results/stage26c/checkpoints/Uniform_70320.pt",
        "sha256": "b1813b24dc45d82850d0e09a289868c86fa16aed2bcbadefa179b48a286aa575",
    },
    22: {
        "path": "experiments/phase26/results/stage26d/checkpoints/seed22_70320.pt",
        "sha256": "7c63cf4495c4f1f0cec2aa6438f752dea557786cd1cdf7e5a99778836eccfd74",
    },
    33: {
        "path": "experiments/phase26/results/stage26d/checkpoints/seed33_70320.pt",
        "sha256": "a8b81c6e5caf553d4d698742ac9ffc60b8bc8511380a8f28b67780d1b46f02a4",
    },
}
PLAN_SHA256 = "ff2ec8ff10170d1ea2502d968617c10229d7732f483d185633d632e28059b888"

DEFAULT_SEED = 11
SEED = DEFAULT_SEED
SUPPORTED_SEEDS = tuple(P26_BASES)
MIX_SELECTION_SEED = 27
TRAIN_BATCH_SIZE = 64
TRAIN_EPOCHS = 3
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0
CHECKPOINT_INTERVAL = 256
PACK_MODE = "fixed_1024"
MAX_CHUNK_ITEMS = 32
MAX_CHUNK_BYTES_PER_CALL = 16_384
L1_SETTINGS = {"alpha": 0.5, "beta": 0.05, "tau": 0.07}
_FEATURE_CACHE_MEMORY: dict[int, tuple[FrozenChunkCache, dict[str, Any]]] = {}

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

import torch

from phase19.src.hierarchical_encoder import (
    Phase19TextEncoder,
    assert_strictly_table_free,
    preset_model_config,
)
from phase20.src.dataset import (
    LongTextRecord,
    SameArticleDisjointBatchSampler,
    load_p20_main_records,
)
from phase20.src.lock_ledger import file_sha256
from phase20.src.losses import compute_phase20_l1_loss
from phase20.src.long_wrapper_encoder import EXPECTED_PHASE20_PARAMS, preset_phase20_config
from phase20.src.train_p20 import (
    FrozenChunkCache,
    FrozenDocCacheEntry,
    build_frozen_chunk_cache,
    forward_from_frozen_cache,
    set_seed,
)
from phase22.data import write_json
from phase27.src.models import build_phase27_long_encoder


@dataclass(frozen=True)
class Stage1Record:
    source: str
    row_id: str
    group_id: str
    raw_bytes: bytes
    teacher: torch.Tensor | None


CONDITIONS = {
    "W1_S1_wiki": {"updates": 1_785, "sources": {"wiki": 38_080}},
    "W1_S1_mix_1785": {"updates": 1_785, "sources": {"wiki": 19_040, "nonwiki": 19_040}},
    "W1_S1_mix_3585": {"updates": 3_585, "sources": {"wiki": 38_080, "nonwiki": 38_400}},
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _json_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _source_hashes() -> dict[str, str]:
    return {
        "wiki_main_jsonl_sha256": file_sha256(P20_MAIN_JSONL),
        "wiki_main_pt_sha256": file_sha256(P20_MAIN_PT),
        "wiki_audit_sha256": file_sha256(P20_AUDIT),
        "wiki_teacher_manifest_sha256": file_sha256(P20_TEACHER_MANIFEST),
        "nonwiki_main_jsonl_sha256": file_sha256(P27_MAIN_JSONL),
        "nonwiki_prep_sha256": file_sha256(P27_TRAIN_SUMMARY),
        "g1_receipt_sha256": file_sha256(P27_G1_RECEIPT),
    }


def _feature_paths(seed: int) -> tuple[Path, Path]:
    if seed not in P26_BASES:
        raise ValueError(f"Unsupported Phase 27C seed {seed}; expected {SUPPORTED_SEEDS}")
    if seed == DEFAULT_SEED:
        return FEATURE_CACHE, FEATURE_MANIFEST
    return (
        STAGE27C / f"frozen_chunk_cache_seed{seed}.pt",
        STAGE27C / f"frozen_chunk_cache_seed{seed}.json",
    )


def _load_base(seed: int = DEFAULT_SEED) -> tuple[Phase19TextEncoder, dict[str, Any]]:
    if seed not in P26_BASES:
        raise ValueError(f"Unsupported Phase 27C seed {seed}; expected {SUPPORTED_SEEDS}")
    base_spec = P26_BASES[seed]
    relative_path = base_spec["path"]
    path = (ROOT / relative_path).resolve(strict=True)
    if path != ROOT / relative_path:
        raise ValueError("P26_Uniform base path resolves outside its fixed path")
    digest = file_sha256(path)
    if digest != base_spec["sha256"]:
        raise ValueError(f"P26_Uniform seed{seed} checkpoint SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("condition") != "Uniform"
            or payload.get("training", {}).get("updates") != 70_320
            or payload.get("seed", DEFAULT_SEED) != seed):
        raise ValueError(f"Unexpected P26_Uniform seed{seed} checkpoint metadata")
    model = Phase19TextEncoder(preset_model_config("Direct_Large")).eval()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    assert_strictly_table_free(model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 15_303_168:
        raise ValueError(f"Unexpected P26_Uniform parameter count {parameter_count}")
    return model, {
        "model_alias": "P26_Uniform",
        "adoption_mode": "pi_waiver",
        "seed": seed,
        "path": relative_path,
        "checkpoint_sha256": digest,
        "parameter_count": parameter_count,
    }


def _teacher_targets(source: str, row_ids: list[str]) -> tuple[torch.Tensor, Path]:
    path = TEACHER_CACHE / f"train_{source}_main.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing audited Stage 27C teacher cache: {path}")
    # Share the cache owner's full identity verifier (source order, teacher assets,
    # Phase 20 reuse provenance, FP16 storage, finiteness and unit norm).
    from phase27.scripts.cache_stage27c_teacher import load_main_targets

    return load_main_targets(source, row_ids), path


def load_stage1_records(*, load_targets: bool = True) -> list[Stage1Record]:
    """Load audited Wiki and non-Wiki long-main rows in their frozen file order."""
    wiki_audit = read_json(P20_AUDIT)
    if wiki_audit.get("test_locked") is not True:
        raise ValueError("Phase 20 train source does not establish a locked test split")
    wiki_all = load_p20_main_records(P20_MAIN_JSONL, P20_MAIN_PT, expected_split="train")
    wiki = [row for row in wiki_all if row.byte_len > 1_024]
    if len(wiki) != 38_080:
        raise ValueError(f"Expected 38,080 inherited Wiki long-main rows, got {len(wiki)}")

    g1 = read_json(P27_G1_RECEIPT)
    if g1.get("gate") != "G1-27" or g1.get("passed") is not True or g1.get("test_unlocked") is not False:
        raise ValueError("Stage 27C requires a passed, still-locked Gate G1-27 receipt")
    if g1.get("counts", {}).get("train_p27_nonwiki_long_main", {}).get("count") != 38_400:
        raise ValueError("G1-27 does not establish 38,400 non-Wiki long-main rows")
    prep = read_json(P27_TRAIN_SUMMARY)
    nonwiki_meta = prep.get("outputs", {}).get("train_p27_nonwiki_long_main", {})
    if (prep.get("status") != "passed" or nonwiki_meta.get("rows") != 38_400
            or file_sha256(P27_MAIN_JSONL) != nonwiki_meta.get("sha256")):
        raise ValueError("Non-Wiki long-main rows differ from the Stage 27A prepared training asset")
    nonwiki = read_jsonl(P27_MAIN_JSONL)
    if len(nonwiki) != 38_400:
        raise ValueError(f"Expected 38,400 non-Wiki long-main rows, got {len(nonwiki)}")

    source_hashes = _source_hashes()
    wiki_ids = [row.sample_id for row in wiki]
    nonwiki_ids = [row["doc_id"] for row in nonwiki]
    if len(set(wiki_ids)) != len(wiki_ids) or len(set(nonwiki_ids)) != len(nonwiki_ids):
        raise ValueError("Stage 27C long-main source IDs must be unique")

    if load_targets:
        wiki_targets, wiki_teacher_path = _teacher_targets("wiki", wiki_ids)
        nonwiki_targets, nonwiki_teacher_path = _teacher_targets("nonwiki", nonwiki_ids)
    else:
        wiki_targets = torch.zeros((len(wiki), 768), dtype=torch.float32)
        nonwiki_targets = torch.zeros((len(nonwiki), 768), dtype=torch.float32)
        wiki_teacher_path = nonwiki_teacher_path = None

    records: list[Stage1Record] = []
    for index, row in enumerate(wiki):
        records.append(Stage1Record(
            source="wiki",
            row_id=row.sample_id,
            group_id=f"wiki:{row.article_id}",
            raw_bytes=row.raw_bytes,
            teacher=wiki_targets[index] if load_targets else None,
        ))
    del wiki_all, wiki
    for index, row in enumerate(nonwiki):
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Non-Wiki row {index} has no text")
        raw = text.encode("utf-8", errors="strict")
        if len(raw) != row.get("byte_len") or len(raw) <= 1_024 or len(raw) > 8_192:
            raise ValueError(f"Invalid non-Wiki long-main byte length at row {index}")
        records.append(Stage1Record(
            source="nonwiki",
            row_id=row["doc_id"],
            group_id=f"nonwiki:{row['parent_doc_id']}",
            raw_bytes=raw,
            teacher=nonwiki_targets[index] if load_targets else None,
        ))
    del nonwiki

    if load_targets:
        assert wiki_teacher_path is not None and nonwiki_teacher_path is not None
        # Cache source hashes are included in the training identity separately.
    return records


def _ordered_row_bindings(records: list[Stage1Record]) -> list[dict[str, str]]:
    return [{"source": record.source, "row_id": record.row_id} for record in records]


def _cache_identity(records: list[Stage1Record], base: dict[str, Any], seed: int) -> dict[str, Any]:
    config = {
        "arch_mode": "wrapped",
        "pack_mode": PACK_MODE,
        "bypass_bytes": 1_024,
        "wrapper_variant": "W_res",
        "interface_mode": "I_vec1",
        "wrapper_d": 512,
        "wrapper_layers": 3,
        "wrapper_heads": 8,
        "wrapper_d_ff": 896,
        "wrapper_queries": 4,
    }
    row_bindings = _ordered_row_bindings(records)
    return {
        "schema_version": 1,
        "artifact": "phase27c_stage1_frozen_p26_uniform_e_sym_chunks",
        "seed": seed,
        "base": base,
        "source_sha256": _source_hashes(),
        "ordered_rows": row_bindings,
        "ordered_rows_sha256": _json_sha256(row_bindings),
        "model_config": config,
        "cache_settings": {
            "bf16": True,
            "need_pooled": True,
            "max_chunk_items": MAX_CHUNK_ITEMS,
            "max_chunk_bytes_per_call": MAX_CHUNK_BYTES_PER_CALL,
        },
        "code_sha256": code_hashes(),
        "plan_sha256": PLAN_SHA256,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "test_unlocked": False,
    }


def code_hashes() -> dict[str, str]:
    paths = (
        PHASE / "Plan.md",
        PHASE / "src" / "models.py",
        PHASE / "scripts" / "train_stage27c_stage1.py",
        EXPERIMENTS / "phase20" / "src" / "train_p20.py",
        EXPERIMENTS / "phase20" / "src" / "dataset.py",
        EXPERIMENTS / "phase20" / "src" / "long_wrapper_encoder.py",
        EXPERIMENTS / "phase20" / "src" / "chunk_packer.py",
        EXPERIMENTS / "phase20" / "src" / "losses.py",
        EXPERIMENTS / "phase19" / "src" / "hierarchical_encoder.py",
    )
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def prepare_feature_cache(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The public frozen E_sym feature cache requires CUDA BF16")
    feature_cache, feature_manifest = _feature_paths(seed)
    records = load_stage1_records(load_targets=False)
    base_model, base_provenance = _load_base(seed)
    model = build_phase27_long_encoder(base_encoder=base_model.encoder)
    model.freeze_encoder(True)
    model.to("cuda").eval()
    expected_params = EXPECTED_PHASE20_PARAMS["W_L3_I1"]
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if total_params != expected_params or trainable_params != 9_644_033:
        raise ValueError("W_L3_I1/I_vec1 parameter counts differ from the Phase 27 contract")

    identity = _cache_identity(records, base_provenance, seed)
    if feature_cache.exists():
        cache, saved_identity = _read_feature_payload(feature_cache)
        if saved_identity != identity:
            raise ValueError("Existing Stage 27C frozen cache identity differs from current inputs/code")
    else:
        frozen_cache = build_frozen_chunk_cache(
            model.encoder,
            records,
            pack_mode=PACK_MODE,
            need_pooled=True,
            device="cuda",
            bf16=True,
            max_chunk_bytes_per_call=MAX_CHUNK_BYTES_PER_CALL,
            max_chunk_items=MAX_CHUNK_ITEMS,
        )
        if (frozen_cache.pack_mode != PACK_MODE or not frozen_cache.need_pooled
                or len(frozen_cache.entries) != len(records)
                or any(not entry.is_long for entry in frozen_cache.entries)):
            raise RuntimeError("The Stage 27C cache must contain pooled long chunk features for every row")
        payload = {"identity": identity, "cache": frozen_cache}
        _atomic_torch_save(feature_cache, payload)
        cache = frozen_cache
        saved_identity = identity

    if feature_manifest.exists():
        manifest = read_json(feature_manifest)
        if manifest.get("identity") != identity or manifest.get("cache_sha256") != file_sha256(feature_cache):
            raise ValueError("Existing Stage 27C frozen cache manifest differs from its payload")
    else:
        manifest = {
            "schema_version": 1,
            "identity": identity,
            "cache_path": str(feature_cache.relative_to(ROOT)).replace("\\", "/"),
            "cache_sha256": file_sha256(feature_cache),
            "row_count": len(records),
            "cache_type": "FrozenChunkCache",
            "test_unlocked": False,
        }
        write_json(feature_manifest, manifest)

    del model, base_model, records
    torch.cuda.empty_cache()
    return manifest


def _read_feature_payload(path: Path) -> tuple[FrozenChunkCache, dict[str, Any]]:
    with torch.serialization.safe_globals([FrozenDocCacheEntry, FrozenChunkCache]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    cache = payload.get("cache")
    identity = payload.get("identity")
    if not isinstance(cache, FrozenChunkCache) or not isinstance(identity, dict):
        raise ValueError("Invalid Phase 27C frozen feature cache payload")
    if cache.pack_mode != PACK_MODE or not cache.need_pooled:
        raise ValueError("Phase 27C frozen cache must use fixed_1024 with pooled I_vec1 features")
    return cache, identity


def load_feature_cache(seed: int = DEFAULT_SEED) -> tuple[FrozenChunkCache, dict[str, Any]]:
    """Load the public Stage 1 feature cache after verifying its file and manifest hashes."""
    if seed in _FEATURE_CACHE_MEMORY:
        return _FEATURE_CACHE_MEMORY[seed]
    feature_cache, feature_manifest = _feature_paths(seed)
    if not feature_cache.is_file() or not feature_manifest.is_file():
        raise FileNotFoundError("Run prepare-cache before loading Stage 27C training features")
    manifest = read_json(feature_manifest)
    if manifest.get("cache_sha256") != file_sha256(feature_cache):
        raise ValueError("Stage 27C frozen feature cache SHA-256 mismatch")
    cache, identity = _read_feature_payload(feature_cache)
    if manifest.get("identity") != identity or manifest.get("row_count") != len(cache.entries):
        raise ValueError("Stage 27C frozen cache manifest does not match its payload")
    if identity.get("seed") != seed:
        raise ValueError("Stage 27C frozen cache seed differs from the requested seed")
    if (len(identity.get("ordered_rows", [])) != len(cache.entries)
            or identity.get("ordered_rows_sha256") != _json_sha256(identity["ordered_rows"])):
        raise ValueError("Stage 27C frozen cache row order does not match its identity hash")
    _FEATURE_CACHE_MEMORY[seed] = (cache, identity)
    return _FEATURE_CACHE_MEMORY[seed]


def cache_indices(source: str, row_ids: Iterable[str], *, seed: int = DEFAULT_SEED) -> list[int]:
    """Resolve IDs from the cache manifest without loading the feature tensors."""
    if source not in ("wiki", "nonwiki"):
        raise ValueError("source must be 'wiki' or 'nonwiki'")
    feature_cache, feature_manifest = _feature_paths(seed)
    if seed in _FEATURE_CACHE_MEMORY:
        identity = _FEATURE_CACHE_MEMORY[seed][1]
    else:
        if not feature_cache.is_file() or not feature_manifest.is_file():
            raise FileNotFoundError("Stage 27C frozen feature cache or manifest is missing")
        manifest = read_json(feature_manifest)
        if manifest.get("cache_path") != str(feature_cache.relative_to(ROOT)).replace("\\", "/"):
            raise ValueError("Stage 27C cache manifest points to an unexpected artifact path")
        identity = manifest.get("identity")
        if not isinstance(identity, dict):
            raise ValueError("Stage 27C frozen feature cache manifest has no identity")
        row_bindings = identity.get("ordered_rows")
        if (not isinstance(row_bindings, list)
                or identity.get("ordered_rows_sha256") != _json_sha256(row_bindings)):
            raise ValueError("Stage 27C frozen cache row-order manifest is invalid")
    if identity.get("seed") != seed:
        raise ValueError("Stage 27C frozen cache seed differs from the requested seed")
    bindings = identity["ordered_rows"]
    if (not isinstance(bindings, list)
            or any(not isinstance(binding, dict)
                   or binding.get("source") not in ("wiki", "nonwiki")
                   or not isinstance(binding.get("row_id"), str)
                   for binding in bindings)):
        raise ValueError("Stage 27C frozen cache manifest has invalid row bindings")
    positions: dict[str, int] = {}
    for index, binding in enumerate(bindings):
        if binding["source"] != source:
            continue
        if binding["row_id"] in positions:
            raise ValueError("Stage 27C frozen cache manifest contains duplicate source row IDs")
        positions[binding["row_id"]] = index
    requested = list(row_ids)
    if len(requested) != len(set(requested)) or any(row_id not in positions for row_id in requested):
        raise ValueError("Requested row IDs are duplicated or absent from the frozen cache")
    return [positions[row_id] for row_id in requested]


def _condition_indices(condition_id: str, records: list[Stage1Record]) -> list[int]:
    wiki_count = sum(record.source == "wiki" for record in records)
    nonwiki_count = len(records) - wiki_count
    if wiki_count != 38_080 or nonwiki_count != 38_400:
        raise ValueError("The combined frozen feature row order has unexpected source counts")
    if condition_id == "W1_S1_wiki":
        return list(range(wiki_count))
    if condition_id == "W1_S1_mix_3585":
        return list(range(wiki_count + nonwiki_count))
    if condition_id != "W1_S1_mix_1785":
        raise ValueError(f"Unknown Stage 27C Stage 1 condition {condition_id!r}")

    wiki_order = torch.randperm(
        wiki_count, generator=torch.Generator().manual_seed(MIX_SELECTION_SEED),
    )[:19_040].sort().values.tolist()
    nonwiki_order = torch.randperm(
        nonwiki_count, generator=torch.Generator().manual_seed(MIX_SELECTION_SEED + 1),
    )[:19_040].sort().values.tolist()
    return wiki_order + [wiki_count + index for index in nonwiki_order]


def _schedule(records: list[Stage1Record], condition_indices: list[int],
              seed: int = DEFAULT_SEED) -> tuple[list[list[int]], list[dict[str, Any]]]:
    groups = [records[index].group_id for index in condition_indices]
    sampler = SameArticleDisjointBatchSampler(
        groups,
        batch_size=TRAIN_BATCH_SIZE,
        seed=seed,
        drop_last=True,
    )
    if len(condition_indices) % TRAIN_BATCH_SIZE != 0:
        raise ValueError("Every Stage 27C Stage 1 dataset must divide evenly into batches of 64")
    batches: list[list[int]] = []
    evidence: list[dict[str, Any]] = []
    expected_steps = CONDITIONS[_condition_name_for_count(len(condition_indices))]["updates"] // TRAIN_EPOCHS
    for epoch in range(TRAIN_EPOCHS):
        sampler.set_epoch(epoch)
        stats = sampler.epoch_stats()
        if (stats.get("num_batches") != expected_steps
                or stats.get("total_samples") != len(condition_indices)
                or stats.get("unique_samples") != len(condition_indices)
                or stats.get("dropped_remainder") != 0
                or stats.get("same_article_collisions") != 0):
            raise RuntimeError(f"Stage 27C batch sampler contract failed in epoch {epoch}: {stats}")
        epoch_batches = [batch for batch in sampler]
        if len(epoch_batches) != expected_steps:
            raise RuntimeError("Stage 27C sampler produced an unexpected update count")
        digest = hashlib.sha256(repr(epoch_batches).encode("utf-8")).hexdigest()
        evidence.append({"epoch": epoch, **stats, "batch_order_sha256": digest})
        batches.extend(epoch_batches)
    if len(batches) != expected_steps * TRAIN_EPOCHS:
        raise RuntimeError("Stage 27C accumulated update count differs from the adopted schedule")
    return batches, evidence


def _condition_name_for_count(count: int) -> str:
    for name, spec in CONDITIONS.items():
        if sum(spec["sources"].values()) == count:
            return name
    raise ValueError(f"No Stage 27C candidate defines {count} rows")


def _learning_rate(step: int, total_steps: int) -> float:
    warmup_steps = max(1, round(0.05 * total_steps))
    current = min(step + 1, total_steps)
    if current <= warmup_steps:
        multiplier = current / warmup_steps
    else:
        progress = (current - warmup_steps) / max(total_steps - warmup_steps, 1)
        multiplier = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return LEARNING_RATE * multiplier


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _wrapper_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    if model.wrapper is None:
        raise RuntimeError("The adopted Stage 27C model has no W_long wrapper")
    return {name: value.detach().to(device="cpu").clone()
            for name, value in model.wrapper.state_dict().items()}


def _training_identity(condition_id: str, seed: int, records: list[Stage1Record], indices: list[int],
                       batches: list[list[int]], evidence: list[dict[str, Any]],
                       feature_identity: dict[str, Any], feature_sha256: str,
                       teacher_hashes: dict[str, str], base_provenance: dict[str, Any]) -> dict[str, Any]:
    config = asdict(preset_phase20_config("W_L3_I1", pack_mode=PACK_MODE))
    selected_rows = [
        {"source": records[index].source, "row_id": records[index].row_id,
         "group_id": records[index].group_id}
        for index in indices
    ]
    return {
        "schema_version": 1,
        "condition_id": condition_id,
        "seed": seed,
        "base": base_provenance,
        "model_config": config,
        "feature_cache_sha256": feature_sha256,
        "feature_cache_identity_sha256": _json_sha256(feature_identity),
        "teacher_cache_sha256": teacher_hashes,
        "sources": _source_hashes(),
        "selected_rows": selected_rows,
        "selected_rows_sha256": _json_sha256(selected_rows),
        "batch_size": TRAIN_BATCH_SIZE,
        "epochs": TRAIN_EPOCHS,
        "updates": len(batches),
        "batch_order_sha256": hashlib.sha256(repr(batches).encode("utf-8")).hexdigest(),
        "sampler_seed": seed,
        "sampler_evidence": evidence,
        "selection_seed": MIX_SELECTION_SEED if condition_id == "W1_S1_mix_1785" else None,
        "selection_rule": "torch.randperm per source, select 19,040 each, sort source indices" if condition_id == "W1_S1_mix_1785" else None,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_fraction": 0.05,
        "cosine_floor_ratio": 0.1,
        "gradient_clip_norm": GRAD_CLIP_NORM,
        "loss": {"name": "phase20_full_L1", **L1_SETTINGS},
        "train_dtype": "cuda_bfloat16",
        "code_sha256": code_hashes(),
        "plan_sha256": PLAN_SHA256,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "test_unlocked": False,
    }


def _model_for_training(seed: int = DEFAULT_SEED) -> tuple[torch.nn.Module, dict[str, Any]]:
    base, provenance = _load_base(seed)
    model = build_phase27_long_encoder(base_encoder=base.encoder)
    del base
    if model.wrapper is None:
        raise RuntimeError("W_L3_I1 did not construct the trainable wrapper")
    model.freeze_encoder(True)
    model.to("cuda").eval()
    model.wrapper.train()
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if total_params != 24_947_201 or trainable_params != 9_644_033:
        raise ValueError("Stage 27C model parameter counts differ from W_L3_I1/I_vec1 contract")
    assert_strictly_table_free(model)
    return model, provenance


def _save_resume(path: Path, identity: dict[str, Any], model: torch.nn.Module,
                 optimizer: torch.optim.Optimizer, step: int, losses: list[float],
                 grad_norms: list[float], elapsed: float) -> None:
    payload = {
        "identity": identity,
        "step": step,
        "wrapper": _wrapper_state(model),
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "losses": losses,
        "gradient_norms": grad_norms,
        "elapsed_seconds": elapsed,
    }
    _atomic_torch_save(path, payload)


def _restore_resume(payload: dict[str, Any], identity: dict[str, Any], model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer) -> tuple[int, list[float], list[float], float]:
    if payload.get("identity") != identity:
        raise ValueError("Stage 27C resume identity differs from the frozen recipe or inputs")
    saved = payload.get("wrapper", {})
    if model.wrapper is None or model.wrapper.state_dict().keys() != saved.keys():
        raise ValueError("Stage 27C resume wrapper tensor names changed")
    model.wrapper.load_state_dict(saved, strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    random.setstate(payload["python_rng"])
    torch.set_rng_state(payload["torch_rng"].cpu())
    torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return (int(payload["step"]), list(payload["losses"]),
            list(payload["gradient_norms"]), float(payload["elapsed_seconds"]))


def fit(condition_id: str, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    if condition_id not in CONDITIONS:
        raise ValueError(f"Unknown Stage 27C Stage 1 condition {condition_id!r}")
    if seed not in P26_BASES:
        raise ValueError(f"Unsupported Phase 27C seed {seed}; expected {SUPPORTED_SEEDS}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 27C Stage 1 training requires a BF16-capable CUDA device")

    cache, feature_identity = load_feature_cache(seed)
    records = load_stage1_records(load_targets=True)
    if len(cache.entries) != len(records):
        raise ValueError("Frozen feature cache and training records have different lengths")
    indices = _condition_indices(condition_id, records)
    expected_sources = CONDITIONS[condition_id]["sources"]
    source_counts = {source: sum(records[index].source == source for index in indices)
                     for source in ("wiki", "nonwiki")}
    if {key: value for key, value in source_counts.items() if value} != expected_sources:
        raise ValueError(f"Stage 27C source counts differ from the adopted condition: {source_counts}")
    batches, sampler_evidence = _schedule(records, indices, seed)

    base_model, base_provenance = _load_base(seed)
    del base_model
    feature_cache, _ = _feature_paths(seed)
    feature_sha = file_sha256(feature_cache)
    teacher_hashes = {
        source: file_sha256(TEACHER_CACHE / f"train_{source}_main.pt")
        for source in ("wiki", "nonwiki")
    }
    identity = _training_identity(
        condition_id, seed, records, indices, batches, sampler_evidence,
        feature_identity, feature_sha, teacher_hashes, base_provenance,
    )

    checkpoint = CHECKPOINTS / f"seed{seed}_{condition_id}.pt"
    resume_path = CHECKPOINTS / f"seed{seed}_{condition_id}.resume.pt"
    receipt_name = f"{condition_id}.json" if seed == DEFAULT_SEED else f"seed{seed}_{condition_id}.json"
    receipt_path = TRAINING_RECEIPTS / receipt_name
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if (receipt.get("identity") != identity
                or not checkpoint.is_file()
                or receipt.get("checkpoint_sha256") != file_sha256(checkpoint)):
            raise ValueError(f"Completed Stage 27C receipt provenance mismatch: {receipt_path}")
        return receipt

    set_seed(seed)
    model, _ = _model_for_training(seed)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("identity") != identity or not isinstance(saved.get("train_meta"), dict):
            raise ValueError("Unreceipted Stage 27C final checkpoint has unexpected identity")
        result = {"identity": identity, **saved["train_meta"],
                  "checkpoint_sha256": file_sha256(checkpoint), "test_unlocked": False}
        write_json(receipt_path, result)
        return result

    losses: list[float] = []
    grad_norms: list[float] = []
    start_step = 0
    elapsed_before = 0.0
    started = time.perf_counter()
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        start_step, losses, grad_norms, elapsed_before = _restore_resume(
            saved, identity, model, optimizer,
        )
        if start_step <= 0 or start_step > len(batches) or len(losses) != start_step:
            raise ValueError("Stage 27C resume cursor and statistics are inconsistent")

    main_cache_indices = indices
    selected_teacher = [records[index].teacher for index in main_cache_indices]
    if any(target is None for target in selected_teacher):
        raise ValueError("Training records are missing verified teacher targets")
    teacher = torch.stack(selected_teacher)  # type: ignore[arg-type]
    groups = [records[index].group_id for index in main_cache_indices]
    torch.cuda.reset_peak_memory_stats()
    print(f"start {condition_id}: {len(indices):,} rows, {len(batches):,} updates", flush=True)

    warmup_steps = max(1, round(0.05 * len(batches)))
    for step in range(start_step, len(batches)):
        current = min(step + 1, len(batches))
        if current <= warmup_steps:
            lr_ratio = current / warmup_steps
        else:
            progress = (current - warmup_steps) / max(len(batches) - warmup_steps, 1)
            lr_ratio = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = LEARNING_RATE * lr_ratio
        optimizer.zero_grad(set_to_none=True)
        local_indices = batches[step]
        feature_indices = [indices[index] for index in local_indices]
        selected = torch.tensor(local_indices, dtype=torch.long)
        teacher_batch = teacher.index_select(0, selected).to(device="cuda", dtype=torch.float32)
        article_ids = [groups[index] for index in local_indices]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            student = forward_from_frozen_cache(model, cache, feature_indices, torch.device("cuda"))
            loss, stats = compute_phase20_l1_loss(student, teacher_batch, article_ids)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite Stage 27C loss at update {step + 1}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            max_norm=GRAD_CLIP_NORM,
            error_if_nonfinite=True,
        )
        optimizer.step()
        losses.append(float(loss.detach()))
        grad_norms.append(float(grad_norm.detach()))
        completed = step + 1
        if completed % CHECKPOINT_INTERVAL == 0 or completed == len(batches):
            _save_resume(
                resume_path, identity, model, optimizer, completed,
                losses, grad_norms, elapsed_before + time.perf_counter() - started,
            )
        if completed == 1 or completed % 64 == 0 or completed == len(batches):
            average = sum(losses[-64:]) / len(losses[-64:])
            print(f"{condition_id} {completed}/{len(batches)} loss={average:.4f} "
                  f"elapsed={time.perf_counter() - started:.1f}s", flush=True)

    train_meta = {
        "epochs": TRAIN_EPOCHS,
        "batch_size": TRAIN_BATCH_SIZE,
        "updates": len(batches),
        "presented_pairs": len(batches) * TRAIN_BATCH_SIZE,
        "warmup_steps": warmup_steps,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRAD_CLIP_NORM,
        "trainable_params": sum(parameter.numel() for parameter in model.parameters()
                                 if parameter.requires_grad),
        "total_params": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": elapsed_before + time.perf_counter() - started,
        "mean_loss_first64": sum(losses[:64]) / min(len(losses), 64),
        "mean_loss_last64": sum(losses[-64:]) / min(len(losses), 64),
        "minimum_gradient_norm": min(grad_norms),
        "maximum_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "sampler_evidence": sampler_evidence,
    }
    final_payload = {
        "schema_version": 1,
        "identity": identity,
        "wrapper": _wrapper_state(model),
        "train_meta": train_meta,
    }
    _atomic_torch_save(checkpoint, final_payload)
    result = {"identity": identity, **train_meta,
              "checkpoint_sha256": file_sha256(checkpoint), "test_unlocked": False}
    write_json(receipt_path, result)
    print(f"end {condition_id}: {train_meta}", flush=True)
    return result


def load_candidate(checkpoint: str | Path, device: str | torch.device = "cuda") -> torch.nn.Module:
    """Rebuild the checkpoint's seed-matched P26 base and load its Stage 1 wrapper."""
    path = Path(checkpoint).resolve(strict=True)
    try:
        path.relative_to(CHECKPOINTS.resolve())
    except ValueError as exc:
        raise ValueError("Stage 27C candidate must be in the Stage 1 checkpoint directory") from exc
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1 or not isinstance(payload.get("wrapper"), dict):
        raise ValueError("Stage 27C candidate checkpoint has an unexpected payload schema")
    identity = payload.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("Stage 27C candidate checkpoint has no valid identity")
    condition_id = identity.get("condition_id")
    seed = identity.get("seed")
    if (condition_id not in CONDITIONS or seed not in P26_BASES
            or identity.get("plan_sha256") != PLAN_SHA256
            or identity.get("updates") != CONDITIONS[condition_id]["updates"]):
        raise ValueError("Stage 27C candidate has an unexpected condition or seed")
    base, provenance = _load_base(seed)
    if identity.get("base") != provenance:
        raise ValueError(f"Stage 27C candidate base provenance differs from P26_Uniform seed{seed}")
    model = build_phase27_long_encoder(base_encoder=base.encoder)
    model.freeze_encoder(True)
    model.eval()
    if model.wrapper is None or identity.get("model_config") != asdict(model.config):
        raise ValueError("Stage 27C candidate model config differs from W_L3_I1/I_vec1")
    model.wrapper.load_state_dict(payload["wrapper"], strict=True)
    assert_strictly_table_free(model)
    model.to(device).eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare-cache", "train"))
    parser.add_argument("--condition", choices=tuple(CONDITIONS))
    parser.add_argument("--seed", type=int, choices=SUPPORTED_SEEDS, default=DEFAULT_SEED)
    args = parser.parse_args()
    torch.set_num_threads(6)
    if args.action == "prepare-cache":
        if args.condition is not None:
            parser.error("prepare-cache does not accept --condition")
        print(json.dumps(prepare_feature_cache(args.seed), ensure_ascii=False, indent=2))
    else:
        if args.condition is None:
            parser.error("train requires --condition")
        print(json.dumps(fit(args.condition, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
