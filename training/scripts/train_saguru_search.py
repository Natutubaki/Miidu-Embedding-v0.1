"""Train and select the preregistered Phase 27B short LoRA candidates.

This script reads the audited Phase 24 Wiki pairs, Phase 27 non-Wiki pairs,
and the public Stage 27A G1 receipt. It does not open any sealed or confirm
evaluation inputs. Development evaluation is produced separately.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments"
PHASE = EXPERIMENTS / "phase27"
RESULTS = PHASE / "results" / "stage27b"
TRAIN = PHASE / "data" / "train"
P24_RESULTS = EXPERIMENTS / "phase24" / "results" / "track_s"
P24_PAIRS = P24_RESULTS / "train_p24_short_q2d.jsonl"
P24_AUDIT = P24_RESULTS / "dataset_audit_phase24_track_s.json"
P27_PAIRS = TRAIN / "train_p27_nonwiki_short_q2d.jsonl"
P27_SUMMARY = PHASE / "results" / "stage27a1" / "train_prep_summary.json"
G1_RECEIPT = PHASE / "results" / "stage27a1" / "dataset_audit_phase27.json"
TEACHER_CACHE = RESULTS / "teacher_cache"
CHECKPOINTS = RESULTS / "checkpoints"
TRAINING_RECEIPTS = RESULTS / "training"
EVALUATIONS = RESULTS / "evaluations"

P26_BASE_RELATIVE = "experiments/phase26/results/stage26c/checkpoints/Uniform_70320.pt"
P26_BASE_SHA256 = "b1813b24dc45d82850d0e09a289868c86fa16aed2bcbadefa179b48a286aa575"
PLAN_SHA256 = "ff2ec8ff10170d1ea2502d968617c10229d7732f483d185633d632e28059b888"

POOL_SEED = 2702
POOL_SHUFFLE_SEEDS = {"S2_mix50": 2703, "S3_mix80": 2704}
BATCH_SIZE = 64
BYTE_BUDGET = 16_384
BASE_UPDATES = 311
DOUBLE_UPDATES = 622
LEARNING_RATE = 1e-3
TEMPERATURE = 0.05
FLOOR_RATIO = 0.2
SEED = 11

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

import torch
from torch.nn import functional as F

from phase19.src.hierarchical_encoder import (
    Phase19TextEncoder,
    assert_strictly_table_free,
    preset_model_config,
)
from phase20.src.lock_ledger import file_sha256
from phase20.src.train_p20 import set_seed
from phase22.data import write_json
from phase24.train_track_s import Trial, update
from phase27.src.models import build_trainable_short_encoder


@dataclass(frozen=True)
class Condition:
    condition_id: str
    pool_id: str | None
    prefix_id: str
    rank: int
    temperature: float
    updates: int


CONDITIONS: dict[str, Condition] = {
    "S1_wiki100": Condition("S1_wiki100", "S1_wiki100", "prompt", 16, 0.05, 311),
    "S2_mix50": Condition("S2_mix50", "S2_mix50", "prompt", 16, 0.05, 311),
    "S3_mix80": Condition("S3_mix80", "S3_mix80", "prompt", 16, 0.05, 311),
    "S4_nonwiki100": Condition("S4_nonwiki100", "S4_nonwiki100", "prompt", 16, 0.05, 311),
    "S5_best_noprompt": Condition("S5_best_noprompt", None, "noprompt", 16, 0.05, 311),
    "S6_best_tau003": Condition("S6_best_tau003", None, "prompt", 16, 0.03, 311),
    "S7_best_r8": Condition("S7_best_r8", None, "prompt", 8, 0.05, 311),
    "S8_best_2ep": Condition("S8_best_2ep", None, "prompt", 16, 0.05, 622),
}
CORE_CONDITIONS = tuple(CONDITIONS)[:4]
BRANCH_CONDITIONS = tuple(CONDITIONS)[4:]
TIE_PRIORITY_CORE = {name: index for index, name in enumerate(CORE_CONDITIONS)}
EXPECTED_TOTAL_PARAMS = {16: 26_385_921, 8: 25_666_561}
EXPECTED_LORA_PARAMS = {16: 1_438_720, 8: 719_360}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def json_digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _audited_source_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Load and bind only the two train inputs needed by Track S."""
    wiki_audit = read_json(P24_AUDIT)
    if (
        wiki_audit.get("test_unlocked") is not False
        or wiki_audit.get("external_data_admitted") is not False
        or wiki_audit.get("rows") != 19_912
        or file_sha256(P24_PAIRS) != wiki_audit.get("output_sha256")
    ):
        raise ValueError("Phase 24 Wiki pairs do not match their locked audit")

    g1 = read_json(G1_RECEIPT)
    if g1.get("gate") != "G1-27" or g1.get("passed") is not True:
        raise ValueError("Stage 27B requires the passed Gate G1-27 receipt")
    if g1.get("test_unlocked") is not False:
        raise ValueError("Gate G1-27 receipt does not preserve the locked evaluation state")
    if g1.get("counts", {}).get("train_p27_nonwiki_short_q2d", {}).get("count") != 20_000:
        raise ValueError("Gate G1-27 does not establish the required 20,000-row non-Wiki pool")

    prep = read_json(P27_SUMMARY)
    nonwiki_summary = prep.get("outputs", {}).get("train_p27_nonwiki_short_q2d", {})
    if (
        prep.get("status") != "passed"
        or nonwiki_summary.get("rows") != 20_000
        or file_sha256(P27_PAIRS) != nonwiki_summary.get("sha256")
    ):
        raise ValueError("Phase 27 non-Wiki pairs do not match the Stage 27A preparation audit")

    wiki_rows, nonwiki_rows = read_rows(P24_PAIRS), read_rows(P27_PAIRS)
    if len(wiki_rows) != 19_912 or len(nonwiki_rows) != 20_000:
        raise ValueError("The short-pair files have unexpected row counts")

    for label, rows in (("Wiki", wiki_rows), ("non-Wiki", nonwiki_rows)):
        pair_ids = [row.get("pair_id") for row in rows]
        if any(not isinstance(pair_id, str) or not pair_id for pair_id in pair_ids):
            raise ValueError(f"{label} pair rows contain a missing pair_id")
        if len(set(pair_ids)) != len(pair_ids):
            raise ValueError(f"{label} pair rows contain duplicate pair_id values")
        if any(not isinstance(row.get("query"), str) or not isinstance(row.get("doc"), str)
               for row in rows):
            raise ValueError(f"{label} pair rows do not expose query/doc text")

    source_hashes = {
        "wiki_pairs_sha256": file_sha256(P24_PAIRS),
        "wiki_audit_sha256": file_sha256(P24_AUDIT),
        "nonwiki_pairs_sha256": file_sha256(P27_PAIRS),
        "nonwiki_preparation_sha256": file_sha256(P27_SUMMARY),
        "g1_receipt_sha256": file_sha256(G1_RECEIPT),
    }
    return wiki_rows, nonwiki_rows, source_hashes


def _sample(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    if count > len(rows):
        raise ValueError(f"Cannot draw {count} rows from a pool of {len(rows)}")
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed)).tolist()
    return [rows[index] for index in order[:count]]


@lru_cache(maxsize=4)
def pool_rows(pool_id: str) -> list[dict[str, Any]]:
    """Return one fixed ordered training pool, shared by training and teacher caching."""
    if pool_id not in {"S1_wiki100", "S2_mix50", "S3_mix80", "S4_nonwiki100"}:
        raise ValueError(f"Unknown Phase 27B pool {pool_id!r}")
    wiki, nonwiki, _ = _audited_source_rows()

    if pool_id == "S1_wiki100":
        selected = wiki
    elif pool_id == "S4_nonwiki100":
        selected = nonwiki
    elif pool_id == "S2_mix50":
        selected = [*_sample(wiki, 10_000, POOL_SEED), *_sample(nonwiki, 10_000, POOL_SEED)]
        order = torch.randperm(len(selected), generator=torch.Generator().manual_seed(
            POOL_SHUFFLE_SEEDS[pool_id])).tolist()
        selected = [selected[index] for index in order]
    else:
        selected = [*_sample(wiki, 4_000, POOL_SEED), *_sample(nonwiki, 16_000, POOL_SEED)]
        order = torch.randperm(len(selected), generator=torch.Generator().manual_seed(
            POOL_SHUFFLE_SEEDS[pool_id])).tolist()
        selected = [selected[index] for index in order]

    result = [{"pair_id": row["pair_id"], "query": row["query"], "doc": row["doc"]}
              for row in selected]
    expected = {"S1_wiki100": 19_912, "S2_mix50": 20_000,
                "S3_mix80": 20_000, "S4_nonwiki100": 20_000}[pool_id]
    if len(result) != expected or len({row["pair_id"] for row in result}) != expected:
        raise ValueError(f"Unexpected ordered pool inventory for {pool_id}")
    return result


def pool_identity(pool_id: str, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Bind the cache and trainer to the exact selected pair sequence."""
    selected = pool_rows(pool_id) if rows is None else rows
    _, _, source_hashes = _audited_source_rows()
    pair_ids = [row["pair_id"] for row in selected]
    return {
        "pool_id": pool_id,
        "row_count": len(selected),
        "pair_ids": pair_ids,
        "pair_ids_sha256": json_digest(pair_ids),
        "source_sha256": source_hashes,
    }


def schedule(count: int, updates: int, seed: int = SEED) -> list[list[int]]:
    """Build the fixed 311-step schedule, or two independent passes for S8."""
    if updates not in (BASE_UPDATES, DOUBLE_UPDATES):
        raise ValueError(f"Unsupported Stage 27B update count {updates}")
    steps_per_epoch = BASE_UPDATES
    epochs = updates // steps_per_epoch
    batches: list[list[int]] = []
    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(count, generator=generator).tolist()
        required = steps_per_epoch * BATCH_SIZE
        if len(order) < required:
            raise ValueError("The candidate pool is smaller than the fixed epoch presentation count")
        batches.extend(order[start : start + BATCH_SIZE]
                       for start in range(0, required, BATCH_SIZE))
    if len(batches) != updates or sum(map(len, batches)) != updates * BATCH_SIZE:
        raise RuntimeError("The fixed update and presentation schedule is inconsistent")
    return batches


def _load_base(seed: int = SEED) -> tuple[Phase19TextEncoder, dict[str, Any]]:
    if seed != SEED:
        raise ValueError("Stage 27B exploration is fixed to seed 11")
    checkpoint_path = (ROOT / P26_BASE_RELATIVE).resolve(strict=True)
    if checkpoint_path != ROOT / P26_BASE_RELATIVE:
        raise ValueError("The P26_Uniform base path resolves outside its fixed location")
    digest = file_sha256(checkpoint_path)
    if digest != P26_BASE_SHA256:
        raise ValueError("P26_Uniform seed11 checkpoint SHA-256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint.get("condition") != "Uniform"
            or checkpoint.get("training", {}).get("updates") != 70_320
            or checkpoint.get("seed", seed) != seed):
        raise ValueError("Unexpected P26_Uniform seed11 checkpoint metadata")
    model = Phase19TextEncoder(preset_model_config("Direct_Large")).eval()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    assert_strictly_table_free(model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 15_303_168:
        raise ValueError(f"Unexpected P26_Uniform parameter count: {parameter_count}")
    provenance = {
        "model_alias": "P26_Uniform",
        "seed": seed,
        "path": P26_BASE_RELATIVE,
        "checkpoint_sha256": digest,
        "parameter_count": parameter_count,
        "adoption_mode": "pi_waiver",
    }
    return model, provenance


def new_model(rank: int, device: str | torch.device = "cuda") -> tuple[torch.nn.Module, dict[str, Any]]:
    base, provenance = _load_base()
    model = build_trainable_short_encoder(rank, base_encoder=base.encoder)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    expected_lora = EXPECTED_LORA_PARAMS[rank]
    if trainable_params != expected_lora or total_params != provenance["parameter_count"] + expected_lora:
        raise ValueError(f"Rank {rank} short encoder parameter count differs from the Phase 27 contract")
    model.to(device)
    assert_strictly_table_free(model)
    return model, provenance


def load_candidate(checkpoint: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Rebuild a seed 11 candidate from its verified trainable-only checkpoint."""
    path = Path(checkpoint).resolve(strict=True)
    try:
        path.relative_to(CHECKPOINTS.resolve())
    except ValueError as exc:
        raise ValueError("Candidate checkpoint must be under the Stage 27B checkpoints directory") from exc
    payload = torch.load(path, map_location="cpu", weights_only=True)
    identity, saved = payload.get("identity"), payload.get("trainable")
    if not isinstance(identity, dict) or not isinstance(saved, dict):
        raise ValueError("Candidate checkpoint has no identity or trainable state")
    condition_id = identity.get("condition_id")
    if condition_id not in CONDITIONS or identity.get("seed") != SEED:
        raise ValueError("Candidate checkpoint has an unexpected condition or seed")
    condition = CONDITIONS[condition_id]
    expected_pool_id = _condition_pool(condition)
    if (identity.get("condition") != condition_id
            or identity.get("pool_id") != expected_pool_id
            or identity.get("prefix_id") != condition.prefix_id
            or identity.get("updates") != condition.updates
            or identity.get("trial", {}).get("rank") != condition.rank
            or identity.get("trial", {}).get("temperature") != condition.temperature
            or identity.get("code_sha256") != code_hashes()
            or identity.get("plan_sha256") != PLAN_SHA256):
        raise ValueError("Candidate checkpoint identity differs from the frozen Stage 27B recipe")
    if identity.get("base", {}).get("checkpoint_sha256") != P26_BASE_SHA256:
        raise ValueError("Candidate checkpoint does not bind to the adopted seed 11 base")
    model, provenance = new_model(condition.rank, "cpu")
    if identity.get("base") != provenance:
        raise ValueError("Candidate base provenance differs from the verified seed 11 checkpoint")
    trainable = {name: parameter for name, parameter in model.named_parameters()
                 if parameter.requires_grad}
    if trainable.keys() != saved.keys():
        raise ValueError("Candidate trainable tensor names differ from the configured LoRA model")
    for name, parameter in trainable.items():
        if not isinstance(saved[name], torch.Tensor) or saved[name].shape != parameter.shape:
            raise ValueError(f"Candidate trainable tensor shape mismatch: {name}")
    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(saved[name])
    assert_strictly_table_free(model)
    model.to(device).eval()
    return model


def _load_teacher(pool_id: str, prefix_id: str, ordered_rows: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], Path]:
    if prefix_id not in ("prompt", "noprompt"):
        raise ValueError(f"Unknown teacher prefix ID {prefix_id!r}")
    path = TEACHER_CACHE / f"{pool_id}_{prefix_id}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing audited Stage 27B teacher cache: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    identity = payload.get("identity", {})
    expected_pool = pool_identity(pool_id, ordered_rows)
    for key in ("pool_id", "pair_ids", "pair_ids_sha256", "source_sha256"):
        if identity.get(key) != expected_pool[key]:
            raise ValueError(f"Teacher cache {key} does not match the fixed {pool_id} pool")
    if identity.get("prefix_id") != prefix_id:
        raise ValueError("Teacher cache prefix ID differs from the selected training condition")
    vectors = payload.get("vectors")
    if not isinstance(vectors, dict) or set(vectors) != {"query", "doc"}:
        raise ValueError("Teacher cache must contain query and doc tensors")
    for role, target in vectors.items():
        if (not isinstance(target, torch.Tensor)
                or target.shape != (len(ordered_rows), 768)
                or not torch.isfinite(target).all()
                or not torch.allclose(target.float().norm(dim=1), torch.ones(len(ordered_rows)), atol=1e-3)):
            raise ValueError(f"Invalid teacher target vectors for {pool_id}/{prefix_id}/{role}")
    return vectors, path


def code_hashes() -> dict[str, str]:
    paths = (
        PHASE / "Plan.md",
        PHASE / "src" / "models.py",
        PHASE / "scripts" / "train_stage27b.py",
        EXPERIMENTS / "phase24" / "models_track_s.py",
        EXPERIMENTS / "phase24" / "train_track_s.py",
        EXPERIMENTS / "phase25" / "models.py",
        EXPERIMENTS / "phase20" / "src" / "train_p20.py",
        EXPERIMENTS / "phase20" / "src" / "long_wrapper_encoder.py",
        EXPERIMENTS / "phase19" / "src" / "hierarchical_encoder.py",
    )
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def _condition_pool(condition: Condition) -> str:
    if condition.pool_id is not None:
        return condition.pool_id
    selection_path = RESULTS / "stage27b_core_selection.json"
    selection = read_json(selection_path)
    if selection.get("status") != "passed" or selection.get("winner") not in CORE_CONDITIONS:
        raise RuntimeError("Stage 27B core selection has no eligible S1–S4 winner")
    return str(selection["pool_id"])


def _schedule_sha256(batches: list[list[int]]) -> str:
    return hashlib.sha256(repr(batches).encode("utf-8")).hexdigest()


def _learning_rate(step: int, total_steps: int) -> float:
    warmup_steps = math.ceil(0.05 * total_steps)
    if step < warmup_steps:
        return LEARNING_RATE * (step + 1) / warmup_steps
    decay_steps = max(total_steps - warmup_steps - 1, 1)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    multiplier = FLOOR_RATIO + (1.0 - FLOOR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return LEARNING_RATE * multiplier


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().to(device="cpu").clone()
            for name, parameter in model.named_parameters() if parameter.requires_grad}


def _resume_payload(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    identity: dict[str, Any], step: int, losses: list[float], norms: list[float],
                    started_at: float) -> dict[str, Any]:
    return {
        "identity": identity,
        "step": step,
        "trainable": _trainable_state(model),
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "losses": losses,
        "gradient_norms": norms,
        "elapsed_seconds": time.perf_counter() - started_at,
    }


def _restore_resume(payload: dict[str, Any], model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer, identity: dict[str, Any]) -> tuple[int, list[float], list[float], float]:
    if payload.get("identity") != identity:
        raise ValueError("Training resume identity differs from the frozen inputs or code")
    trainable = {name: parameter for name, parameter in model.named_parameters()
                 if parameter.requires_grad}
    saved = payload.get("trainable", {})
    if trainable.keys() != saved.keys():
        raise ValueError("Resume trainable tensor names differ from the configured model")
    with torch.no_grad():
        for name, parameter in trainable.items():
            if saved[name].shape != parameter.shape:
                raise ValueError(f"Resume tensor shape mismatch for {name}")
            parameter.copy_(saved[name].to(parameter.device))
    optimizer.load_state_dict(payload["optimizer"])
    random.setstate(payload["python_rng"])
    torch.set_rng_state(payload["torch_rng"].cpu())
    torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return (int(payload["step"]), list(payload["losses"]),
            list(payload["gradient_norms"]), float(payload["elapsed_seconds"]))


def fit(condition_id: str) -> dict[str, Any]:
    condition = CONDITIONS[condition_id]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 27B requires a BF16-capable CUDA device")
    set_seed(SEED)
    pool_id = _condition_pool(condition)
    ordered_rows = pool_rows(pool_id)
    pairs = [[row[role].encode("utf-8") for row in ordered_rows] for role in ("query", "doc")]
    pair_binding = pool_identity(pool_id, ordered_rows)
    teacher, teacher_path = _load_teacher(pool_id, condition.prefix_id, ordered_rows)
    batches = schedule(len(ordered_rows), condition.updates)

    model, base_provenance = new_model(condition.rank)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not params:
        raise RuntimeError("The configured short model exposes no trainable parameters")
    trial = Trial(condition_id, "lora", condition.prefix_id, condition.rank,
                  condition.temperature, LEARNING_RATE)
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, fused=True)
    identity = {
        "schema_version": 1,
        "condition": condition_id,
        "condition_id": condition_id,
        "seed": SEED,
        "pool_id": pool_id,
        "pool": pair_binding,
        "prefix_id": condition.prefix_id,
        "teacher_cache_sha256": file_sha256(teacher_path),
        "base": base_provenance,
        "trial": asdict(trial),
        "updates": condition.updates,
        "batch_size": BATCH_SIZE,
        "microbatch_byte_budget": BYTE_BUDGET,
        "batch_order_sha256": _schedule_sha256(batches),
        "warmup_fraction": 0.05,
        "floor_learning_rate_ratio": FLOOR_RATIO,
        "code_sha256": code_hashes(),
        "plan_sha256": PLAN_SHA256,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }

    checkpoint = CHECKPOINTS / f"seed{SEED}_{condition_id}.pt"
    result_path = TRAINING_RECEIPTS / f"{condition_id}.json"
    resume_path = CHECKPOINTS / f"seed{SEED}_{condition_id}.resume.pt"
    if result_path.exists():
        result = read_json(result_path)
        if (result.get("identity") != identity
                or not checkpoint.is_file()
                or file_sha256(checkpoint) != result.get("checkpoint_sha256")):
            raise ValueError(f"Completed training receipt provenance mismatch: {result_path}")
        print(f"verified completed condition {condition_id}", flush=True)
        return result

    start_step = 0
    losses: list[float] = []
    norms: list[float] = []
    elapsed_before = 0.0
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload.get("identity") != identity or not isinstance(payload.get("training_receipt"), dict):
            raise ValueError(f"Unreceipted checkpoint has unexpected provenance: {checkpoint}")
        receipt = payload["training_receipt"]
        result = {"identity": identity, **receipt, "checkpoint_sha256": file_sha256(checkpoint),
                  "test_unlocked": False}
        write_json(result_path, result)
        print(f"recovered completed training receipt for {condition_id}", flush=True)
        return result

    started_at = time.perf_counter()
    if resume_path.exists():
        payload = torch.load(resume_path, map_location="cpu", weights_only=True)
        start_step, losses, norms, elapsed_before = _restore_resume(payload, model, optimizer, identity)
        started_at = time.perf_counter() - elapsed_before
        if not 0 < start_step < condition.updates or len(losses) != start_step or len(norms) != start_step:
            raise ValueError("Resume cursor and accumulated training statistics are inconsistent")

    print(f"start {condition_id}: pool={pool_id} rows={len(ordered_rows):,} "
          f"updates={condition.updates} rank={condition.rank}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, condition.updates):
        optimizer.param_groups[0]["lr"] = _learning_rate(step, condition.updates)
        indices = batches[step]
        raw = [[strings[index] for index in indices] for strings in pairs]
        target = tuple(F.normalize(
            teacher[role][indices].to(device="cuda", dtype=torch.float32), dim=-1,
        ) for role in ("query", "doc"))
        loss, grad_norm = update(model, trial, optimizer, raw, target)
        losses.append(loss)
        norms.append(grad_norm)

        completed = step + 1
        if completed % 64 == 0 or completed == condition.updates:
            _atomic_torch_save(resume_path, _resume_payload(
                model, optimizer, identity, completed, losses, norms, started_at,
            ))
        if completed == 1 or completed % 32 == 0 or completed == condition.updates:
            window = losses[-32:]
            print(f"{condition_id} {completed}/{condition.updates} "
                  f"loss={sum(window) / len(window):.4f} "
                  f"elapsed={time.perf_counter() - started_at:.1f}s", flush=True)

    runtime = time.perf_counter() - started_at
    training_receipt = {
        "trainable_params": sum(parameter.numel() for parameter in params),
        "total_params": sum(parameter.numel() for parameter in model.parameters()),
        "seconds": runtime,
        "mean_loss_first32": sum(losses[:32]) / min(len(losses), 32),
        "mean_loss_last32": sum(losses[-32:]) / min(len(losses), 32),
        "minimum_gradient_norm": min(norms),
        "maximum_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    _atomic_torch_save(checkpoint, {
        "identity": identity,
        "trainable": _trainable_state(model),
        "training_receipt": training_receipt,
    })
    result = {"identity": identity, **training_receipt,
              "checkpoint_sha256": file_sha256(checkpoint), "test_unlocked": False}
    write_json(result_path, result)
    print(f"end {condition_id}: {training_receipt}", flush=True)
    return result


def _candidate_receipt(condition_id: str) -> dict[str, Any]:
    path = EVALUATIONS / f"{condition_id}.json"
    receipt = read_json(path)
    if receipt.get("condition_id") != condition_id:
        raise ValueError(f"Evaluation receipt condition mismatch: {path}")
    expected_checkpoint = CHECKPOINTS / f"seed{SEED}_{condition_id}.pt"
    checkpoint_meta = receipt.get("checkpoint", {})
    if (Path(checkpoint_meta.get("path", "")).name != expected_checkpoint.name
            or checkpoint_meta.get("seed") != SEED
            or checkpoint_meta.get("sha256") != file_sha256(expected_checkpoint)):
        raise ValueError(f"Evaluation receipt does not bind to the trained checkpoint: {path}")
    return receipt


def _metrics(receipt: dict[str, Any]) -> tuple[bool, float | None, list[str]]:
    failures: list[str] = []
    datasets = receipt.get("datasets", {})
    p26 = datasets.get("p26_dev_ret", {})
    p19 = datasets.get("val_p19_ret", {})
    deltas = receipt.get("baseline_deltas", {})
    p26_delta = deltas.get("p26_dev_ret", {})
    p19_delta = deltas.get("val_p19_ret", {})
    sym = receipt.get("sym", {})
    speed = receipt.get("speed", {})

    if p26.get("count_queries") != 500:
        failures.append("p26_dev_ret query count must be 500")
    if p19.get("count") != 514:
        failures.append("val_p19_ret query count must be 514")
    for label, group in (("p26_dev_ret", p26_delta), ("val_p19_ret", p19_delta)):
        if not isinstance(group.get("ret_r5"), (int, float)) or group["ret_r5"] < 0.05:
            failures.append(f"{label} ΔR@5 must be at least +0.05")
        if not isinstance(group.get("ret_mrr10"), (int, float)) or group["ret_mrr10"] <= 0:
            failures.append(f"{label} ΔMRR@10 must be greater than zero")
    if sym.get("bitwise_equal") is not True or sym.get("max_abs_diff") != 0.0:
        failures.append("symmetric mode must be bitwise equal to the P26_Uniform base")
    for mode in ("pure_query", "pure_doc"):
        overhead = speed.get(mode, {}).get("overhead")
        if not isinstance(overhead, (int, float)) or not math.isfinite(overhead) or overhead >= 0.10:
            failures.append(f"{mode} latency overhead must be below +10%")

    score_values = (p26.get("ret_r5"), p19.get("ret_r5"))
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in score_values):
        failures.append("Both absolute R@5 values are required for the Stage 27B score")
        score = None
    else:
        score = 0.5 * float(score_values[0]) + 0.5 * float(score_values[1])
    return not failures, score, failures


def _core_winner(eligible: list[tuple[str, float, dict[str, Any]]]) -> tuple[str, float, dict[str, Any]]:
    best_score = max(score for _, score, _ in eligible)
    tied = [item for item in eligible if best_score - item[1] < 0.002]
    return min(tied, key=lambda item: TIE_PRIORITY_CORE[item[0]])


def select_core() -> dict[str, Any]:
    ranked, eligible = [], []
    for condition_id in CORE_CONDITIONS:
        receipt = _candidate_receipt(condition_id)
        passed, score, failures = _metrics(receipt)
        row = {"condition_id": condition_id, "score": score, "eligible": passed, "failures": failures}
        ranked.append(row)
        if passed:
            eligible.append((condition_id, score, receipt))

    if eligible:
        winner, score, _ = _core_winner(eligible)
        payload = {
            "schema_version": 1,
            "stage": "27B-core-selection",
            "status": "passed",
            "winner": winner,
            "pool_id": winner,
            "score": score,
            "tie_rule": "within 0.002: S1_wiki100, S2_mix50, S3_mix80, S4_nonwiki100",
            "ranking": ranked,
            "test_unlocked": False,
        }
    else:
        payload = {
            "schema_version": 1,
            "stage": "27B-core-selection",
            "status": "stopped_no_eligible_core_candidate",
            "winner": None,
            "pool_id": None,
            "score": None,
            "ranking": ranked,
            "test_unlocked": False,
        }
    write_json(RESULTS / "stage27b_core_selection.json", payload)
    return payload


def _final_priority(condition_id: str) -> tuple[int, int, str]:
    condition = CONDITIONS[condition_id]
    return EXPECTED_TOTAL_PARAMS[condition.rank], condition.updates, condition_id


def select_final() -> dict[str, Any]:
    eligible = []
    ranking = []
    for condition_id, condition in CONDITIONS.items():
        receipt = _candidate_receipt(condition_id)
        passed, score, failures = _metrics(receipt)
        row = {"condition_id": condition_id, "score": score, "rank": condition.rank,
               "updates": condition.updates, "eligible": passed, "failures": failures}
        ranking.append(row)
        if passed:
            eligible.append((condition_id, score, receipt))

    if not eligible:
        payload = {"schema_version": 1, "stage": "27B-final-selection",
                   "status": "stopped_no_eligible_candidate", "winner": None,
                   "alternate": None, "ranking": ranking, "test_unlocked": False}
        write_json(RESULTS / "stage27b_selection.json", payload)
        return payload

    best_score = max(score for _, score, _ in eligible if score is not None)
    tie_set = [item for item in eligible if best_score - item[1] < 0.002]
    winner, winner_score, _ = min(tie_set, key=lambda item: _final_priority(item[0]))
    winner_temperature = CONDITIONS[winner].temperature

    alternate_pool = [item for item in eligible if CONDITIONS[item[0]].temperature != winner_temperature]
    alternate = None
    if alternate_pool:
        alternate_score = max(score for _, score, _ in alternate_pool)
        alternate_tie_set = [item for item in alternate_pool if alternate_score - item[1] < 0.002]
        alternate_id, alternate_value, _ = min(
            alternate_tie_set, key=lambda item: _final_priority(item[0]),
        )
        alternate = {"condition_id": alternate_id, "score": alternate_value}

    payload = {
        "schema_version": 1,
        "stage": "27B-final-selection",
        "status": "passed",
        "winner": winner,
        "winner_score": winner_score,
        "alternate": alternate,
        "score_definition": "0.50 * p26_dev_ret R@5 + 0.50 * val_p19_ret R@5",
        "tie_rule": "within 0.002: fewer trainable parameters, fewer updates, then condition ID",
        "ranking": ranking,
        "test_unlocked": False,
    }
    write_json(RESULTS / "stage27b_selection.json", payload)
    return payload


def _pool_summary() -> dict[str, Any]:
    result = {}
    for pool_id in ("S1_wiki100", "S2_mix50", "S3_mix80", "S4_nonwiki100"):
        rows = pool_rows(pool_id)
        result[pool_id] = {
            "rows": len(rows),
            "pair_ids_sha256": pool_identity(pool_id, rows)["pair_ids_sha256"],
            "source_counts": {
                "wiki": sum(row["pair_id"].startswith("train_q2d_") for row in rows),
                "nonwiki": sum(row["pair_id"].startswith("p27_") for row in rows),
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pools", "train", "select-core", "select-final"))
    parser.add_argument("--condition", choices=tuple(CONDITIONS))
    args = parser.parse_args()

    torch.set_num_threads(6)
    if args.action == "pools":
        print(json.dumps(_pool_summary(), ensure_ascii=False, indent=2))
    elif args.action == "train":
        if args.condition is None:
            parser.error("train requires --condition")
        result = fit(args.condition)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.action == "select-core":
        print(json.dumps(select_core(), ensure_ascii=False, indent=2))
    else:
        if args.condition is not None:
            parser.error("select-final does not accept --condition")
        print(json.dumps(select_final(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
