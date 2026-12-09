"""Replay the Stage 27C-selected short LoRA recipe for seeds 22 and 33.

This script trains only the short encoder. It requires the passed public
Stage 27C recipe selection and never opens confirm or sealed evaluation data.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments"
PHASE = EXPERIMENTS / "phase27"
STAGE_B = PHASE / "results/stage27b"
STAGE_C = PHASE / "results/stage27c"
STAGE_D = PHASE / "results/stage27d/short_replay"
P26_HANDOVER = EXPERIMENTS / "phase26/results/stage26d/selection_p26_base.json"
SELECTION_PATH = STAGE_C / "stage27c_recipe_selection.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
if str(PHASE / "scripts") not in sys.path:
    sys.path.insert(0, str(PHASE / "scripts"))

from phase19.src.hierarchical_encoder import (
    Phase19TextEncoder,
    assert_strictly_table_free,
    preset_model_config,
)
from phase20.src.lock_ledger import file_sha256
from phase20.src.train_p20 import set_seed
from phase24.train_track_s import Trial
from phase27.src.models import build_trainable_short_encoder
import train_stage27b as stage27b


P26_BASES = {
    22: {
        "path": "experiments/phase26/results/stage26d/checkpoints/seed22_70320.pt",
        "sha256": "7c63cf4495c4f1f0cec2aa6438f752dea557786cd1cdf7e5a99778836eccfd74",
    },
    33: {
        "path": "experiments/phase26/results/stage26d/checkpoints/seed33_70320.pt",
        "sha256": "a8b81c6e5caf553d4d698742ac9ffc60b8bc8511380a8f28b67780d1b46f02a4",
    },
}
CORE_CONDITIONS = tuple(stage27b.CORE_CONDITIONS)
EXPECTED_BASE_PARAMS = 15_303_168


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _selection_binding() -> dict[str, Any]:
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(f"A passed Stage 27C recipe selection is required: {SELECTION_PATH}")
    selection = read_json(SELECTION_PATH)
    if selection.get("status") != "passed" or selection.get("test_unlocked") is not False:
        raise ValueError("Stage 27C recipe selection must pass with test_unlocked=false")
    winner = selection.get("winner")
    if not isinstance(winner, dict):
        raise ValueError("Stage 27C recipe selection has no winner record")

    condition_id = winner.get("short_cond_id")
    if condition_id not in CORE_CONDITIONS:
        raise ValueError("The selected short condition must be one of the replayable S1-S4 core trials")
    condition = stage27b.CONDITIONS[condition_id]
    if condition.pool_id is None or condition.updates != stage27b.BASE_UPDATES:
        raise ValueError("Stage 27D replay only supports the selected fixed S1-S4 recipe")
    if selection.get("short_entry_mode") not in ("predeclared_selection", "diagnostic_after_core_stop"):
        raise ValueError("Unrecognized Stage 27C short-selection entry mode")
    gate_passed = selection.get("phase27b_predeclared_gate_passed")
    diagnostic_only = selection["short_entry_mode"] == "diagnostic_after_core_stop"
    if diagnostic_only and gate_passed is not False:
        raise ValueError("A diagnostic Stage 27C entry must preserve the failed Stage 27B gate")
    if not diagnostic_only and gate_passed is not True:
        raise ValueError("A predeclared Stage 27B selection must record its passed gate")

    candidate_path = stage27b.CHECKPOINTS / f"seed11_{condition_id}.pt"
    candidate_digest = file_sha256(candidate_path)
    if winner.get("short_checkpoint_sha256") != candidate_digest:
        raise ValueError("Stage 27C winner digest does not match the fixed Stage 27B checkpoint")

    receipt_path = stage27b.TRAINING_RECEIPTS / f"{condition_id}.json"
    receipt = read_json(receipt_path)
    if (receipt.get("identity", {}).get("condition_id") != condition_id
            or receipt.get("identity", {}).get("seed") != stage27b.SEED
            or receipt.get("checkpoint_sha256") != candidate_digest
            or receipt.get("test_unlocked") is not False):
        raise ValueError("The Stage 27B training receipt does not verify the selected checkpoint")

    # Reuse Stage 27B's full checkpoint loader to verify its trainable state,
    # base binding, pool, and the unchanged source-code hashes on CPU.
    stage27b.load_candidate(candidate_path, device="cpu")
    return {
        "selection_path": str(SELECTION_PATH.relative_to(ROOT)),
        "selection_sha256": file_sha256(SELECTION_PATH),
        "selection_entry_mode": selection["short_entry_mode"],
        "phase27b_predeclared_gate_passed": gate_passed,
        "diagnostic_only": diagnostic_only,
        "condition_id": condition_id,
        "pool_id": condition.pool_id,
        "prefix_id": condition.prefix_id,
        "short_checkpoint_path": str(candidate_path.relative_to(ROOT)),
        "short_checkpoint_sha256": candidate_digest,
        "stage27b_training_receipt_sha256": file_sha256(receipt_path),
    }


def _base_spec(seed: int) -> dict[str, Any]:
    if seed not in P26_BASES:
        raise ValueError("Stage 27D short replay supports only seeds 22 and 33")
    if not P26_HANDOVER.exists():
        raise FileNotFoundError(f"Missing Phase 26 seed handover: {P26_HANDOVER}")
    handover = read_json(P26_HANDOVER)
    if (handover.get("selected_condition") != "Uniform"
            or handover.get("adoption_mode") != "pi_waiver"):
        raise ValueError("The adopted Phase 26 Uniform handover differs from the Phase 27 base")
    seed_entry = handover.get("checkpoints", {}).get(str(seed), {})
    expected = P26_BASES[seed]
    if seed_entry.get("path") != expected["path"] or seed_entry.get("sha256") != expected["sha256"]:
        raise ValueError(f"Phase 26 handover does not match the frozen seed{seed} base")
    checkpoint_path = (ROOT / expected["path"]).resolve(strict=True)
    if checkpoint_path != ROOT / expected["path"]:
        raise ValueError("The frozen P26 base resolves outside its fixed checkpoint path")
    actual_sha = file_sha256(checkpoint_path)
    if actual_sha != expected["sha256"]:
        raise ValueError(f"Frozen P26_Uniform seed{seed} SHA-256 mismatch")
    return {
        "model_alias": "P26_Uniform",
        "seed": seed,
        "path": expected["path"],
        "checkpoint_sha256": actual_sha,
        "parameter_count": EXPECTED_BASE_PARAMS,
        "adoption_mode": "pi_waiver",
        "handover_sha256": file_sha256(P26_HANDOVER),
    }


def _load_base_model(seed: int, base: dict[str, Any]) -> Phase19TextEncoder:
    checkpoint_path = ROOT / base["path"]
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (payload.get("condition") != "Uniform"
            or payload.get("training", {}).get("updates") != 70_320
            or payload.get("seed", seed) != seed):
        raise ValueError(f"Unexpected P26_Uniform seed{seed} checkpoint metadata")
    encoder = Phase19TextEncoder(preset_model_config("Direct_Large")).eval()
    encoder.load_state_dict(payload["model_state_dict"], strict=True)
    assert_strictly_table_free(encoder)
    parameter_count = sum(parameter.numel() for parameter in encoder.parameters())
    if parameter_count != EXPECTED_BASE_PARAMS:
        raise ValueError(f"Unexpected P26_Uniform seed{seed} parameter count: {parameter_count}")
    return encoder


def _new_model(rank: int, base_encoder: Phase19TextEncoder) -> torch.nn.Module:
    model = build_trainable_short_encoder(rank, base_encoder=base_encoder.encoder)
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    if (trainable_count != stage27b.EXPECTED_LORA_PARAMS[rank]
            or total_count != EXPECTED_BASE_PARAMS + trainable_count):
        raise ValueError("Stage 27D short model parameter count differs from the Stage 27B recipe")
    assert_strictly_table_free(model)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 27D short replay requires BF16-capable CUDA")
    model.to("cuda")
    return model


def _replay_identity(
    seed: int,
    selection: dict[str, Any],
    base: dict[str, Any],
    trial: Trial,
    pool_binding: dict[str, Any],
    teacher_path: Path,
    batches: list[list[int]],
) -> dict[str, Any]:
    current_stageb_hashes = stage27b.code_hashes()
    return {
        "schema_version": 1,
        "stage": "27D-short-independent-replay",
        "seed": seed,
        "condition": trial.name,
        "short_condition_id": selection["condition_id"],
        "short_pool_id": selection["pool_id"],
        "short_checkpoint": {
            "path": selection["short_checkpoint_path"],
            "sha256": selection["short_checkpoint_sha256"],
        },
        "selection": {
            "path": selection["selection_path"],
            "sha256": selection["selection_sha256"],
            "entry_mode": selection["selection_entry_mode"],
            "phase27b_predeclared_gate_passed": selection["phase27b_predeclared_gate_passed"],
            "diagnostic_only": selection["diagnostic_only"],
        },
        "base": base,
        "pool": pool_binding,
        "teacher_cache_sha256": file_sha256(teacher_path),
        "trial": asdict(trial),
        "updates": stage27b.BASE_UPDATES,
        "batch_size": stage27b.BATCH_SIZE,
        "microbatch_byte_budget": stage27b.BYTE_BUDGET,
        "batch_order_sha256": stage27b._schedule_sha256(batches),
        "warmup_fraction": 0.05,
        "floor_learning_rate_ratio": stage27b.FLOOR_RATIO,
        "stage27b_code_sha256": current_stageb_hashes,
        "stage27d_script_sha256": file_sha256(Path(__file__)),
        "plan_sha256": stage27b.PLAN_SHA256,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "test_unlocked": False,
        "sealed_evaluation_authorized": False,
    }


def _save_resume(path: Path, payload: dict[str, Any]) -> None:
    stage27b._atomic_torch_save(path, payload)


def validate_replay_inputs(seed: int) -> dict[str, Any]:
    """Validate all frozen inputs on CPU before any CUDA training is started."""
    selection = _selection_binding()
    base = _base_spec(seed)
    base_model = _load_base_model(seed, base)
    del base_model
    condition = stage27b.CONDITIONS[selection["condition_id"]]
    rows = stage27b.pool_rows(condition.pool_id)
    pool_binding = stage27b.pool_identity(condition.pool_id, rows)
    teacher, teacher_path = stage27b._load_teacher(condition.pool_id, condition.prefix_id, rows)
    if len(teacher["query"]) != len(rows) or len(teacher["doc"]) != len(rows):
        raise ValueError("Stage 27B teacher cache length does not match the selected pool")
    del teacher
    return {
        "selection": selection,
        "base": base,
        "pool_rows": len(rows),
        "pool_identity_sha256": _json_sha256(pool_binding),
        "teacher_cache_path": str(teacher_path.relative_to(ROOT)),
        "teacher_cache_sha256": file_sha256(teacher_path),
        "stage27b_code_sha256": stage27b.code_hashes(),
    }


def fit(seed: int) -> dict[str, Any]:
    inputs = validate_replay_inputs(seed)
    selection = inputs["selection"]
    base = inputs["base"]
    condition = stage27b.CONDITIONS[selection["condition_id"]]
    pool_rows = stage27b.pool_rows(condition.pool_id)
    pool_binding = stage27b.pool_identity(condition.pool_id, pool_rows)
    teacher, teacher_path = stage27b._load_teacher(condition.pool_id, condition.prefix_id, pool_rows)
    batches = stage27b.schedule(len(pool_rows), stage27b.BASE_UPDATES, seed=seed)
    trial = Trial(
        name=condition.condition_id,
        architecture="lora",
        teacher=condition.prefix_id,
        rank=condition.rank,
        temperature=condition.temperature,
        lr=stage27b.LEARNING_RATE,
    )
    if condition.rank not in (16,) or condition.temperature != 0.05 or condition.prefix_id != "prompt":
        raise ValueError("The selected Stage 27D core replay must retain its S1-S4 Stage 27B settings")
    identity = _replay_identity(seed, selection, base, trial, pool_binding, teacher_path, batches)

    out_checkpoint = STAGE_D / "checkpoints" / f"seed{seed}_{condition.condition_id}.pt"
    out_result = STAGE_D / "training" / f"seed{seed}_{condition.condition_id}.json"
    resume_path = STAGE_D / "resume" / f"seed{seed}_{condition.condition_id}.resume.pt"

    if out_result.is_file():
        receipt = read_json(out_result)
        if (receipt.get("identity") != identity
                or not out_checkpoint.is_file()
                or file_sha256(out_checkpoint) != receipt.get("checkpoint_sha256")):
            raise ValueError(f"Completed Stage 27D receipt provenance mismatch: {out_result}")
        return receipt
    if out_checkpoint.is_file():
        payload = torch.load(out_checkpoint, map_location="cpu", weights_only=True)
        if payload.get("identity") != identity or not isinstance(payload.get("training_receipt"), dict):
            raise ValueError(f"Unreceipted Stage 27D checkpoint has unexpected identity: {out_checkpoint}")
        receipt = {
            "identity": identity,
            **payload["training_receipt"],
            "checkpoint_sha256": file_sha256(out_checkpoint),
            "test_unlocked": False,
            "sealed_evaluation_authorized": False,
        }
        _write_json_atomic(out_result, receipt)
        return receipt

    # Match Stage 27B seed initialization order: seed RNG, build/load the frozen
    # base, then inject the role-specific LoRA parameters before training.
    set_seed(seed)
    base_model = _load_base_model(seed, base)
    model = _new_model(condition.rank, base_model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("Stage 27D short model exposes no trainable LoRA parameters")
    optimizer = torch.optim.AdamW(trainable, lr=stage27b.LEARNING_RATE, fused=True)
    start_step = 0
    losses: list[float] = []
    gradient_norms: list[float] = []
    elapsed_before = 0.0
    started_at = time.perf_counter()
    if resume_path.is_file():
        payload = torch.load(resume_path, map_location="cpu", weights_only=True)
        start_step, losses, gradient_norms, elapsed_before = stage27b._restore_resume(
            payload, model, optimizer, identity,
        )
        if (not 0 < start_step <= condition.updates
                or len(losses) != start_step or len(gradient_norms) != start_step):
            raise ValueError("Stage 27D resume cursor and training statistics are inconsistent")
        started_at = time.perf_counter() - elapsed_before

    pair_bytes = [[row[role].encode("utf-8") for row in pool_rows] for role in ("query", "doc")]
    torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, condition.updates):
        optimizer.param_groups[0]["lr"] = stage27b._learning_rate(step, condition.updates)
        indices = batches[step]
        raw = [[strings[index] for index in indices] for strings in pair_bytes]
        targets = tuple(
            F.normalize(
                teacher[role][indices].to(device="cuda", dtype=torch.float32),
                dim=-1,
            )
            for role in ("query", "doc")
        )
        loss, grad_norm = stage27b.update(model, trial, optimizer, raw, targets)
        losses.append(loss)
        gradient_norms.append(grad_norm)

        completed = step + 1
        if completed % 64 == 0 or completed == condition.updates:
            _save_resume(
                resume_path,
                stage27b._resume_payload(
                    model, optimizer, identity, completed, losses, gradient_norms, started_at,
                ),
            )
        if completed == 1 or completed % 32 == 0 or completed == condition.updates:
            window = losses[-32:]
            print(
                f"seed{seed} {condition.condition_id} {completed}/{condition.updates} "
                f"loss={sum(window) / len(window):.4f} "
                f"elapsed={time.perf_counter() - started_at:.1f}s",
                flush=True,
            )

    current_sources = {
        "wiki_pairs_sha256": file_sha256(stage27b.P24_PAIRS),
        "wiki_audit_sha256": file_sha256(stage27b.P24_AUDIT),
        "nonwiki_pairs_sha256": file_sha256(stage27b.P27_PAIRS),
        "nonwiki_preparation_sha256": file_sha256(stage27b.P27_SUMMARY),
        "g1_receipt_sha256": file_sha256(stage27b.G1_RECEIPT),
    }
    if (stage27b.code_hashes() != identity["stage27b_code_sha256"]
            or current_sources != pool_binding["source_sha256"]
            or file_sha256(teacher_path) != identity["teacher_cache_sha256"]
            or file_sha256(SELECTION_PATH) != selection["selection_sha256"]
            or file_sha256(ROOT / base["path"]) != base["checkpoint_sha256"]):
        raise RuntimeError("A frozen Stage 27D input changed during the independent replay")
    training_receipt = {
        "trainable_params": sum(parameter.numel() for parameter in trainable),
        "total_params": sum(parameter.numel() for parameter in model.parameters()),
        "seconds": time.perf_counter() - started_at,
        "mean_loss_first32": sum(losses[:32]) / min(len(losses), 32),
        "mean_loss_last32": sum(losses[-32:]) / min(len(losses), 32),
        "minimum_gradient_norm": min(gradient_norms),
        "maximum_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "diagnostic_only": selection["diagnostic_only"],
    }
    STAGE_D_CHECKPOINT = out_checkpoint
    STAGE_D_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    stage27b._atomic_torch_save(
        STAGE_D_CHECKPOINT,
        {
            "identity": identity,
            "trainable": stage27b._trainable_state(model),
            "training_receipt": training_receipt,
        },
    )
    receipt = {
        "identity": identity,
        **training_receipt,
        "checkpoint_sha256": file_sha256(STAGE_D_CHECKPOINT),
        "test_unlocked": False,
        "sealed_evaluation_authorized": False,
    }
    _write_json_atomic(out_result, receipt)
    return receipt


def load_candidate(checkpoint: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Load a replayed seed22/33 short encoder for Stage 27C integration."""
    path = Path(checkpoint).resolve(strict=True)
    try:
        path.relative_to((STAGE_D / "checkpoints").resolve(strict=True))
    except ValueError as exc:
        raise ValueError("Stage 27D candidate must be under its dedicated short replay directory") from exc
    payload = torch.load(path, map_location="cpu", weights_only=True)
    identity = payload.get("identity")
    trainable_state = payload.get("trainable")
    if not isinstance(identity, dict) or not isinstance(trainable_state, dict):
        raise ValueError("Stage 27D checkpoint is missing identity or trainable parameters")
    selection = _selection_binding()
    seed = identity.get("seed")
    if seed not in P26_BASES:
        raise ValueError("Stage 27D candidate checkpoint must use seed22 or seed33")
    condition_id = selection["condition_id"]
    if (identity.get("condition") != condition_id
            or identity.get("short_condition_id") != condition_id
            or identity.get("short_checkpoint", {}).get("sha256") != selection["short_checkpoint_sha256"]
            or identity.get("selection", {}).get("sha256") != selection["selection_sha256"]
            or identity.get("base", {}).get("checkpoint_sha256") != P26_BASES[seed]["sha256"]
            or identity.get("stage27b_code_sha256") != stage27b.code_hashes()
            or identity.get("test_unlocked") is not False
            or identity.get("sealed_evaluation_authorized") is not False):
        raise ValueError("Stage 27D candidate identity differs from the selected recipe or frozen base")
    if identity.get("stage27d_script_sha256") != file_sha256(Path(__file__)):
        raise ValueError("Stage 27D candidate was created by different replay code")

    condition = stage27b.CONDITIONS[condition_id]
    base = _base_spec(seed)
    if identity.get("base") != base:
        raise ValueError("Stage 27D candidate does not bind to the complete frozen P26 base identity")
    pool_rows = stage27b.pool_rows(condition.pool_id)
    pool_binding = stage27b.pool_identity(condition.pool_id, pool_rows)
    teacher, teacher_path = stage27b._load_teacher(condition.pool_id, condition.prefix_id, pool_rows)
    del teacher
    if (identity.get("pool") != pool_binding
            or identity.get("teacher_cache_sha256") != file_sha256(teacher_path)
            or identity.get("selection", {}).get("phase27b_predeclared_gate_passed")
            != selection["phase27b_predeclared_gate_passed"]):
        raise ValueError("Stage 27D candidate pool, teacher targets, or gate provenance has changed")
    if path.name != f"seed{seed}_{condition_id}.pt":
        raise ValueError("Stage 27D checkpoint filename differs from its seed and selected condition")
    result_path = STAGE_D / "training" / f"seed{seed}_{condition_id}.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"Stage 27D training receipt is missing: {result_path}")
    result = read_json(result_path)
    if (result.get("identity") != identity
            or result.get("checkpoint_sha256") != file_sha256(path)
            or result.get("test_unlocked") is not False):
        raise ValueError("Stage 27D training receipt does not match the checkpoint")
    # Candidate construction initializes LoRA weights before restoring every
    # trainable tensor. Preserve the caller's CPU RNG state across that work.
    with torch.random.fork_rng(devices=[]):
        encoder = _load_base_model(seed, base)
        model = build_trainable_short_encoder(condition.rank, base_encoder=encoder.encoder)
        params = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
        if params.keys() != trainable_state.keys():
            raise ValueError("Stage 27D trainable tensor names differ from the configured short model")
        with torch.no_grad():
            for name, parameter in params.items():
                saved = trainable_state[name]
                if not isinstance(saved, torch.Tensor) or saved.shape != parameter.shape:
                    raise ValueError(f"Stage 27D trainable tensor shape mismatch: {name}")
                parameter.copy_(saved)
        assert_strictly_table_free(model)
    model.to(device).eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(22, 33), required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(json.dumps(validate_replay_inputs(args.seed), ensure_ascii=False, indent=2))
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Stage 27D short replay requires BF16-capable CUDA")
        result = fit(args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
