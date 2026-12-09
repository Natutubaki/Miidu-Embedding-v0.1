"""Colab Phase B runner for JMTEB v1 large-corpus retrieval tasks (mrtydi, miracl_retrieval).

Addresses all §4.2–§4.3 and Codex T-0088 review requirements:
1. Lazy import of jmteb_colab_adapter AFTER --jmteb-src is added to sys.path and verified.
2. Exact pinned HF config names: mrtydi-query/mrtydi-corpus and miracl-retrieval-query/miracl-retrieval-corpus.
3. Persistent cumulative GPU time ledger across tasks/restarts + per-shard budget enforcement.
4. Strict resume/skip validation (task_name, profile, infer_dtype, jmteb_commit, code_bundle_sha256,
   bundle_manifest_sha256, hf_dataset_revision) + safe recovery from corrupted task JSON.
5. Persistent run_manifest_phase_b.json write + reread SHA-256 verification of both task JSON and
   manifest before deleting intermediate shard directories (including on skip-resume branch).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS_DIR = ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

PINNED_HF_REPO = "sbintuitions/JMTEB"
PINNED_HF_REVISION = "6064d6d00e3eccca0f9673621022b409f79d1a18"
PINNED_JMTEB_COMMIT = "2ff5affa1c88dd4e29537802b4d74b0910f76261"

# Distributed inference/runner code files whose SHA-256 is bound into cache keys and skip checks.
CODE_FINGERPRINT_FILES: tuple[str, ...] = (
    "experiments/phase13/src/byte_features.py",
    "experiments/phase27/src/models.py",
    "experiments/phase27/src/jmteb_colab_bundle.py",
    "experiments/phase27/src/jmteb_colab_adapter.py",
    "experiments/phase27/scripts/run_jmteb_colab_phase_b.py",
)


@dataclass(frozen=True)
class PhaseBTaskSpec:
    name: str
    query_hf_name: str
    corpus_hf_name: str
    doc_chunk_size: int = 10_000


PHASE_B_TASKS: tuple[PhaseBTaskSpec, ...] = (
    PhaseBTaskSpec(name="mrtydi", query_hf_name="mrtydi-query", corpus_hf_name="mrtydi-corpus"),
    PhaseBTaskSpec(
        name="miracl_retrieval",
        query_hf_name="miracl-retrieval-query",
        corpus_hf_name="miracl-retrieval-corpus",
    ),
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_code_bundle_sha256(root_dir: Path = ROOT) -> str:
    h = hashlib.sha256()
    for rel in CODE_FINGERPRINT_FILES:
        p = root_dir / rel
        if p.is_file():
            h.update(f"{rel}:{file_sha256(p)}\n".encode("utf-8"))
        else:
            h.update(f"{rel}:MISSING\n".encode("utf-8"))
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return file_sha256(path)


def _git_provenance(repo_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"repo_dir": str(repo_dir), "commit": None, "git_diff_sha256": None, "dirty": None}
    if not (repo_dir / ".git").exists():
        return info
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        diff_bytes = subprocess.run(
            ["git", "-C", str(repo_dir), "diff"],
            check=True,
            capture_output=True,
        ).stdout
        info["commit"] = commit
        info["git_diff_sha256"] = hashlib.sha256(diff_bytes).hexdigest()
        info["dirty"] = len(diff_bytes) > 0
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _preflight_snapshot(out_dir: Path, cache_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    snap: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "out_disk_free_gb": round(shutil.disk_usage(out_dir).free / (1024**3), 2),
        "cache_disk_free_gb": round(shutil.disk_usage(cache_dir).free / (1024**3), 2),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        snap["gpu_name"] = props.name
        snap["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    return snap


def _load_budget_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"cumulative_elapsed_sec": 0.0, "sessions": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("cumulative_elapsed_sec"), (int, float)):
            return data
    except Exception:
        pass
    return {"cumulative_elapsed_sec": 0.0, "sessions": []}


def _is_valid_phase_b_result(
    data: Any,
    *,
    expected_task_name: str,
    expected_bundle_sha: str,
    expected_code_sha: str,
    expected_profile: str,
    expected_dtype: str,
) -> bool:
    if not isinstance(data, dict):
        return False
    try:
        val = float(data["metric_value"])
    except Exception:
        return False
    if math.isnan(val) or math.isinf(val):
        return False
    return (
        data.get("task_name") == expected_task_name
        and data.get("bundle_manifest_sha256") == expected_bundle_sha
        and data.get("code_bundle_sha256") == expected_code_sha
        and data.get("hf_dataset_revision") == PINNED_HF_REVISION
        and data.get("jmteb_commit") == PINNED_JMTEB_COMMIT
        and data.get("profile") == expected_profile
        and data.get("infer_dtype") == expected_dtype
    )


def _try_load_valid_task_json(
    path: Path,
    *,
    expected_task_name: str,
    expected_bundle_sha: str,
    expected_code_sha: str,
    expected_profile: str,
    expected_dtype: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if _is_valid_phase_b_result(
        data,
        expected_task_name=expected_task_name,
        expected_bundle_sha=expected_bundle_sha,
        expected_code_sha=expected_code_sha,
        expected_profile=expected_profile,
        expected_dtype=expected_dtype,
    ):
        return data
    return None


def encode_corpus_to_verified_shards(
    embedder: Any,
    corpus_ds: Any,
    *,
    text_key: str,
    shard_dir: Path,
    shard_size: int = 100_000,
    save_dtype: str = "float32",
    budget_state_path: Path | None = None,
    budget_limit_sec: float | None = None,
) -> tuple[list[tuple[Path, int, int]], dict[str, Any], bool]:
    """Encode a large HF corpus dataset lazily into verified 100k-item .npy shards.

    Returns (shard_records, summary, budget_exceeded).
    """
    from phase27.src.jmteb_colab_adapter import compute_logical_input_stats

    shard_dir.mkdir(parents=True, exist_ok=True)
    n_total = len(corpus_ds)
    shard_records: list[tuple[Path, int, int]] = []
    reused = 0
    computed = 0

    budget_state = _load_budget_state(budget_state_path) if budget_state_path is not None else None

    for shard_idx, start in enumerate(range(0, n_total, shard_size)):
        if budget_state is not None and budget_limit_sec is not None:
            if float(budget_state["cumulative_elapsed_sec"]) >= budget_limit_sec:
                print(
                    f"STOP (per-shard budget): cumulative GPU time "
                    f"{budget_state['cumulative_elapsed_sec']:.1f}s >= {budget_limit_sec:.1f}s",
                    flush=True,
                )
                return shard_records, {"num_shards": len(shard_records), "reused": reused, "computed": computed}, True

        t_shard = time.perf_counter()
        end = min(start + shard_size, n_total)
        shard_texts = corpus_ds[start:end][text_key]
        logical = compute_logical_input_stats(
            shard_texts,
            mode="doc",
            profile=embedder.profile,
            long_query_rule=embedder.router.long_query_rule or "w_long",
        )
        embedder._accumulate_logical_stats(logical)

        shard_npy = shard_dir / f"shard_{shard_idx:04d}.npy"
        shard_meta = shard_dir / f"shard_{shard_idx:04d}.meta.json"
        expected_meta = embedder._expected_shard_meta(
            shard_texts,
            mode="doc",
            save_dtype=save_dtype,
            start=start,
            end=end,
        )
        cached = embedder._try_load_verified_shard(shard_npy, shard_meta, expected_meta, save_dtype)
        was_reused = cached is not None
        if was_reused:
            reused += 1
            embedder._stats["shards_reused"] += 1
            del cached
        else:
            arr = embedder._encode_batch_raw(shard_texts, mode="doc")
            embedder._write_verified_shard(arr, shard_npy, shard_meta, expected_meta, save_dtype)
            computed += 1
            embedder._stats["shards_computed"] += 1
            del arr

        shard_elapsed = time.perf_counter() - t_shard
        if budget_state is not None and budget_state_path is not None:
            budget_state["cumulative_elapsed_sec"] = round(
                float(budget_state["cumulative_elapsed_sec"]) + shard_elapsed, 3
            )
            _atomic_write_json(budget_state_path, budget_state)

        shard_records.append((shard_npy, start, end))
        print(
            f"  shard {shard_idx:03d} [{start:,}:{end:,}/{n_total:,}] "
            f"({'REUSED' if was_reused else 'COMPUTED'}, {shard_elapsed:.1f}s)",
            flush=True,
        )

    return shard_records, {"num_shards": len(shard_records), "reused": reused, "computed": computed}, False


def _sharded_block_search(
    *,
    query_embeddings: torch.Tensor,
    shard_records: Sequence[tuple[Path, int, int]],
    doc_ids: Sequence[Any],
    golden_doc_ids: Sequence[Sequence[Any]],
    dist_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    doc_chunk_size: int = 10_000,
    max_top_k: int = 50,
    accuracy_at_k_list: Sequence[int] = (1, 3, 5, 10, 20, 30, 50),
    ndcg_at_k_list: Sequence[int] = (10,),
) -> tuple[dict[str, float], list[list[Any]]]:
    """Official RetrievalEvaluator-compatible block topk + global argsort over lazy .npy shards."""
    from jmteb.evaluators.retrieval.evaluator import accuracy_at_k, mrr_at_k, ndcg_at_k

    device = query_embeddings.device
    top_k_indices_chunks: list[torch.Tensor] = []
    top_k_scores_chunks: list[torch.Tensor] = []

    for shard_npy, shard_start, _shard_end in shard_records:
        shard_arr = np.load(shard_npy, mmap_mode="r")
        shard_len = shard_arr.shape[0]
        for local_off in range(0, shard_len, doc_chunk_size):
            block_np = np.array(shard_arr[local_off : local_off + doc_chunk_size], copy=True)
            doc_chunk = torch.from_numpy(block_np).to(device=device, dtype=torch.float32)
            similarity = dist_func(query_embeddings, doc_chunk)
            top_k = min(max_top_k, similarity.shape[1])
            top_k_scores, top_k_indices = torch.topk(similarity, k=top_k, dim=1)
            global_offset = shard_start + local_off
            top_k_indices_chunks.append(top_k_indices + global_offset)
            top_k_scores_chunks.append(top_k_scores)
        del shard_arr

    top_k_indices = torch.cat(top_k_indices_chunks, dim=1)
    top_k_scores = torch.cat(top_k_scores_chunks, dim=1)

    top_k = min(max_top_k, top_k_indices.shape[0])
    sorting_indices = torch.argsort(-top_k_scores, dim=1)[:, :top_k]
    sorted_top_k_indices = torch.take_along_dim(top_k_indices, sorting_indices, dim=1).tolist()

    retrieved_doc_ids = [[doc_ids[i] for i in indices] for indices in sorted_top_k_indices]

    results: dict[str, float] = {}
    for k in accuracy_at_k_list:
        results[f"accuracy@{k}"] = accuracy_at_k(golden_doc_ids, retrieved_doc_ids, k)
    for k in ndcg_at_k_list:
        results[f"ndcg@{k}"] = ndcg_at_k(golden_doc_ids, retrieved_doc_ids, k)
    results[f"mrr@{max_top_k}"] = mrr_at_k(golden_doc_ids, retrieved_doc_ids, max_top_k)
    return results, retrieved_doc_ids


def evaluate_sharded_retrieval(
    *,
    val_query_embeddings: np.ndarray,
    val_golden_doc_ids: Sequence[Sequence[Any]],
    test_query_embeddings: np.ndarray,
    test_golden_doc_ids: Sequence[Sequence[Any]],
    shard_records: Sequence[tuple[Path, int, int]],
    doc_ids: Sequence[Any],
    doc_chunk_size: int = 10_000,
    main_metric: str = "ndcg@10",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run validation distance selection (3 official metrics) and test scoring over sharded corpus."""
    from jmteb.evaluators.retrieval.evaluator import Similarities

    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    dist_functions: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "cosine_similarity": Similarities.cosine_similarity,
        "dot_score": Similarities.dot_score,
        "euclidean_distance": Similarities.euclidean_distance,
    }

    val_q_t = torch.from_numpy(np.ascontiguousarray(val_query_embeddings, dtype=np.float32)).to(dev)
    val_results: dict[str, dict[str, float]] = {}
    for dist_name, dist_func in dist_functions.items():
        val_results[dist_name], _ = _sharded_block_search(
            query_embeddings=val_q_t,
            shard_records=shard_records,
            doc_ids=doc_ids,
            golden_doc_ids=val_golden_doc_ids,
            dist_func=dist_func,
            doc_chunk_size=doc_chunk_size,
        )

    sorted_val = sorted(val_results.items(), key=lambda res: res[1][main_metric], reverse=True)
    optimal_dist_name = sorted_val[0][0]

    test_q_t = torch.from_numpy(np.ascontiguousarray(test_query_embeddings, dtype=np.float32)).to(dev)
    test_scores, _ = _sharded_block_search(
        query_embeddings=test_q_t,
        shard_records=shard_records,
        doc_ids=doc_ids,
        golden_doc_ids=test_golden_doc_ids,
        dist_func=dist_functions[optimal_dist_name],
        doc_chunk_size=doc_chunk_size,
    )

    return {
        "metric_name": main_metric,
        "metric_value": float(test_scores[main_metric]),
        "details": {
            "optimal_distance_metric": optimal_dist_name,
            "val_scores": val_results,
            "test_scores": {optimal_dist_name: test_scores},
        },
    }


def _normalize_relevant_docs(val: Any) -> list[Any]:
    return val if isinstance(val, list) else [val]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase B (mrtydi / miracl_retrieval) sharded JMTEB evaluation")
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--jmteb-src", type=Path, required=True)
    parser.add_argument("--profile", type=str, default="unbounded")
    parser.add_argument("--infer-dtype", type=str, default="bf16", choices=("bf16", "fp32"))
    parser.add_argument("--shard-size", type=int, default=100_000)
    parser.add_argument("--max-gpu-hours", type=float, default=4.0)
    parser.add_argument("--tasks", type=str, default="mrtydi")
    parser.add_argument("--keep-shards", action="store_true")
    parser.add_argument("--overwrite-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # P1 #1 fix: configure --jmteb-src and verify commit BEFORE importing jmteb_colab_adapter.
    jmteb_src = args.jmteb_src.resolve()
    os.environ["JMTEB_SRC_DIR"] = str(jmteb_src)
    if str(jmteb_src) not in sys.path:
        sys.path.insert(0, str(jmteb_src))

    jmteb_prov = _git_provenance(jmteb_src.parent if jmteb_src.name == "src" else jmteb_src)
    if jmteb_prov.get("commit") != PINNED_JMTEB_COMMIT:
        raise RuntimeError(f"JMTEB commit mismatch: {jmteb_prov.get('commit')} != {PINNED_JMTEB_COMMIT}")

    from phase27.src.jmteb_colab_adapter import (
        MODE_PREFIX_QUERY,
        CacheKeyContext,
        Phase27JMTEBEmbedder,
    )
    from phase27.src.jmteb_colab_bundle import load_inference_bundle

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_inference_bundle(args.bundle_dir, device=device)
    code_sha = compute_code_bundle_sha256()

    wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
    selected = [t for t in PHASE_B_TASKS if (not wanted or t.name in wanted)]
    if not selected:
        raise ValueError(f"No matching Phase B tasks for --tasks={args.tasks!r}")

    preflight = _preflight_snapshot(args.out_dir, args.cache_dir)
    print(
        json.dumps(
            {
                "preflight": preflight,
                "selected_tasks": [t.name for t in selected],
                "code_bundle_sha256": code_sha,
                "jmteb_commit": jmteb_prov.get("commit"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.dry_run:
        return

    import datasets

    tasks_dir = args.out_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = args.cache_dir / "hf_datasets"
    emb_cache_root = args.cache_dir / "embeddings_phase_b"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache_root.mkdir(parents=True, exist_ok=True)

    budget_state_path = args.out_dir / "phase_b_budget_state.json"
    manifest_path = args.out_dir / "run_manifest_phase_b.json"
    budget_limit_sec = args.max_gpu_hours * 3600.0

    combined_code_key = hashlib.sha256(
        f"{code_sha}:{jmteb_prov.get('commit')}:{jmteb_prov.get('git_diff_sha256')}".encode("utf-8")
    ).hexdigest()
    ctx = CacheKeyContext(
        bundle_sha256=loaded.manifest_sha256,
        code_git_diff_sha256=combined_code_key,
        hf_dataset_revision=PINNED_HF_REVISION,
    )
    embedder = Phase27JMTEBEmbedder(
        loaded.embedder,
        profile=args.profile,  # type: ignore[arg-type]
        infer_dtype=args.infer_dtype,
        shard_size=args.shard_size,
        cache_context=ctx,
    )

    manifest: dict[str, Any] = {
        "phase_id": "phase27_diag_jmteb2_colab_b",
        "bundle_manifest_sha256": loaded.manifest_sha256,
        "code_bundle_sha256": code_sha,
        "jmteb_provenance": jmteb_prov,
        "hf_dataset_revision": PINNED_HF_REVISION,
        "profile": args.profile,
        "infer_dtype": args.infer_dtype,
        "preflight": preflight,
        "tasks": {},
    }
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("tasks"), dict):
                manifest["tasks"] = prev["tasks"]
        except Exception:
            pass

    for idx, spec in enumerate(selected, 1):
        out_path = tasks_dir / f"{spec.name}.json"
        task_cache_dir = emb_cache_root / spec.name
        shard_dir = task_cache_dir / "corpus.shards"

        if not args.overwrite_results:
            existing = _try_load_valid_task_json(
                out_path,
                expected_task_name=spec.name,
                expected_bundle_sha=loaded.manifest_sha256,
                expected_code_sha=code_sha,
                expected_profile=args.profile,
                expected_dtype=args.infer_dtype,
            )
            if existing is not None:
                task_sha = file_sha256(out_path)
                manifest["tasks"][spec.name] = {"path": str(out_path), "sha256": task_sha, "metric_value": existing["metric_value"]}
                manifest_sha = _atomic_write_json(manifest_path, manifest)
                if (
                    not args.keep_shards
                    and shard_dir.is_dir()
                    and file_sha256(out_path) == task_sha
                    and file_sha256(manifest_path) == manifest_sha
                ):
                    shutil.rmtree(shard_dir)
                print(f"[{idx:02d}/{len(selected):02d}] SKIP (verified): {spec.name}", flush=True)
                continue

        budget_state = _load_budget_state(budget_state_path)
        if float(budget_state["cumulative_elapsed_sec"]) >= budget_limit_sec:
            print(
                f"STOP: cumulative GPU time {budget_state['cumulative_elapsed_sec']:.1f}s >= {budget_limit_sec:.1f}s.",
                flush=True,
            )
            break

        print(f"[{idx:02d}/{len(selected):02d}] START {spec.name} (Phase B sharded retrieval)", flush=True)
        embedder.reset_stats()
        t0 = time.perf_counter()

        val_q_ds = datasets.load_dataset(PINNED_HF_REPO, name=spec.query_hf_name, split="validation", revision=PINNED_HF_REVISION, cache_dir=str(hf_cache_dir))
        test_q_ds = datasets.load_dataset(PINNED_HF_REPO, name=spec.query_hf_name, split="test", revision=PINNED_HF_REVISION, cache_dir=str(hf_cache_dir))
        corpus_ds = datasets.load_dataset(PINNED_HF_REPO, name=spec.corpus_hf_name, split="corpus", revision=PINNED_HF_REVISION, cache_dir=str(hf_cache_dir))

        task_cache_dir.mkdir(parents=True, exist_ok=True)
        val_q_emb = embedder.batch_encode_with_cache(
            text_list=list(val_q_ds["query"]),
            prefix=MODE_PREFIX_QUERY,
            cache_path=task_cache_dir / "val_query.bin",
        )
        test_q_emb = embedder.batch_encode_with_cache(
            text_list=list(test_q_ds["query"]),
            prefix=MODE_PREFIX_QUERY,
            cache_path=task_cache_dir / "test_query.bin",
        )

        shard_records, shard_summary, budget_exceeded = encode_corpus_to_verified_shards(
            embedder,
            corpus_ds,
            text_key="text",
            shard_dir=shard_dir,
            shard_size=args.shard_size,
            budget_state_path=budget_state_path,
            budget_limit_sec=budget_limit_sec,
        )
        if budget_exceeded:
            print(f"PAUSED {spec.name} due to GPU budget limit; verified shards preserved for resume.", flush=True)
            break

        t_search = time.perf_counter()
        doc_ids = list(corpus_ds["docid"])
        val_golden = [_normalize_relevant_docs(x) for x in val_q_ds["relevant_docs"]]
        test_golden = [_normalize_relevant_docs(x) for x in test_q_ds["relevant_docs"]]

        eval_res = evaluate_sharded_retrieval(
            val_query_embeddings=np.asarray(val_q_emb, dtype=np.float32),
            val_golden_doc_ids=val_golden,
            test_query_embeddings=np.asarray(test_q_emb, dtype=np.float32),
            test_golden_doc_ids=test_golden,
            shard_records=shard_records,
            doc_ids=doc_ids,
            doc_chunk_size=spec.doc_chunk_size,
            device=device,
        )
        search_elapsed = time.perf_counter() - t_search
        budget_state = _load_budget_state(budget_state_path)
        budget_state["cumulative_elapsed_sec"] = round(
            float(budget_state["cumulative_elapsed_sec"]) + search_elapsed, 3
        )
        _atomic_write_json(budget_state_path, budget_state)

        elapsed = time.perf_counter() - t0
        metric_val = float(eval_res["metric_value"])
        if math.isnan(metric_val) or math.isinf(metric_val):
            raise RuntimeError(f"Non-finite metric value for {spec.name}: {metric_val}")

        payload = {
            "task_name": spec.name,
            "category": "Retrieval",
            "provenance_layer": "phase_b_wiki_2",
            "metric_name": eval_res["metric_name"],
            "metric_value": metric_val,
            "details": eval_res["details"],
            "elapsed_sec": round(elapsed, 3),
            "cumulative_budget_sec": budget_state["cumulative_elapsed_sec"],
            "encode_stats": embedder.get_stats(),
            "shard_summary": shard_summary,
            "bundle_manifest_sha256": loaded.manifest_sha256,
            "code_bundle_sha256": code_sha,
            "hf_dataset_revision": PINNED_HF_REVISION,
            "jmteb_commit": PINNED_JMTEB_COMMIT,
            "profile": args.profile,
            "infer_dtype": args.infer_dtype,
        }
        task_sha = _atomic_write_json(out_path, payload)

        # P1 #5 fix: persist run_manifest_phase_b.json and reread-verify both SHA-256 hashes before shard cleanup.
        manifest["tasks"][spec.name] = {"path": str(out_path), "sha256": task_sha, "metric_value": metric_val}
        manifest_sha = _atomic_write_json(manifest_path, manifest)

        reread_task = _try_load_valid_task_json(
            out_path,
            expected_task_name=spec.name,
            expected_bundle_sha=loaded.manifest_sha256,
            expected_code_sha=code_sha,
            expected_profile=args.profile,
            expected_dtype=args.infer_dtype,
        )
        if reread_task is None or file_sha256(out_path) != task_sha or file_sha256(manifest_path) != manifest_sha:
            raise RuntimeError(f"Reread SHA-256 verification failed for {out_path} / {manifest_path}")

        print(f"[{idx:02d}/{len(selected):02d}] DONE  {spec.name}: {eval_res['metric_name']}={metric_val:.4f} ({elapsed:.1f}s)", flush=True)

        if not args.keep_shards and shard_dir.is_dir():
            shutil.rmtree(shard_dir)
            print(f"  cleaned intermediate shards after verified manifest+task SHA-256: {shard_dir}", flush=True)


if __name__ == "__main__":
    main()
