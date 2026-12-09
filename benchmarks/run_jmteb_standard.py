"""Colab / standalone Phase A runner for JMTEB v1 (26 tasks, P27_Full_s22, unbounded profile).

Enforces:
- Strict allowlist inference bundle SHA-256 + parameter/table-free verification
- Pinned official sbintuitions/JMTEB evaluator commit & git diff hash logging
- Pinned Hugging Face dataset revision (6064d6d00e3eccca0f9673621022b409f79d1a18) via explicit loader
- Zero access to local sealed caches
- Sharded atomic persistence with corruption/disconnect recovery and 3.0h GPU budget guard
- Complete 26-task & 5-category macro aggregation + 2-layer provenance breakdown (non-Wiki 17 / Wiki 9)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = SCRIPT_DIR.parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from phase27.src.jmteb_colab_bundle import file_sha256, load_inference_bundle  # noqa: E402

PINNED_JMTEB_COMMIT = "2ff5affa1c88dd4e29537802b4d74b0910f76261"
PINNED_HF_REPO = "sbintuitions/JMTEB"
PINNED_HF_REVISION = "6064d6d00e3eccca0f9673621022b409f79d1a18"

CATEGORY_ORDER: tuple[str, ...] = (
    "STS",
    "Clustering",
    "Classification",
    "Retrieval",
    "Reranking",
)

NON_WIKI_17_TASKS: frozenset[str] = frozenset(
    {
        "jsts",
        "jsick",
        "livedoor_news",
        "amazon_counterfactual_classification",
        "japanese_sentiment_classification",
        "massive_intent_classification",
        "massive_scenario_classification",
        "wrime_classification",
        "amazon_review_classification",
        "nlp_journal_title_abs",
        "nlp_journal_title_intro",
        "nlp_journal_abs_intro",
        "nlp_journal_abs_article",
        "jagovfaqs_22k",
        "jacwir_retrieval",
        "esci",
        "jacwir_reranking",
    }
)

WIKI_RELATED_9_TASKS: frozenset[str] = frozenset(
    {
        "sib200_japanese_clustering",
        "mewsc16",
        "sib200_japanese_classification",
        "mintaka_retrieval",
        "mldr_retrieval",
        "jaqket",
        "mldr_reranking",
        "miracl_reranking",
        "jqara",
    }
)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    category: str
    evaluator_type: str
    hf_splits: tuple[tuple[str, str, str], ...]  # (role, hf_name, hf_split)
    doc_chunk_size: int | None = None
    approx_total_rows: int = 0
    note: str = ""


PHASE_A_26_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        "sib200_japanese_clustering",
        "Clustering",
        "ClusteringEvaluator",
        (("val", "sib200_japanese_clustering", "validation"), ("test", "sib200_japanese_clustering", "test")),
        approx_total_rows=303,
    ),
    TaskSpec(
        "sib200_japanese_classification",
        "Classification",
        "ClassificationEvaluator",
        (
            ("train", "sib200_japanese_classification", "train"),
            ("val", "sib200_japanese_classification", "validation"),
            ("test", "sib200_japanese_classification", "test"),
        ),
        approx_total_rows=1_004,
    ),
    TaskSpec(
        "nlp_journal_title_abs",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "nlp_journal_title_abs-query", "validation"),
            ("test_query", "nlp_journal_title_abs-query", "test"),
            ("doc", "nlp_journal_title_abs-corpus", "corpus"),
        ),
        approx_total_rows=1_274,
    ),
    TaskSpec(
        "nlp_journal_title_intro",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "nlp_journal_title_intro-query", "validation"),
            ("test_query", "nlp_journal_title_intro-query", "test"),
            ("doc", "nlp_journal_title_intro-corpus", "corpus"),
        ),
        approx_total_rows=1_274,
    ),
    TaskSpec(
        "nlp_journal_abs_intro",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "nlp_journal_abs_intro-query", "validation"),
            ("test_query", "nlp_journal_abs_intro-query", "test"),
            ("doc", "nlp_journal_abs_intro-corpus", "corpus"),
        ),
        approx_total_rows=1_274,
    ),
    TaskSpec(
        "nlp_journal_abs_article",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "nlp_journal_abs_article-query", "validation"),
            ("test_query", "nlp_journal_abs_article-query", "test"),
            ("doc", "nlp_journal_abs_article-corpus", "corpus"),
        ),
        approx_total_rows=1_274,
    ),
    TaskSpec(
        "mewsc16",
        "Clustering",
        "ClusteringEvaluator",
        (("val", "mewsc16_ja", "validation"), ("test", "mewsc16_ja", "test")),
        approx_total_rows=1_984,
    ),
    TaskSpec(
        "livedoor_news",
        "Clustering",
        "ClusteringEvaluator",
        (("val", "livedoor_news", "validation"), ("test", "livedoor_news", "test")),
        approx_total_rows=2_213,
    ),
    TaskSpec(
        "jsick",
        "STS",
        "STSEvaluator",
        (("val", "jsick", "validation"), ("test", "jsick", "test")),
        approx_total_rows=3_971,
    ),
    TaskSpec(
        "mldr_reranking",
        "Reranking",
        "RerankingEvaluator",
        (
            ("val_query", "mldr-reranking-query", "validation"),
            ("test_query", "mldr-reranking-query", "test"),
            ("doc", "mldr-reranking-corpus", "corpus"),
        ),
        approx_total_rows=5_739,
    ),
    TaskSpec(
        "mintaka_retrieval",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "mintaka-retrieval-query", "validation"),
            ("test_query", "mintaka-retrieval-query", "test"),
            ("doc", "mintaka-retrieval-corpus", "corpus"),
        ),
        doc_chunk_size=10_000,
        approx_total_rows=6_939,
        note="Official JMTEB specification: validation split == test split",
    ),
    TaskSpec(
        "amazon_counterfactual_classification",
        "Classification",
        "ClassificationEvaluator",
        (
            ("train", "amazon_counterfactual_classification", "train"),
            ("val", "amazon_counterfactual_classification", "validation"),
            ("test", "amazon_counterfactual_classification", "test"),
        ),
        approx_total_rows=7_000,
    ),
    TaskSpec(
        "mldr_retrieval",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "mldr-retrieval-query", "validation"),
            ("test_query", "mldr-retrieval-query", "test"),
            ("doc", "mldr-retrieval-corpus", "corpus"),
        ),
        doc_chunk_size=10_000,
        approx_total_rows=10_400,
    ),
    TaskSpec(
        "jsts",
        "STS",
        "STSEvaluator",
        (("val", "jsts", "train"), ("test", "jsts", "test")),
        approx_total_rows=13_908,
        note="PI-authorized single-pass public JSTS evaluation; aggregate JSON only",
    ),
    TaskSpec(
        "japanese_sentiment_classification",
        "Classification",
        "ClassificationEvaluator",
        (
            ("train", "japanese_sentiment_classification", "train"),
            ("val", "japanese_sentiment_classification", "validation"),
            ("test", "japanese_sentiment_classification", "test"),
        ),
        approx_total_rows=14_060,
    ),
    TaskSpec(
        "massive_intent_classification",
        "Classification",
        "ClassificationEvaluator",
        (
            ("train", "massive_intent_classification", "train"),
            ("val", "massive_intent_classification", "validation"),
            ("test", "massive_intent_classification", "test"),
        ),
        approx_total_rows=16_521,
    ),
    TaskSpec(
        "massive_scenario_classification",
        "Classification",
        "ClassificationEvaluator",
        (
            ("train", "massive_scenario_classification", "train"),
            ("val", "massive_scenario_classification", "validation"),
            ("test", "massive_scenario_classification", "test"),
        ),
        approx_total_rows=16_521,
    ),
    TaskSpec(
        "jagovfaqs_22k",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "jagovfaqs_22k-query", "validation"),
            ("test_query", "jagovfaqs_22k-query", "test"),
            ("doc", "jagovfaqs_22k-corpus", "corpus"),
        ),
        doc_chunk_size=10_000,
        approx_total_rows=29_633,
    ),
    TaskSpec(
        "wrime_classification",
        "Classification",
        "ClassificationEvaluator",
        (
            ("train", "wrime_classification", "train"),
            ("val", "wrime_classification", "validation"),
            ("test", "wrime_classification", "test"),
        ),
        approx_total_rows=35_000,
    ),
    TaskSpec(
        "miracl_reranking",
        "Reranking",
        "RerankingEvaluator",
        (
            ("val_query", "miracl-reranking-query", "validation"),
            ("test_query", "miracl-reranking-query", "test"),
            ("doc", "miracl-reranking-corpus", "corpus"),
        ),
        approx_total_rows=39_028,
    ),
    TaskSpec(
        "jaqket",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "jaqket-query", "validation"),
            ("test_query", "jaqket-query", "test"),
            ("doc", "jaqket-corpus", "corpus"),
        ),
        doc_chunk_size=10_000,
        approx_total_rows=116_221,
    ),
    TaskSpec(
        "esci",
        "Reranking",
        "RerankingEvaluator",
        (
            ("val_query", "esci-query", "validation"),
            ("test_query", "esci-query", "test"),
            ("doc", "esci-corpus", "corpus"),
        ),
        approx_total_rows=155_995,
    ),
    TaskSpec(
        "amazon_review_classification",
        "Classification",
        "ClassificationEvaluator",
        (
            ("train", "amazon_review_classification", "train"),
            ("val", "amazon_review_classification", "validation"),
            ("test", "amazon_review_classification", "test"),
        ),
        approx_total_rows=210_000,
    ),
    TaskSpec(
        "jqara",
        "Reranking",
        "RerankingEvaluator",
        (
            ("val_query", "jqara-query", "validation"),
            ("test_query", "jqara-query", "test"),
            ("doc", "jqara-corpus", "corpus"),
        ),
        approx_total_rows=254_013,
    ),
    TaskSpec(
        "jacwir_retrieval",
        "Retrieval",
        "RetrievalEvaluator",
        (
            ("val_query", "jacwir-retrieval-query", "validation"),
            ("test_query", "jacwir-retrieval-query", "test"),
            ("doc", "jacwir-retrieval-corpus", "corpus"),
        ),
        doc_chunk_size=10_000,
        approx_total_rows=518_107,
    ),
    TaskSpec(
        "jacwir_reranking",
        "Reranking",
        "RerankingEvaluator",
        (
            ("val_query", "jacwir-reranking-query", "validation"),
            ("test_query", "jacwir-reranking-query", "test"),
            ("doc", "jacwir-reranking-corpus", "corpus"),
        ),
        approx_total_rows=518_107,
    ),
)

TASK_BY_NAME: dict[str, TaskSpec] = {t.name: t for t in PHASE_A_26_TASKS}


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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
        "platform": platform.platform(),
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


def _provenance_layer(task_name: str) -> str:
    if task_name in NON_WIKI_17_TASKS:
        return "non_wiki_17"
    if task_name in WIKI_RELATED_9_TASKS:
        return "wiki_related_9"
    return "unknown"


def _load_pinned_hf_split(
    hf_name: str,
    hf_split: str,
    hf_cache_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    import datasets

    ds = datasets.load_dataset(
        PINNED_HF_REPO,
        name=hf_name,
        split=hf_split,
        revision=PINNED_HF_REVISION,
        cache_dir=str(hf_cache_dir),
    )
    cache_files_meta = []
    for cf in getattr(ds, "cache_files", []) or []:
        fname = cf.get("filename") if isinstance(cf, dict) else None
        if fname and Path(fname).is_file():
            cache_files_meta.append({"filename": Path(fname).name, "sha256": file_sha256(Path(fname))})

    # Compute order-sensitive hash over primary text/id fields for provenance.
    text_samples: list[str] = []
    cols = list(ds.column_names)
    for row in ds:
        parts = [f"{c}={row[c]}" for c in cols if c in ("id", "docid", "qid", "text", "query", "sentence1", "sentence2")]
        text_samples.append("|".join(parts))

    from phase27.src.jmteb_colab_adapter import compute_ordered_input_sha256

    prov = {
        "hf_repo": PINNED_HF_REPO,
        "hf_revision": PINNED_HF_REVISION,
        "hf_name": hf_name,
        "hf_split": hf_split,
        "num_rows": len(ds),
        "columns": cols,
        "cache_files": cache_files_meta,
        "ordered_input_sha256": compute_ordered_input_sha256(text_samples),
    }
    return ds, prov


def _wrap_hf_dataset(base_cls: type, ds: Any, hf_name: str, hf_split: str, extra_attrs: dict[str, Any]) -> Any:
    """Instantiate an official JMTEB Hf*Dataset subclass using an already revision-pinned HF Dataset."""
    obj = object.__new__(base_cls)
    obj.path = PINNED_HF_REPO
    obj.name = hf_name
    obj.split = hf_split
    obj.dataset = ds
    for k, v in extra_attrs.items():
        setattr(obj, k, v)
    # Mirror official JMTEB Hf*Dataset.__init__ post-load normalization.
    if base_cls.__name__ in ("HfClusteringDataset", "HfClassificationDataset"):
        label_key = obj.label_key
        if not obj.dataset.features[label_key].dtype.startswith("int"):
            label_to_int = {label: i for i, label in enumerate(sorted(set(obj.dataset[label_key])))}
            obj.dataset = obj.dataset.map(lambda example: {label_key: label_to_int[example[label_key]]})
            obj.label_to_int = label_to_int
    if hasattr(obj, "_build_idx_docid_mapping"):
        obj._build_idx_docid_mapping()
    return obj


def build_pinned_evaluator(spec: TaskSpec, hf_cache_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Build official JMTEB evaluator backed strictly by PINNED_HF_REVISION datasets."""
    splits_prov: dict[str, Any] = {}
    loaded: dict[str, tuple[Any, str, str]] = {}
    for role, hf_name, hf_split in spec.hf_splits:
        ds, prov = _load_pinned_hf_split(hf_name, hf_split, hf_cache_dir)
        loaded[role] = (ds, hf_name, hf_split)
        splits_prov[role] = prov

    if spec.evaluator_type == "ClassificationEvaluator":
        from jmteb.evaluators.classification.data import HfClassificationDataset
        from jmteb.evaluators.classification.evaluator import ClassificationEvaluator

        attrs = {"text_key": "text", "label_key": "label"}
        ev = ClassificationEvaluator(
            train_dataset=_wrap_hf_dataset(HfClassificationDataset, *loaded["train"], attrs),
            val_dataset=_wrap_hf_dataset(HfClassificationDataset, *loaded["val"], attrs),
            test_dataset=_wrap_hf_dataset(HfClassificationDataset, *loaded["test"], attrs),
            log_predictions=False,
        )
        return ev, splits_prov

    if spec.evaluator_type == "ClusteringEvaluator":
        from jmteb.evaluators.clustering.data import HfClusteringDataset
        from jmteb.evaluators.clustering.evaluator import ClusteringEvaluator

        attrs = {"text_key": "text", "label_key": "label"}
        ev = ClusteringEvaluator(
            val_dataset=_wrap_hf_dataset(HfClusteringDataset, *loaded["val"], attrs),
            test_dataset=_wrap_hf_dataset(HfClusteringDataset, *loaded["test"], attrs),
            log_predictions=False,
        )
        return ev, splits_prov

    if spec.evaluator_type == "STSEvaluator":
        from jmteb.evaluators.sts.data import HfSTSDataset
        from jmteb.evaluators.sts.evaluator import STSEvaluator

        attrs = {"sentence1_key": "sentence1", "sentence2_key": "sentence2", "label_key": "label"}
        ev = STSEvaluator(
            val_dataset=_wrap_hf_dataset(HfSTSDataset, *loaded["val"], attrs),
            test_dataset=_wrap_hf_dataset(HfSTSDataset, *loaded["test"], attrs),
            log_predictions=False,
        )
        return ev, splits_prov

    if spec.evaluator_type == "RetrievalEvaluator":
        from jmteb.evaluators.retrieval.data import HfRetrievalDocDataset, HfRetrievalQueryDataset
        from jmteb.evaluators.retrieval.evaluator import RetrievalEvaluator
        from phase27.src.jmteb_colab_adapter import MODE_PREFIX_DOC, MODE_PREFIX_QUERY

        q_attrs = {"query_key": "query", "relevant_docs_key": "relevant_docs"}
        d_attrs = {"id_key": "docid", "text_key": "text"}
        doc_chunk_size = min(spec.doc_chunk_size, 10_000) if spec.doc_chunk_size is not None else 10_000
        ev = RetrievalEvaluator(
            val_query_dataset=_wrap_hf_dataset(HfRetrievalQueryDataset, *loaded["val_query"], q_attrs),
            test_query_dataset=_wrap_hf_dataset(HfRetrievalQueryDataset, *loaded["test_query"], q_attrs),
            doc_dataset=_wrap_hf_dataset(HfRetrievalDocDataset, *loaded["doc"], d_attrs),
            doc_chunk_size=doc_chunk_size,
            query_prefix=MODE_PREFIX_QUERY,
            doc_prefix=MODE_PREFIX_DOC,
            log_predictions=False,
        )
        return ev, splits_prov

    if spec.evaluator_type == "RerankingEvaluator":
        from jmteb.evaluators.reranking.data import HfRerankingDocDataset, HfRerankingQueryDataset
        from jmteb.evaluators.reranking.evaluator import RerankingEvaluator
        from phase27.src.jmteb_colab_adapter import MODE_PREFIX_DOC, MODE_PREFIX_QUERY

        q_attrs = {
            "query_key": "query",
            "retrieved_docs_key": "retrieved_docs",
            "relevance_scores_key": "relevance_scores",
        }
        d_attrs = {"id_key": "docid", "text_key": "text"}
        ev = RerankingEvaluator(
            val_query_dataset=_wrap_hf_dataset(HfRerankingQueryDataset, *loaded["val_query"], q_attrs),
            test_query_dataset=_wrap_hf_dataset(HfRerankingQueryDataset, *loaded["test_query"], q_attrs),
            doc_dataset=_wrap_hf_dataset(HfRerankingDocDataset, *loaded["doc"], d_attrs),
            query_prefix=MODE_PREFIX_QUERY,
            doc_prefix=MODE_PREFIX_DOC,
            log_predictions=False,
        )
        return ev, splits_prov

    raise ValueError(f"Unsupported evaluator_type: {spec.evaluator_type}")


def _is_valid_task_result(data: dict[str, Any], expected_bundle_sha: str) -> bool:
    try:
        val = float(data["metric_value"])
    except Exception:
        return False
    if math.isnan(val) or math.isinf(val):
        return False
    if data.get("bundle_manifest_sha256") != expected_bundle_sha:
        return False
    if data.get("hf_dataset_revision") != PINNED_HF_REVISION:
        return False
    return True


def build_phase_a_summary(
    tasks_dir: Path,
    *,
    bundle_manifest_sha256: str,
    jmteb_prov: dict[str, Any],
    profile: str,
    infer_dtype: str,
) -> dict[str, Any]:
    task_results: dict[str, dict[str, Any]] = {}
    for spec in PHASE_A_26_TASKS:
        tpath = tasks_dir / f"{spec.name}.json"
        if tpath.is_file():
            data = json.loads(tpath.read_text(encoding="utf-8"))
            if _is_valid_task_result(data, bundle_manifest_sha256):
                task_results[spec.name] = data

    cat_tasks: dict[str, list[str]] = defaultdict(list)
    for spec in PHASE_A_26_TASKS:
        cat_tasks[spec.category].append(spec.name)

    complete = len(task_results) == len(PHASE_A_26_TASKS)
    cat_avgs: dict[str, float | None] = {}
    for cat in CATEGORY_ORDER:
        names = cat_tasks[cat]
        vals = [float(task_results[n]["metric_value"]) for n in names if n in task_results]
        cat_avgs[cat] = (sum(vals) / len(vals)) if len(vals) == len(names) else None

    task_macro = (
        sum(float(task_results[s.name]["metric_value"]) for s in PHASE_A_26_TASKS) / len(PHASE_A_26_TASKS)
        if complete
        else None
    )
    cat_macro = (
        sum(cat_avgs[c] for c in CATEGORY_ORDER if cat_avgs[c] is not None) / len(CATEGORY_ORDER)
        if complete and all(cat_avgs[c] is not None for c in CATEGORY_ORDER)
        else None
    )

    def _layer_summary(layer_names: frozenset[str]) -> dict[str, Any]:
        done = [n for n in layer_names if n in task_results]
        is_full = len(done) == len(layer_names)
        return {
            "completed": len(done),
            "expected": len(layer_names),
            "mean": (sum(float(task_results[n]["metric_value"]) for n in done) / len(done)) if is_full else None,
        }

    total_elapsed = sum(float(r.get("elapsed_sec", 0.0)) for r in task_results.values())
    total_texts = sum(int(r.get("encode_stats", {}).get("total_texts", 0)) for r in task_results.values())
    total_bytes = sum(int(r.get("encode_stats", {}).get("sum_consumed_bytes", 0)) for r in task_results.values())

    return {
        "schema_version": 1,
        "run_id": "phase27_diag_jmteb26_colab_a",
        "status": "complete" if complete else "incomplete",
        "model_id": "P27_Full_s22",
        "seed": 22,
        "profile": profile,
        "infer_dtype": infer_dtype,
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "hf_repo": PINNED_HF_REPO,
        "hf_dataset_revision": PINNED_HF_REVISION,
        "jmteb_evaluator": jmteb_prov,
        "completed_tasks": len(task_results),
        "expected_tasks": len(PHASE_A_26_TASKS),
        "missing_tasks": [s.name for s in PHASE_A_26_TASKS if s.name not in task_results],
        "task_macro_average_26": task_macro,
        "category_macro_average_5": cat_macro,
        "category_averages": cat_avgs,
        "provenance_layers": {
            "non_wiki_17": _layer_summary(NON_WIKI_17_TASKS),
            "wiki_related_9": _layer_summary(WIKI_RELATED_9_TASKS),
        },
        "throughput_summary": {
            "total_elapsed_sec": round(total_elapsed, 3),
            "total_texts": total_texts,
            "total_consumed_bytes": total_bytes,
            "items_per_sec": round(total_texts / total_elapsed, 2) if total_elapsed > 0 else None,
            "mb_per_sec": round((total_bytes / (1024**2)) / total_elapsed, 3) if total_elapsed > 0 else None,
        },
        "tasks": {
            s.name: {
                "category": s.category,
                "provenance_layer": _provenance_layer(s.name),
                "metric_name": task_results[s.name]["metric_name"],
                "metric_value": task_results[s.name]["metric_value"],
                "elapsed_sec": task_results[s.name]["elapsed_sec"],
                "encode_stats": task_results[s.name].get("encode_stats", {}),
                "note": s.note,
            }
            for s in PHASE_A_26_TASKS
            if s.name in task_results
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JMTEB v1 Phase A (26 tasks) for P27_Full_s22.")
    parser.add_argument("--bundle-dir", type=Path, required=True, help="Directory containing bundle_manifest.json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Persistent output directory (e.g. Google Drive).")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Persistent cache dir (HF + embedding shards).")
    parser.add_argument("--jmteb-src", type=Path, required=True, help="Path to pinned sbintuitions/JMTEB/src.")
    parser.add_argument("--profile", type=str, default="unbounded", choices=["unbounded", "deploy_8k", "extrap_16k"])
    parser.add_argument("--infer-dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--max-gpu-hours", type=float, default=3.0)
    parser.add_argument("--tasks", type=str, nargs="*", default=None, help="Optional subset of task names.")
    parser.add_argument("--overwrite-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Verify bundle, JMTEB commit, tasks, and preflight only.")
    args = parser.parse_args()

    # Safety guard: refuse to touch local phase19_5/.hf_cache.
    if "phase19_5" in str(args.cache_dir.resolve()) and ".hf_cache" in str(args.cache_dir.resolve()):
        raise RuntimeError("Refusing to use sealed local phase19_5/.hf_cache")

    os.environ["JMTEB_SRC_DIR"] = str(args.jmteb_src.resolve())
    from phase27.src.jmteb_colab_adapter import (
        CacheKeyContext,
        Phase27JMTEBEmbedder,
        ensure_jmteb_importable,
    )

    ensure_jmteb_importable(args.jmteb_src)
    jmteb_repo = args.jmteb_src.parent
    jmteb_prov = _git_provenance(jmteb_repo)
    if jmteb_prov["commit"] is not None and jmteb_prov["commit"] != PINNED_JMTEB_COMMIT:
        raise RuntimeError(
            f"JMTEB commit mismatch: {jmteb_prov['commit']} != expected {PINNED_JMTEB_COMMIT}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_inference_bundle(args.bundle_dir, device=device)

    selected_tasks = (
        [TASK_BY_NAME[name] for name in args.tasks] if args.tasks else list(PHASE_A_26_TASKS)
    )
    if len(NON_WIKI_17_TASKS | WIKI_RELATED_9_TASKS) != 26 or (NON_WIKI_17_TASKS & WIKI_RELATED_9_TASKS):
        raise RuntimeError("Provenance layer partition invariant failed")

    preflight = _preflight_snapshot(args.out_dir, args.cache_dir)
    if args.dry_run:
        report = {
            "dry_run": True,
            "bundle_manifest_sha256": loaded.manifest_sha256,
            "profile": args.profile,
            "infer_dtype": args.infer_dtype,
            "device": str(device),
            "jmteb_evaluator": jmteb_prov,
            "selected_task_count": len(selected_tasks),
            "preflight": preflight,
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    tasks_dir = args.out_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = args.cache_dir / "hf_datasets"
    emb_cache_root = args.cache_dir / "embeddings_shards"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache_root.mkdir(parents=True, exist_ok=True)

    run_manifest_path = args.out_dir / "run_manifest_phase_a.json"
    _atomic_write_json(
        run_manifest_path,
        {
            "run_id": "phase27_diag_jmteb26_colab_a",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "bundle_manifest_sha256": loaded.manifest_sha256,
            "profile": args.profile,
            "infer_dtype": args.infer_dtype,
            "hf_repo": PINNED_HF_REPO,
            "hf_dataset_revision": PINNED_HF_REVISION,
            "jmteb_evaluator": jmteb_prov,
            "preflight": preflight,
            "max_gpu_hours": args.max_gpu_hours,
        },
    )

    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ctx = CacheKeyContext(
        bundle_sha256=loaded.manifest_sha256,
        code_git_diff_sha256=code_hash,
        hf_dataset_revision=PINNED_HF_REVISION,
    )
    embedder = Phase27JMTEBEmbedder(
        loaded.embedder,
        profile=args.profile,
        infer_dtype=args.infer_dtype,
        cache_context=ctx,
    )

    budget_sec = args.max_gpu_hours * 3600.0
    for idx, spec in enumerate(selected_tasks, 1):
        out_path = tasks_dir / f"{spec.name}.json"
        if out_path.is_file() and not args.overwrite_results:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if _is_valid_task_result(existing, loaded.manifest_sha256):
                print(f"[{idx:02d}/{len(selected_tasks):02d}] SKIP (verified): {spec.name}", flush=True)
                continue

        # Check cumulative elapsed time before starting next task.
        prior_summary = build_phase_a_summary(
            tasks_dir,
            bundle_manifest_sha256=loaded.manifest_sha256,
            jmteb_prov=jmteb_prov,
            profile=args.profile,
            infer_dtype=args.infer_dtype,
        )
        used_sec = float(prior_summary["throughput_summary"]["total_elapsed_sec"])
        if used_sec >= budget_sec:
            print(
                f"STOP: cumulative GPU time {used_sec:.1f}s reached budget {budget_sec:.1f}s ({args.max_gpu_hours}h).",
                flush=True,
            )
            break

        print(f"[{idx:02d}/{len(selected_tasks):02d}] START {spec.name} ({spec.category}, ~{spec.approx_total_rows} rows)", flush=True)
        embedder.reset_stats()
        t0 = time.perf_counter()
        evaluator, splits_prov = build_pinned_evaluator(spec, hf_cache_dir)
        task_cache_dir = emb_cache_root / spec.name
        task_cache_dir.mkdir(parents=True, exist_ok=True)
        eval_res = evaluator(embedder, cache_dir=task_cache_dir)
        elapsed = time.perf_counter() - t0

        metric_val = float(eval_res.metric_value)
        if math.isnan(metric_val) or math.isinf(metric_val):
            raise RuntimeError(f"Non-finite metric value for {spec.name}: {metric_val}")

        payload = {
            "task_name": spec.name,
            "category": spec.category,
            "provenance_layer": _provenance_layer(spec.name),
            "metric_name": eval_res.metric_name,
            "metric_value": metric_val,
            "details": eval_res.details,
            "elapsed_sec": round(elapsed, 3),
            "encode_stats": embedder.get_stats(),
            "splits_provenance": splits_prov,
            "bundle_manifest_sha256": loaded.manifest_sha256,
            "hf_dataset_revision": PINNED_HF_REVISION,
            "profile": args.profile,
            "infer_dtype": args.infer_dtype,
            "note": spec.note,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        _atomic_write_json(out_path, payload)
        print(
            f"[{idx:02d}/{len(selected_tasks):02d}] DONE  {spec.name}: "
            f"{eval_res.metric_name}={metric_val:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

        # Refresh progressive summary after every task.
        summary = build_phase_a_summary(
            tasks_dir,
            bundle_manifest_sha256=loaded.manifest_sha256,
            jmteb_prov=jmteb_prov,
            profile=args.profile,
            infer_dtype=args.infer_dtype,
        )
        _atomic_write_json(args.out_dir / "phase_a_26_summary.json", summary)

        del evaluator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final_summary = build_phase_a_summary(
        tasks_dir,
        bundle_manifest_sha256=loaded.manifest_sha256,
        jmteb_prov=jmteb_prov,
        profile=args.profile,
        infer_dtype=args.infer_dtype,
    )
    _atomic_write_json(args.out_dir / "phase_a_26_summary.json", final_summary)
    print(
        json.dumps(
            {
                "status": final_summary["status"],
                "completed_tasks": final_summary["completed_tasks"],
                "task_macro_average_26": final_summary["task_macro_average_26"],
                "category_macro_average_5": final_summary["category_macro_average_5"],
                "total_elapsed_sec": final_summary["throughput_summary"]["total_elapsed_sec"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
