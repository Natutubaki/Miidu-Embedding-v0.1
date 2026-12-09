"""Train one adopted Phase 27C Stage 2 dual-stream condition."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "experiments"), str(Path(__file__).resolve().parent)]

import torch
from torch.nn.functional import normalize

from phase20.src.dataset import LongTextRecord, read_jsonl
from phase20.src.lock_ledger import file_sha256
from phase20.src.train_p20 import FrozenChunkCache, build_frozen_chunk_cache, forward_from_frozen_cache, set_seed
from phase22.data import build_stream_batches, save_torch, write_json
from phase22.train import distillation_loss, retrieval_loss, schedule_lr
from phase25.models import merge_lora
from phase27.src.dataset import compact_norm, normal_form
from train_stage27b import load_candidate


PHASE = ROOT / "experiments/phase27"
RESULTS = PHASE / "results/stage27c"
TRAIN = PHASE / "data/train"
WIKI = ROOT / "experiments/phase20/data"
SEED = 11
DEVICE = torch.device("cuda")
MODEL_WIDTH = 768


@dataclass(frozen=True)
class Recipe:
    source: str
    wiring: str
    updates: int = 960
    bank: str = "wiki"
    temperature: float = 0.05
    aux: float = 10.0
    prefix: str = "none"
    needs_alternate: bool = False


RECIPES = {
    "W2_C1_wiki_sym": Recipe("wiki", "sym"),
    "W2_C2_wiki_aligned": Recipe("wiki", "aligned"),
    "W2_C3_mix_sym": Recipe("mix", "sym"),
    "W2_C4_mix_aligned": Recipe("mix", "aligned"),
    "W2_E1_mixbank": Recipe("mix", "aligned", bank="mix"),
    "W2_E2_mix40k_1920": Recipe("full_mix", "aligned", updates=1920, bank="mix"),
    "W2_E3_official_doc": Recipe("mix", "aligned", prefix="official_doc"),
    "W2_E4_tau007": Recipe("mix", "aligned", temperature=0.07),
    "W2_E5_aux15": Recipe("mix", "aligned", aux=15.0),
    "W2_E6_mshort_alt": Recipe("mix", "aligned", needs_alternate=True),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sample_indices(count: int, size: int, offset: int) -> list[int]:
    return sorted(random.Random(SEED + offset).sample(range(count), size))


def make_batches(articles: list[str], query: list[str], docs: list[str], cycle: int, *, q2d: bool,
                 seed: int = SEED) -> list[list[int]]:
    groups: dict[str, int] = {}
    texts: dict[str, int] = {}
    metadata = {"article": torch.tensor([groups.setdefault(article, len(groups)) for article in articles])}
    doc_ids = torch.tensor([texts.setdefault(normal_form(text), len(texts)) for text in docs])
    if q2d:
        metadata["query_norm"] = torch.tensor([texts.setdefault(normal_form(text), len(texts)) for text in query])
        metadata["doc_norm"] = doc_ids
        stream = "q2d"
    else:
        metadata["normal"] = doc_ids
        stream = "main"
    batches = build_stream_batches({stream: metadata}, stream, seed, cycle)
    if any(len(batch) != 64 for batch in batches):
        raise RuntimeError(f"The {stream} stream could not form full, collision-free batches of 64")
    return batches


def load_pairs(source: str) -> tuple[Path, list[dict]]:
    wiki = source == "wiki"
    path = WIKI / "train_p20_q2d.jsonl" if wiki else TRAIN / "train_p27_nonwiki_long_q2d.jsonl"
    data = read_jsonl(path)
    rows = [
        {"id": row["pair_id"], "article": row["article_id" if wiki else "parent_doc_id"],
         "query": row["query_text" if wiki else "query"], "doc": row["doc_text" if wiki else "doc"]}
        for row in data
    ]
    if len(rows) != 20_480 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected {source} Q2D inventory")
    if not all(0 < len(row["query"].encode("utf-8")) <= 1024 < len(row["doc"].encode("utf-8")) <= 8192 for row in rows):
        raise ValueError(f"{source} Q2D length does not match model wiring")
    return path, rows


def load_negative_bank(kind: str) -> list[tuple[str, str]]:
    raw_wiki = read_jsonl(WIKI / "train_p20_main.jsonl")
    wiki, seen = [], set()
    for row in sorted(raw_wiki, key=lambda row: row["sample_id"]):
        text = row["text"]
        if len(text.encode("utf-8")) <= 1024 and (norm := normal_form(text)) and norm not in seen:
            seen.add(norm)
            wiki.append((row["article_id"], text))
    if len(wiki) != 11_840:
        raise ValueError("Unexpected inherited Wiki short bank size")
    if kind == "wiki":
        return wiki
    path = TRAIN / "train_p27_nonwiki_short_bank.jsonl"
    nonwiki = read_jsonl(path)
    if len(nonwiki) != 12_000:
        raise ValueError("Unexpected non-Wiki short bank size")
    return [wiki[i] for i in sample_indices(len(wiki), 5920, 220)] + [
        (nonwiki[i]["parent_doc_id"], nonwiki[i]["text"]) for i in sample_indices(len(nonwiki), 5920, 221)
    ]


@torch.inference_mode()
def bank_and_query(short, wiring: str, pairs: list[dict], bank: list[tuple[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
    def encode(texts: list[str], mode: str) -> torch.Tensor:
        raw = [text.encode("utf-8") for text in texts]
        if not all(0 < len(text) <= 1024 for text in raw):
            raise ValueError("The short training route received an out-of-range input")
        chunks = []
        for start in range(0, len(raw), 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                chunks.append(short.forward_texts(raw[start:start + 16], mode=mode).float())
        return normalize(torch.cat(chunks), dim=-1)

    query_mode, bank_mode = ("query", "doc") if wiring == "aligned" else ("sym", "sym")
    return encode([row["query"] for row in pairs], query_mode), encode([row[1] for row in bank], bank_mode)


def random_negative_indices(pairs: list[dict], bank: list[tuple[str, str]], seed: int = SEED) -> torch.Tensor:
    """Keep candidate identities fixed across wiring changes."""
    mapping: dict[str, int] = {}

    def mapped(values: list[str]) -> torch.Tensor:
        return torch.tensor([mapping.setdefault(value, len(mapping)) for value in values], device=DEVICE)

    bank_article = mapped([row[0] for row in bank])
    bank_text = mapped([normal_form(row[1]) for row in bank])
    bank_compact = mapped([compact_norm(row[1]) for row in bank])
    article = mapped([row["article"] for row in pairs])
    q_text, d_text = (mapped([normal_form(row[role]) for row in pairs]) for role in ("query", "doc"))
    q_compact, d_compact = (mapped([compact_norm(row[role]) for row in pairs]) for role in ("query", "doc"))
    generator = torch.Generator(device=DEVICE).manual_seed(seed + 2100)
    output = []
    for start in range(0, len(pairs), 256):
        rows = slice(start, start + 256)
        valid = ((article[rows, None] != bank_article) & (q_text[rows, None] != bank_text)
                 & (d_text[rows, None] != bank_text) & (q_compact[rows, None] != bank_compact)
                 & (d_compact[rows, None] != bank_compact))
        if int(valid.sum(dim=1).min()) < 64:
            raise ValueError("Fewer than 64 legal short negatives")
        scores = torch.rand(valid.shape, device=DEVICE, generator=generator).masked_fill(~valid, -torch.inf)
        output.append(scores.argsort(dim=1, descending=True, stable=True)[:, :64])
    return torch.cat(output)


def q2d_chunk_cache(encoder, source: str, path: Path, rows: list[dict], base_sha: str, seed: int = SEED):
    identity = {"base_sha256": base_sha, "q2d_source_sha256": file_sha256(path), "pack_mode": "fixed_1024",
                "bf16": True, "need_pooled": True, "max_chunk_items": 32, "max_chunk_bytes_per_call": 16384,
                "code_sha256": file_sha256(ROOT / "experiments/phase20/src/train_p20.py")}
    destination = RESULTS / "chunk_cache" / f"seed{seed}_{source}_q2d.pt"
    if destination.exists():
        payload = torch.load(destination, map_location="cpu", weights_only=False)
        if payload["identity"] != identity:
            raise ValueError(f"Frozen Q2D cache identity mismatch: {destination.name}")
        return payload["cache"]
    docs = [
        LongTextRecord(row["id"], row["article"], row["doc"], raw, None, "", "train", len(raw))
        for row in rows for raw in [row["doc"].encode("utf-8")]
    ]
    cache = build_frozen_chunk_cache(
        encoder, docs, pack_mode="fixed_1024", need_pooled=True, max_chunk_items=32,
        max_chunk_bytes_per_call=16384, device=DEVICE, bf16=True,
    )
    save_torch(destination, {"identity": identity, "cache": cache})
    return cache


def q2d_teacher(source: str, prefix: str, rows: list[dict]) -> torch.Tensor:
    from cache_stage27c_teacher import load_q2d_doc_targets

    path = RESULTS / "teacher_cache" / f"train_{source}_q2d_{prefix}.pt"
    values = load_q2d_doc_targets(source, prefix, path, [row["id"] for row in rows])
    if values.shape != (len(rows), MODEL_WIDTH) or not values.isfinite().all():
        raise ValueError("Stage 2 Q2D teacher inventory or shape mismatch")
    return normalize(values.to(device=DEVICE, dtype=torch.float32), dim=1)


def main_sources() -> dict[str, list[dict]]:
    wiki = read_jsonl(WIKI / "train_p20_main.jsonl")
    nonwiki = read_jsonl(TRAIN / "train_p27_nonwiki_long_main.jsonl")
    return {
        "wiki": [{"id": row["sample_id"], "article": row["article_id"], "text": row["text"]}
                 for row in wiki if len(row["text"].encode("utf-8")) > 1024],
        "nonwiki": [{"id": row["doc_id"], "article": row["parent_doc_id"], "text": row["text"]} for row in nonwiki],
    }


def auxiliary_stream(stage1_identity: dict, seed: int = SEED):
    from cache_stage27c_teacher import load_main_targets
    from train_stage27c_stage1 import cache_indices, load_feature_cache

    sources = main_sources()
    master = load_feature_cache(seed=seed)[0]
    selected = stage1_identity["selected_rows"]
    rows_by_id = {source: {row["id"]: row for row in rows} for source, rows in sources.items()}
    vector_positions = {source: {row["id"]: index for index, row in enumerate(rows)} for source, rows in sources.items()}
    ids_by_source = {
        source: [item["row_id"] for item in selected if item["source"] == source]
        for source in sources
    }
    full_target = {
        source: load_main_targets(source, [row["id"] for row in rows])
        for source, rows in sources.items() if ids_by_source[source]
    }
    positions = {
        source: dict(zip(ids, cache_indices(source, ids, seed=seed), strict=True))
        for source, ids in ids_by_source.items() if ids
    }
    rows = [rows_by_id[item["source"]][item["row_id"]] for item in selected]
    indices = [positions[item["source"]][item["row_id"]] for item in selected]
    target = normalize(torch.stack([
        full_target[item["source"]][vector_positions[item["source"]][item["row_id"]]] for item in selected
    ]).to(device=DEVICE, dtype=torch.float32), dim=1)
    articles = [row["article"] for row in rows]
    texts = [row["text"] for row in rows]
    return master, indices, target, articles, texts


def fit(name: str, stage1_checkpoint: Path, short_checkpoint: Path, seed: int = SEED) -> dict:
    from train_stage27c_stage1 import load_candidate as load_stage1

    recipe = RECIPES[name]
    stage1 = torch.load(stage1_checkpoint, map_location="cpu", weights_only=True)
    short_state = torch.load(short_checkpoint, map_location="cpu", weights_only=True)
    if stage1["identity"]["seed"] != seed or short_state["identity"]["seed"] != seed:
        raise ValueError("The Stage 1 and short checkpoint must use the same independent seed")
    base_sha = short_state["identity"]["base"]["checkpoint_sha256"]
    identity = {
        "stage": "27C-2" if seed == SEED else "27D", "condition_id": name, "recipe": asdict(recipe), "seed": seed,
        "stage1_sha256": file_sha256(stage1_checkpoint),
        "evaluation_short_sha256": file_sha256(short_checkpoint),
        "short_condition": short_state["identity"]["condition"],
        "train_short_wiring": recipe.wiring, "eval_short_wiring": "aligned",
        "base_sha256": base_sha, "test_unlocked": False,
        "plan_sha256": file_sha256(PHASE / "Plan.md"),
        "code_sha256": file_sha256(Path(__file__)),
    }
    output = RESULTS if seed == SEED else RESULTS.parent / "stage27d"
    destination = output / "stage2_checkpoints" / f"seed{seed}_{name}.pt"
    receipt_path = output / "stage2_training" / (f"{name}.json" if seed == SEED else f"seed{seed}_{name}.json")
    if receipt_path.exists():
        existing = read_json(receipt_path)
        if existing["identity"] != identity or file_sha256(destination) != existing["checkpoint_sha256"]:
            raise ValueError("Completed Stage 2 candidate provenance mismatch")
        return existing
    set_seed(seed)
    model = load_stage1(stage1_checkpoint, device=DEVICE)
    if seed == SEED:
        live_short = load_candidate(short_checkpoint, "cpu")
    else:
        from train_stage27d_short import load_candidate as load_independent_short
        live_short = load_independent_short(short_checkpoint, "cpu")
    short = merge_lora(live_short).to(DEVICE).eval()
    aux_cache, aux_ids, aux_teacher, aux_articles, aux_texts = auxiliary_stream(stage1["identity"], seed)
    sources = ("wiki",) if recipe.source == "wiki" else ("wiki", "nonwiki")
    pairs, q2d_entries, teachers = [], [], []
    for source, offset in zip(sources, (400, 401)):
        path, rows = load_pairs(source)
        cache = q2d_chunk_cache(model.encoder, source, path, rows, base_sha, seed)
        teacher = q2d_teacher(source, recipe.prefix, rows)
        selected = sample_indices(len(rows), 10240, offset) if recipe.source == "mix" else list(range(len(rows)))
        pairs.extend(rows[i] for i in selected)
        q2d_entries.extend(cache.entries[i] for i in selected)
        teachers.append(teacher[selected])
    q2d_cache = FrozenChunkCache("fixed_1024", True, q2d_entries)
    q2d_target = torch.cat(teachers)
    q_articles = [row["article"] for row in pairs]
    q_batches = [
        batch for cycle in range(3)
        for batch in make_batches(q_articles, [row["query"] for row in pairs],
                                  [row["doc"] for row in pairs], cycle, q2d=True, seed=seed)
    ]
    if len(q_batches) != recipe.updates:
        raise ValueError("Stage 2 schedule differs from the frozen update count")
    aux_batches, cycle = [], 0
    while len(aux_batches) < recipe.updates:
        aux_batches.extend(make_batches(aux_articles, [], aux_texts, cycle, q2d=False, seed=seed))
        cycle += 1
    bank = load_negative_bank(recipe.bank)
    queries, bank_vectors = bank_and_query(short, recipe.wiring, pairs, bank)
    negative_ids = random_negative_indices(pairs, bank, seed)
    del short
    set_seed(seed)
    model.wrapper.train()
    model.encoder.eval()
    optimizer = torch.optim.AdamW(model.wrapper.parameters(), lr=1e-4, weight_decay=.01, fused=True)
    trace = []
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step, (q_ids, a_ids) in enumerate(zip(q_batches, aux_batches[:recipe.updates], strict=True), start=1):
        optimizer.param_groups[0]["lr"] = schedule_lr(step, recipe.updates, 1e-4)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            docs = forward_from_frozen_cache(model, q2d_cache, q_ids, DEVICE)
            aux = forward_from_frozen_cache(model, aux_cache, [aux_ids[i] for i in a_ids], DEVICE)
        negatives = bank_vectors[negative_ids[q_ids]]
        ret = retrieval_loss(docs, queries[q_ids], negatives, recipe.temperature)
        q_dist = distillation_loss(docs, q2d_target[q_ids], [q_articles[i] for i in q_ids])
        main_dist = distillation_loss(aux, aux_teacher[a_ids], [aux_articles[i] for i in a_ids])
        total = ret + 5.0 * q_dist + recipe.aux * main_dist
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.wrapper.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (1, recipe.updates) or step % 160 == 0:
            trace.append({"step": step, "seconds": time.monotonic() - started, "loss": float(total.detach())})
            print(f"{name} {step}/{recipe.updates} {trace[-1]}", flush=True)
    if any(parameter.requires_grad or parameter.grad is not None for parameter in model.encoder.parameters()):
        raise RuntimeError("The frozen symmetric chunk encoder acquired gradients")
    save_torch(destination, {"identity": identity, "wrapper": model.wrapper.cpu().state_dict()})
    report = {
        "identity": identity, "checkpoint_sha256": file_sha256(destination), "trace": trace,
        "q2d_presentations": recipe.updates * 64, "q2d_distillation_weight": 5.0,
        "q2d_available_pairs": len(pairs), "aux_presentations": recipe.updates * 64,
        "bank_rows": len(bank), "bank_mix_counts": [5920, 5920] if recipe.bank == "mix" else [len(bank), 0],
        "peak_cuda_allocated": torch.cuda.max_memory_allocated(),
    }
    write_json(receipt_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=RECIPES)
    parser.add_argument("--stage1", required=True, type=Path)
    parser.add_argument("--short", required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=(11, 22, 33), default=SEED)
    args = parser.parse_args()
    torch.set_num_threads(6)
    print(json.dumps(fit(args.condition, args.stage1, args.short, args.seed), indent=2))


if __name__ == "__main__":
    main()
