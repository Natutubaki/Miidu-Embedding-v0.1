"""Verified safetensors loader for Miidu-Embedding-v0.1 (Kaname / Saguru / Tabanu)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

from miidu_embedding.kaname.encoder_b2_biattn import B2Config, B2Encoder
from miidu_embedding.kaname.hierarchical_encoder import assert_strictly_table_free
from miidu_embedding.model import (
    Phase27UnifiedEmbedder as MiiduUnifiedEmbedder,
    build_phase27_long_encoder as build_tabanu_encoder,
    build_trainable_short_encoder as build_saguru_encoder,
)
from miidu_embedding.saguru.merge import merge_lora


@dataclass(frozen=True)
class LoadedMiiduBundle:
    """Assembled Miidu-Embedding-v0.1 model and its verified manifest."""

    embedder: MiiduUnifiedEmbedder
    manifest: dict[str, Any]
    manifest_sha256: str


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_miidu_bundle(
    weights_dir: Path,
    *,
    device: str = "cpu",
) -> LoadedMiiduBundle:
    """Verify SHA-256 checksums in manifest.json and assemble Kaname + Saguru + Tabanu."""
    weights_dir = Path(weights_dir).resolve()
    manifest_path = weights_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {weights_dir}")

    manifest_sha256 = file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    weights_spec = manifest["weights"]

    paths: dict[str, Path] = {}
    for key in ("kaname", "saguru", "tabanu"):
        spec = weights_spec[key]
        p = weights_dir / spec["file"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing weight file for {key}: {p}")
        actual = file_sha256(p)
        if actual.lower() != spec["sha256"].lower():
            raise ValueError(f"SHA-256 mismatch for {key} ({p.name}): {actual} != {spec['sha256']}")
        paths[key] = p

    kaname_state = load_file(str(paths["kaname"]), device="cpu")
    saguru_trainable = load_file(str(paths["saguru"]), device="cpu")
    tabanu_wrapper = load_file(str(paths["tabanu"]), device="cpu")

    # 1. Build Kaname (base encoder)
    base_encoder = B2Encoder(B2Config(**manifest["kaname_config"]))
    base_encoder.load_state_dict(kaname_state, strict=True)
    assert_strictly_table_free(base_encoder)

    # 2. Build Saguru (short retrieval LoRA) and statically merge into base
    lora_rank = int(manifest.get("lora_rank", 16))
    saguru_model = build_saguru_encoder(rank=lora_rank, base_encoder=base_encoder)
    saguru_state = saguru_model.state_dict()
    for k, v in saguru_trainable.items():
        if k not in saguru_state:
            raise KeyError(f"Unexpected Saguru parameter key: {k}")
        saguru_state[k] = v
    saguru_model.load_state_dict(saguru_state, strict=True)
    merged_short = merge_lora(saguru_model)
    assert_strictly_table_free(merged_short)

    # 3. Build Tabanu (long-document wrapper)
    tabanu_encoder = build_tabanu_encoder(base_encoder=base_encoder)
    tabanu_encoder.wrapper.load_state_dict(tabanu_wrapper, strict=True)
    assert_strictly_table_free(tabanu_encoder)

    # 4. Assemble unified embedder
    embedder = MiiduUnifiedEmbedder(
        merged_short,
        tabanu_encoder,
        long_query_rule=manifest.get("long_query_rule", "w_long"),
    )
    embedder.to(device)
    embedder.eval()
    return LoadedMiiduBundle(
        embedder=embedder,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
    )
