"""Miidu-Embedding-v0.1: Tokenizer-free Japanese text embedding model (Kaname / Saguru / Tabanu)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from miidu_embedding.bundle import LoadedMiiduBundle, load_miidu_bundle
from miidu_embedding.model import (
    PROFILE_MAX_BYTES,
    Phase27EncodeDiagnostics as MiiduEncodeDiagnostics,
    Phase27UnifiedEmbedder as MiiduUnifiedEmbedder,
)

__version__ = "0.1.0"
_REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_DIR = (
    _REPO_DIR / "weights"
    if (_REPO_DIR / "weights").is_dir()
    else _REPO_DIR.parent / "huggingface"
)


def load_model(
    weights_dir: Union[str, Path, None] = None,
    *,
    device: str = "cpu",
) -> MiiduUnifiedEmbedder:
    """Verify SHA-256 checksums and load the assembled eval-mode Miidu-Embedding-v0.1 model.

    Args:
        weights_dir: Directory containing `manifest.json`, `Miidu-Kaname-v0.1.pt`, `Miidu-Saguru-v0.1.pt`, and `Miidu-Tabanu-v0.1.pt`.
            Defaults to the repository's `huggingface/` directory.
        device: Target PyTorch device (`"cpu"` or `"cuda"`).

    Returns:
        An eval-mode `MiiduUnifiedEmbedder` instance.
    """
    target_dir = Path(weights_dir) if weights_dir is not None else DEFAULT_WEIGHTS_DIR
    return load_miidu_bundle(target_dir, device=device).embedder


__all__ = [
    "__version__",
    "DEFAULT_WEIGHTS_DIR",
    "PROFILE_MAX_BYTES",
    "LoadedMiiduBundle",
    "MiiduEncodeDiagnostics",
    "MiiduUnifiedEmbedder",
    "load_miidu_bundle",
    "load_model",
]
