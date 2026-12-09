"""CLI inference entrypoint for Miidu-Embedding-v0.1."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from miidu_embedding import DEFAULT_WEIGHTS_DIR, PROFILE_MAX_BYTES, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="UTF-8 text string to embed.")
    source.add_argument("--file", type=Path, help="Embed one complete UTF-8 text file.")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help="Directory containing manifest.json and kaname/saguru/tabanu weights (default: ./huggingface).",
    )
    parser.add_argument("--mode", choices=("sym", "query", "doc"), default="sym")
    parser.add_argument("--profile", choices=tuple(PROFILE_MAX_BYTES), default="unbounded")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    if args.dtype == "bf16" and (
        args.device != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        parser.error("--dtype bf16 requires a BF16-capable CUDA device.")

    text = args.file.read_bytes() if args.file is not None else args.text
    model = load_model(args.weights_dir, device=args.device)
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.dtype == "bf16"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        embeddings, diagnostics = model.forward_texts(
            [text], mode=args.mode, profile=args.profile, return_aux=True
        )

    output = {
        "model": "Miidu-Embedding-v0.1",
        "mode": args.mode,
        "profile": args.profile,
        "device": args.device,
        "dtype": args.dtype,
        "input_bytes": diagnostics.raw_bytes[0],
        "consumed_bytes": diagnostics.consumed_bytes[0],
        "embedding_dim": int(embeddings.shape[-1]),
        "embedding": embeddings[0].float().cpu().tolist(),
    }
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
