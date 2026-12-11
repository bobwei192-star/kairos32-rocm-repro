"""Smoke-test the official-contract Qwen3.5-9B text encoder on GPU.

Loads checkpoints/Qwen3.5-9B via src/kairos_rocm/text_encoder.py
(chat template + final-layer states + drop first 97 templated tokens),
encodes one robot-action prompt, records shape/norm/finite.
"""
import argparse
import json
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kairos_rocm.text_encoder import QwenTextEncoder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("/home/aaa/kairos32-rocm-repro/checkpoints/Qwen3.5-9B"))
    parser.add_argument("--prompt", default="Pick up the red block on the table and place it into the open drawer.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    parser.add_argument("--output", type=Path, default=Path("/home/aaa/kairos32-rocm-repro/results/text_encoder_smoke.json"))
    args = parser.parse_args()

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = torch.device(args.device)
    start = time.perf_counter()
    encoder = QwenTextEncoder(str(args.model_dir), device, dtype=dtype)
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    embeds, mask = encoder.encode([args.prompt])
    encode_seconds = time.perf_counter() - start

    report = {
        "model_dir": str(args.model_dir),
        "dtype": args.dtype,
        "prompt": args.prompt,
        "embeds_shape": list(embeds.shape),
        "mask": None if mask is None else mask.tolist(),
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "embed_norm": float(embeds.float().norm()),
        "finite": bool(torch.isfinite(embeds).all()),
        "start_idx": encoder.start_idx,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
