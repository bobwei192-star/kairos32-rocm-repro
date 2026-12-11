"""Smoke-test the official Wan2.2 VAE (z_dim=48) against the Kairos 3.2 DiT.

Loads upstream kairos/modules/vaes/wan_video_vae.py as-is, converts
Wan2.2_VAE.pth through the official state_dict converter, encodes a short
video on GPU, and prints the latent shape that feeds VideoDiT (in_dim=48).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

UPSTREAM = "/home/aaa/kairos32-rocm-repro/upstream/kairos-main"
sys.path.insert(0, UPSTREAM)

from kairos.modules.vaes.wan_video_vae import WanVideoVAE38  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae", type=Path, default=Path("/home/aaa/kairos32-rocm-repro/checkpoints/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    parser.add_argument("--frames", type=int, default=9, help="RGB frames; multiple of 4 recommended")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--output", type=Path, default=Path("/home/aaa/kairos32-rocm-repro/results/vae_smoke.json"))
    args = parser.parse_args()

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = torch.device(args.device)

    start = time.perf_counter()
    state_dict = torch.load(args.vae, map_location="cpu", weights_only=True)
    converter = WanVideoVAE38.state_dict_converter()
    converted = converter.from_civitai(state_dict)
    vae = WanVideoVAE38()
    vae.load_state_dict(converted, assign=True)
    vae = vae.to(dtype=dtype, device=device).eval()
    load_seconds = time.perf_counter() - start

    video = torch.randn(3, args.frames, args.height, args.width, device=device, dtype=dtype)
    start = time.perf_counter()
    with torch.inference_mode():
        latents = vae.encode([video], device)
    encode_seconds = time.perf_counter() - start
    latents = latents[0]
    latents = latents.to(dtype)

    with torch.inference_mode():
        decoded = vae.decode([latents], device)[0]
    decode_seconds = time.perf_counter() - start

    report = {
        "vae_path": str(args.vae),
        "dtype": args.dtype,
        "video_shape": list(video.shape),
        "latent_shape": list(latents.shape),
        "decoded_shape": list(decoded.shape),
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "latent_norm": float(latents.float().norm()),
        "finite": bool(torch.isfinite(latents).all() and torch.isfinite(decoded).all()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
