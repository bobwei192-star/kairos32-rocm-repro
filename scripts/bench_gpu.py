"""Benchmark Kairos 3.2 action inference on ROCm/HIP.

Contract is deliberately small for the first GPU run and is recorded in
the JSON output. Full-resolution/text/VAE integration is a later stage.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from kairos_rocm.model import ActionDiT, VideoDiT
from kairos_rocm.pipeline import KairosWAM
from load_checkpoint import load_checkpoint


def forward_once(engine: KairosWAM, shapes: dict, steps: int):
    history = torch.randn(1, shapes["channels"], shapes["history_frames"], shapes["latent_h"], shapes["latent_w"], device=engine.device, dtype=engine.dtype)
    future = torch.randn(1, shapes["channels"], shapes["future_frames"], shapes["latent_h"], shapes["latent_w"], device=engine.device, dtype=engine.dtype)
    context = torch.randn(1, shapes["context_tokens"], 4096, device=engine.device, dtype=engine.dtype)
    mask = torch.ones(1, 1, 1, shapes["context_tokens"], dtype=torch.bool, device=engine.device)
    proprio = torch.randn(1, 1, 256, device=engine.device, dtype=engine.dtype)
    latent_noise = torch.randn(1, shapes["action_horizon"], 32, device=engine.device, dtype=engine.dtype)
    real_noise = torch.randn(1, shapes["action_horizon"], 256, device=engine.device, dtype=engine.dtype)
    start = time.perf_counter()
    latent, real, _ = engine.predict_action(
        history, future, context, mask, proprio, latent_noise, real_noise,
        num_steps=steps, seed=0,
    )
    elapsed = time.perf_counter() - start
    return elapsed, latent, real


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--latent-h", type=int, default=16)
    parser.add_argument("--latent-w", type=int, default=28)
    parser.add_argument("--history-frames", type=int, default=1)
    parser.add_argument("--future-frames", type=int, default=1)
    parser.add_argument("--context-tokens", type=int, default=64)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/HIP CUDA API is unavailable")
    device = torch.device("cuda")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    torch.cuda.empty_cache()
    free_before, total = torch.cuda.mem_get_info()
    load_start = time.perf_counter()
    video, action = load_checkpoint(args.checkpoint, device="cuda")
    engine = KairosWAM(video, action, device, dtype)
    load_seconds = time.perf_counter() - load_start

    shapes = {
        "channels": 48,
        "latent_h": args.latent_h,
        "latent_w": args.latent_w,
        "history_frames": args.history_frames,
        "future_frames": args.future_frames,
        "context_tokens": args.context_tokens,
        "action_horizon": args.action_horizon,
    }
    first_elapsed, latent, real = forward_once(engine, shapes, args.steps)
    if not (torch.isfinite(latent).all() and torch.isfinite(real).all()):
        raise RuntimeError("non-finite action output")
    times = [first_elapsed]
    for _ in range(max(0, args.repeats - 1)):
        elapsed, latent, real = forward_once(engine, shapes, args.steps)
        if not (torch.isfinite(latent).all() and torch.isfinite(real).all()):
            raise RuntimeError("non-finite action output on repeat")
        times.append(elapsed)
    free_after, _ = torch.cuda.mem_get_info()
    report = {
        "device": str(torch.cuda.get_device_properties(device)),
        "gcnArchName": torch.cuda.get_device_properties(device).gcnArchName,
        "dtype": args.dtype,
        "steps": args.steps,
        "shapes": shapes,
        "load_seconds": load_seconds,
        "first_run_seconds": first_elapsed,
        "repeat_seconds": times[1:],
        "median_seconds": statistics.median(times),
        "throughput_action_cycles_per_s": 1 / statistics.median(times),
        "gpu_total_bytes": total,
        "gpu_free_before_bytes": free_before,
        "gpu_free_after_bytes": free_after,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "output_latent_norm": float(latent.float().norm()),
        "output_real_norm": float(real.float().norm()),
        "finite": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
