"""Measure the flex/SDPA crossover on real weights (bf16, one video forward).

For each latent-frame count, times one forward_with_cache with the dense
bool path and with the flex BlockMask path (threshold overridden), min of 3.
"""
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path("/home/aaa/kairos32-rocm-repro")
sys.path.insert(0, str(REPO / "src"))

from kairos_rocm import model as kmodel  # noqa: E402
from kairos_rocm.pipeline import KairosWAM  # noqa: E402
from load_checkpoint import load_checkpoint  # noqa: E402

device = torch.device("cuda")
video, action = load_checkpoint(REPO / "checkpoints/Kairos3.2-WAM-14B-Generalist/model.safetensors", device="cuda")
engine = KairosWAM(video, action, device, torch.bfloat16)

tokens_per_frame = 390  # 480x832 -> latent 30x52 -> patch (1,2,2) -> 15*26
generator = torch.Generator(device=device).manual_seed(0)
context = torch.randn(1, 64, 4096, device=device, dtype=torch.bfloat16, generator=generator)
mask = torch.ones(1, 1, 1, 64, dtype=torch.bool, device=device)


def time_forward(latent, frames, history):
    times = []
    with torch.inference_mode():
        for _ in range(3):
            start = time.perf_counter()
            engine.video.forward_with_cache(latent, history, context, mask, torch.tensor([1000.0], device=device, dtype=torch.bfloat16))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    return min(times)


results = []
with torch.inference_mode():
    for frames in (2, 5, 8, 10, 11, 13, 15, 17, 19, 21):
        length = frames * tokens_per_frame
        latent = torch.randn(1, 48, frames, 30, 52, device=device, dtype=torch.bfloat16, generator=generator)
        kmodel._FLEX_MIN_TOKENS = 10**9  # force dense bool
        sdpa_s = time_forward(latent, frames, 1)
        kmodel._FLEX_MIN_TOKENS = 1      # force flex
        flex_s = time_forward(latent, frames, 1)
        kmodel._FLEX_MIN_TOKENS = 4096   # restore default
        results.append({"frames": frames, "tokens": length, "sdpa_s": sdpa_s, "flex_s": flex_s, "flex_gain": sdpa_s / flex_s})
        print(results[-1])

out = REPO / "results/flex_crossover.json"
out.write_text(json.dumps(results, indent=2) + "\n")
print("saved", out)
