"""A/B on real weights: flex BlockMask vs SDPA bool-mask video velocity.

Runs one forward_with_cache at the official demo scale (21 latent frames,
8190 tokens, where flex engages) with identical seeded inputs, once with
the flex path and once forcing the dense bool path, and reports the
relative velocity difference (expected ~1e-2, bf16 kernel tolerance).
"""
import sys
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

frames = 21
generator = torch.Generator(device=device).manual_seed(0)
latent = torch.randn(1, 48, frames, 30, 52, device=device, dtype=torch.bfloat16, generator=generator)
context = torch.randn(1, 64, 4096, device=device, dtype=torch.bfloat16, generator=generator)
mask = torch.ones(1, 1, 1, 64, dtype=torch.bool, device=device)
timestep = torch.tensor([1000.0], device=device, dtype=torch.bfloat16)

with torch.inference_mode():
    # Warm the compiled flex kernels once.
    engine.video.forward_with_cache(latent, 1, context, mask, timestep)

    velocity_flex = engine.video.forward_with_cache(latent, 1, context, mask, timestep)[1]

    # Force the dense bool path by clearing flex availability.
    saved = kmodel._FLEX_OK
    kmodel._FLEX_OK = False
    velocity_bool = engine.video.forward_with_cache(latent, 1, context, mask, timestep)[1]
    kmodel._FLEX_OK = saved

diff = (velocity_flex.float() - velocity_bool.float()).abs()
rel = (diff / (velocity_bool.float().abs().clamp_min(1e-6))).max()
result = {"max_abs_diff": float(diff.max()), "max_rel_diff": float(rel),
          "flex_norm": float(velocity_flex.float().norm()),
          "bool_norm": float(velocity_bool.float().norm()),
          "finite": bool(torch.isfinite(velocity_flex).all() and torch.isfinite(velocity_bool).all())}
print(result)