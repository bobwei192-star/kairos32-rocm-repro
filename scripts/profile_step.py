"""Profile where time goes in one joint denoise step (bf16, real weights).

Times one video forward_with_cache and one joint action forward separately,
then times the GatedDeltaNet python recurrence in isolation for the GATED
layers.  Evidence for the optimization plan (Task #8).
"""
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path("/home/aaa/kairos32-rocm-repro")
sys.path.insert(0, str(REPO / "src"))

from kairos_rocm.pipeline import KairosWAM  # noqa: E402
from kairos_rocm.primitives import gated_delta_recurrence  # noqa: E402
from load_checkpoint import load_checkpoint  # noqa: E402


def sync_time(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return min(times), times


def main() -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    video, action = load_checkpoint(REPO / "checkpoints/Kairos3.2-WAM-14B-Generalist/model.safetensors", device="cuda")
    engine = KairosWAM(video, action, device, dtype)

    frames = 9
    latent = torch.randn(1, 48, frames, 16, 28, device=device, dtype=dtype)
    context = torch.randn(1, 64, 4096, device=device, dtype=dtype)
    mask = torch.ones(1, 1, 1, 64, dtype=torch.bool, device=device)
    proprio = torch.randn(1, 1, 256, device=device, dtype=dtype)
    latent_a = torch.randn(1, 8, 32, device=device, dtype=dtype)
    real_a = torch.randn(1, 8, 256, device=device, dtype=dtype)
    timestep = torch.tensor([1000.0], device=device, dtype=dtype)

    # warmup
    with torch.inference_mode():
        engine.video.forward_with_cache(latent, 1, context, mask, timestep)
        engine.action(latent_a, real_a, timestep, context, mask, proprio, [None] * 32, None)
    torch.cuda.synchronize()

    with torch.inference_mode():
        video_min, _ = sync_time(lambda: engine.video.forward_with_cache(latent, 1, context, mask, timestep))
        cache = engine.video.forward_with_cache(latent, 1, context, mask, timestep)[0]
        action_min, _ = sync_time(lambda: engine.action(latent_a, real_a, timestep, context, mask, proprio, cache, None))

    # GDN recurrence cost in isolation: video tokens = 9 frames x 112 = 1008,
    # GATED layers = 8 of 32; head_k=128, head_v=256, 20 heads.
    # The python recurrence is kept as the transparent reference baseline;
    # inside forward_with_cache the module uses the FLA Triton chunk kernel
    # (flash-linear-attention), timed separately below.
    q = torch.randn(1, 1008, 20, 128, device=device, dtype=dtype)
    k = torch.randn(1, 1008, 20, 128, device=device, dtype=dtype)
    v = torch.randn(1, 1008, 20, 256, device=device, dtype=dtype)
    g = torch.randn(1, 1008, 20, device=device, dtype=dtype) * -0.1
    beta = torch.rand(1, 1008, 20, device=device, dtype=dtype)
    gdn_min, _ = sync_time(lambda: gated_delta_recurrence(q, k, v, g, beta))

    report = {
        "dtype": "bfloat16",
        "frames": frames,
        "video_forward_with_cache_s": video_min,
        "action_forward_s": action_min,
        "joint_step_estimate_s": video_min + action_min,
        "gdn_python_reference_single_layer_s": gdn_min,
        "gdn_python_reference_estimated_total_s": gdn_min * 8,
    }
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        fla_min, _ = sync_time(lambda: chunk_gated_delta_rule(
            q=q, k=k, v=v, g=g, beta=beta, use_qk_l2norm_in_kernel=True))
        report["gdn_fla_kernel_single_layer_s"] = fla_min
        report["gdn_fla_kernel_estimated_total_s"] = fla_min * 8
        report["gdn_speedup_python_to_fla"] = gdn_min / fla_min
    except ImportError:
        report["gdn_fla_kernel_single_layer_s"] = None
    out = REPO / "results/profile_step_bf16.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
