"""End-to-end Kairos 3.2 WAM inference with real components on GPU.

Chain: Wan2.2 VAE encodes a synthetic history video -> Qwen3.5-9B encodes the
task prompt (official chat-template contract) -> VideoDiT/ActionDiT joint
denoise loop -> VAE decodes the predicted future latent back to RGB frames.

Everything runs bf16 on gfx1151.  This is the first full-component run; the
history video is synthetic (no robot dataset on this machine), which is
recorded in the JSON output.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path("/home/aaa/kairos32-rocm-repro")
sys.path.insert(0, str(REPO / "src"))
UPSTREAM = str(REPO / "upstream" / "kairos-main")
sys.path.insert(0, UPSTREAM)

from kairos_rocm.pipeline import KairosWAM  # noqa: E402
from kairos_rocm.text_encoder import QwenTextEncoder  # noqa: E402
from load_checkpoint import load_checkpoint  # noqa: E402

sys.path.insert(0, "/home/aaa/kairos32-rocm-repro/scripts")


def synthetic_video(frames: int, height: int, width: int, device, dtype) -> torch.Tensor:
    """Deterministic moving-gradient video in [-1, 1], no dataset needed."""
    xs = torch.linspace(-1, 1, width, device=device, dtype=dtype)
    ys = torch.linspace(-1, 1, height, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    frames_out = []
    for t in range(frames):
        shift = t / max(1, frames - 1)
        r = ((grid_x + shift).clamp(-1, 1) + 1) / 2
        g = (grid_y + 1) / 2
        b = ((grid_x * grid_y + shift).clamp(-1, 1) + 1) / 2
        frame = torch.stack((r, g, b), dim=0)  # [3, H, W]
        frames_out.append(frame)
    return (torch.stack(frames_out, dim=0) * 2 - 1).to(dtype)  # [T, 3, H, W] in [-1,1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=REPO / "checkpoints/Kairos3.2-WAM-14B-Generalist/model.safetensors")
    parser.add_argument("--qwen-dir", type=Path, default=REPO / "checkpoints/Qwen3.5-9B")
    parser.add_argument("--vae", type=Path, default=REPO / "checkpoints/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
    parser.add_argument("--prompt", default="Pick up the red block on the table and place it into the open drawer.")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--history-frames", type=int, default=9)
    parser.add_argument("--future-frames", type=int, default=8, help="RGB frames to generate (multiple of 4)")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=REPO / "results/e2e_real.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    report = {"args": vars(args)}

    from kairos.modules.vaes.wan_video_vae import WanVideoVAE38  # noqa: E402

    start = time.perf_counter()
    vae_state = torch.load(args.vae, map_location="cpu", weights_only=True)
    converted = WanVideoVAE38.state_dict_converter().from_civitai(vae_state)
    vae = WanVideoVAE38().eval()
    vae.load_state_dict(converted, assign=True)
    # assign() swaps in CPU tensors, so the device move must come after.
    vae = vae.to(dtype=dtype, device=device)
    report["vae_load_seconds"] = time.perf_counter() - start
    report["free_bytes_after_vae_load"] = int(torch.cuda.mem_get_info()[0])
    print(f"[stage] vae_loaded elapsed={report['vae_load_seconds']:.1f}s free={report['free_bytes_after_vae_load']/2**30:.1f}GiB", flush=True)

    start = time.perf_counter()
    text_encoder = QwenTextEncoder(str(args.qwen_dir), device, dtype=dtype)
    report["qwen_load_seconds"] = time.perf_counter() - start
    report["free_bytes_after_qwen_load"] = int(torch.cuda.mem_get_info()[0])
    print(f"[stage] qwen_loaded elapsed={report['qwen_load_seconds']:.1f}s free={report['free_bytes_after_qwen_load']/2**30:.1f}GiB", flush=True)

    start = time.perf_counter()
    context, context_mask = text_encoder.encode([args.prompt])
    report["encode_seconds"] = time.perf_counter() - start
    report["context_shape"] = list(context.shape)
    report["context_finite"] = bool(torch.isfinite(context).all())
    print(f"[stage] encoded elapsed={report['encode_seconds']:.1f}s shape={report['context_shape']} finite={report['context_finite']}", flush=True)

    # Release the 9B text encoder (~18GB) BEFORE loading the 14B DiT: the
    # 2026-12-11 desktop freezes both wedged in the DiT load phase with
    # ~42GB resident in the 62GB GTT pool (journal: ring gfx timeout ->
    # "Failed to evict queue 3" -> SMU unresponsive). Freeing Qwen first
    # cuts the load-time peak; free-memory checkpoints stay in the report.
    del text_encoder
    torch.cuda.empty_cache()
    report["free_bytes_after_qwen_release"] = int(torch.cuda.mem_get_info()[0])
    print(f"[stage] qwen_released free={report['free_bytes_after_qwen_release']/2**30:.1f}GiB", flush=True)

    start = time.perf_counter()
    video, action = load_checkpoint(args.checkpoint, device="cuda")
    engine = KairosWAM(video, action, device, dtype)
    report["dit_load_seconds"] = time.perf_counter() - start
    report["free_bytes_after_dit_load"] = int(torch.cuda.mem_get_info()[0])
    print(f"[stage] dit_loaded elapsed={report['dit_load_seconds']:.1f}s free={report['free_bytes_after_dit_load']/2**30:.1f}GiB", flush=True)

    # History: encode history-frames RGB; future noise matches one latent frame
    # per 4 RGB frames ((T-1)/4+1 convention handled by VAE encode).
    video_rgb = synthetic_video(args.history_frames, args.height, args.width, device, dtype)  # [T,3,H,W]
    video_rgb = video_rgb.permute(1, 0, 2, 3)  # official encode() items are [C,T,H,W]
    start = time.perf_counter()
    with torch.inference_mode():
        history_latent = vae.encode([video_rgb], device)[0]  # [48, Lt, H/16, W/16]
    report["vae_encode_seconds"] = time.perf_counter() - start
    history_latent = history_latent.to(dtype)
    lt = history_latent.shape[1]
    latent_h, latent_w = history_latent.shape[2], history_latent.shape[3]
    future_latent_frames = (args.future_frames - 1) // 4 + 1
    generator = torch.Generator(device=device).manual_seed(args.seed)
    future_noise = torch.randn(1, 48, future_latent_frames, latent_h, latent_w, device=device, dtype=dtype, generator=generator)
    report["history_latent_shape"] = list(history_latent.shape)
    report["future_latent_frames"] = future_latent_frames

    proprio = torch.zeros(1, 1, 256, device=device, dtype=dtype)
    latent_noise = torch.randn(1, args.action_horizon, 32, device=device, dtype=dtype, generator=generator)
    real_noise = torch.randn(1, args.action_horizon, 256, device=device, dtype=dtype, generator=generator)

    start = time.perf_counter()
    with torch.inference_mode():
        future_latent, latent_action, real_action = engine.predict_action(
            history_latent.unsqueeze(0), future_noise, context, context_mask,
            proprio, latent_noise, real_noise, num_steps=args.steps, seed=args.seed,
        )
    report["predict_seconds"] = time.perf_counter() - start
    print(f"[stage] predicted elapsed={report['predict_seconds']:.1f}s", flush=True)
    report["future_latent_shape"] = list(future_latent.shape)
    report["latent_action_norm"] = float(latent_action.float().norm())
    report["real_action_norm"] = float(real_action.float().norm())
    report["outputs_finite"] = bool(
        torch.isfinite(future_latent).all() and torch.isfinite(latent_action).all() and torch.isfinite(real_action).all()
    )

    # Decode the predicted future latent back to RGB for a visual artifact.
    start = time.perf_counter()
    with torch.inference_mode():
        decoded = vae.decode([future_latent[0]], device)[0]
    report["vae_decode_seconds"] = time.perf_counter() - start
    report["decoded_shape"] = list(decoded.shape)
    print(f"[stage] decoded elapsed={report['vae_decode_seconds']:.1f}s shape={report['decoded_shape']}", flush=True)
    report["decoded_range"] = [float(decoded.min()), float(decoded.max())]

    frames_path = args.output.with_suffix(".frames.pt")
    torch.save(decoded.float().cpu(), frames_path)
    report["decoded_frames_file"] = str(frames_path)

    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
