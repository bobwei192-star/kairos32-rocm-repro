"""Micro-probe: compare action-side t_mod and modulated self-attn input.

Official mot_pre_action_dit time chain vs our time_modulation_fp32 path, plus
the modulate(norm(x), shift, scale) result entering block0's q projection.
"""
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import official_numerical_check as onc  # noqa: E402

from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import (  # noqa: E402
    Simple_Multi_DIT_Wrapper,
    mot_pre_action_dit,
)
from kairos_rocm.pipeline import KairosWAM  # noqa: E402
from kairos_rocm.primitives import sinusoidal_embedding  # noqa: E402
from kairos_rocm.model import time_modulation_fp32, modulate  # noqa: E402
from load_checkpoint import load_checkpoint as load_our_checkpoint  # noqa: E402

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
BENCHMARK = onc.BENCHMARK


def rel(a, b):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    denom = b.norm()
    return {"rel_l2": float((a - b).norm() / denom),
            "max_abs": float((a - b).abs().max()),
            "a_norm": float(a.norm()), "b_norm": float(denom)}


def main():
    wrapper = Simple_Multi_DIT_Wrapper(**onc.dit_configs())
    wrapper.to(device=DEVICE, dtype=DTYPE).eval()
    ad = wrapper.action_dit
    ad.head_real.select(BENCHMARK)
    our_video, our_action = load_our_checkpoint(onc.CHECKPOINT, device="cuda")
    engine = KairosWAM(our_video, our_action, DEVICE, DTYPE)

    gen = torch.Generator(device="cuda").manual_seed(onc.SEED)
    latents_full = torch.randn(1, 48, 2, 16, 28, device=DEVICE, dtype=DTYPE, generator=gen)
    context = torch.randn(1, 23, 4096, device=DEVICE, dtype=DTYPE, generator=gen)
    real_noise = torch.randn(1, 32, 256, device=DEVICE, dtype=DTYPE, generator=gen)
    context_mask = torch.ones(1, 23, dtype=torch.bool, device=DEVICE)

    action_sched = onc.OfficialFlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    action_sched.set_timesteps(5, denoising_strength=1.0)
    timestep_action = action_sched.timesteps[0].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
    print(f"timestep_action={float(timestep_action.item()):.6f} dtype={timestep_action.dtype}")

    with torch.no_grad():
        # ---- official chain ------------------------------------------------
        action_pre = mot_pre_action_dit(
            dit=ad, action_tokens=real_noise, timestep=timestep_action,
            context=context, context_mask=context_mask, rope_mode='legacy')
        off_t, off_tmod = action_pre["t"], action_pre["t_mod"]
        print(f"official t shape={tuple(off_t.shape)} t_mod shape={tuple(off_tmod.shape)} "
              f"dtypes {off_t.dtype}/{off_tmod.dtype}")

        # ---- our chain (exactly as ActionDiT.forward) ----------------------
        our_t, our_tmod = time_modulation_fp32(
            our_action.time_embedding, our_action.time_projection,
            sinusoidal_embedding(256, timestep_action), DTYPE)
        our_tmod = our_tmod.unflatten(-1, (6, our_action.dim))
        print(f"ours     t shape={tuple(our_t.shape)} t_mod shape={tuple(our_tmod.shape)} "
              f"dtypes {our_t.dtype}/{our_tmod.dtype}")

        print("t    rel:", rel(our_t, off_t))
        print("tmod rel:", rel(our_tmod, off_tmod))

        # ---- modulated self-attn input --------------------------------------
        x = action_pre["tokens"]  # official encoder output (bit-exact to ours)
        off_blk = ad.blocks[0]
        our_blk = our_action.blocks[0]
        off_vals = (off_blk.modulation + off_tmod).chunk(6, dim=1)
        our_vals = (our_blk.modulation + our_tmod).chunk(6, dim=1)
        for name, o, u in zip(("scale_msa", "shift_msa", "gate_msa", "scale_mlp",
                               "shift_mlp", "gate_mlp"), off_vals, our_vals):
            print(f"{name} rel:", rel(u, o))
        off_in = modulate(off_blk.self_attn_norm(x), off_vals[1], off_vals[0])
        our_in = modulate(our_blk.self_attn_norm(x), our_vals[1], our_vals[0])
        print("modulated input_x rel:", rel(our_in, off_in))
        # q projection on the SAME official input, both weights (bit-identical)
        off_q = off_blk.self_attn.norm_q(off_blk.self_attn.q(off_in))
        our_q = our_blk.self_attn.norm_q(our_blk.self_attn.q(off_in))
        print("q on same input rel:", rel(our_q, off_q))


if __name__ == "__main__":
    main()
