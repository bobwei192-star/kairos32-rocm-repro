"""Layer-wise divergence probe for the ACTION stream: official joint loop vs
our ActionDiT, block by block, on Test-2 step 0.

Reuses the stubs/patches of official_numerical_check (importing it runs the
module-level setup but not main).  The official side runs the joint step-0
forward (mot_infer_joint_video_action_dit_once) with hooks on the action DiT
blocks; our side runs engine.video.forward_with_cache (bit-exact to official
video) to get the cache, then engine.action.forward with the same hooks.
Writes results/official_action_probe.json.
"""
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import official_numerical_check as onc  # noqa: E402  (stub+patch side effects)

from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import (  # noqa: E402
    Simple_Multi_DIT_Wrapper,
    mot_infer_joint_video_action_dit_once,
)
from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper_mask_utils import (  # noqa: E402
    build_mot_attention_mask_info_dict_wrapper,
)
from kairos_rocm.pipeline import KairosWAM  # noqa: E402
from load_checkpoint import load_checkpoint as load_our_checkpoint  # noqa: E402

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
NUM_STEPS = 5
BENCHMARK = onc.BENCHMARK if hasattr(onc, "BENCHMARK") else "simple"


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
    vd = wrapper.video_dit
    ad = wrapper.action_dit
    ad.head_real.select(BENCHMARK)

    our_video, our_action = load_our_checkpoint(onc.CHECKPOINT, device="cuda")
    engine = KairosWAM(our_video, our_action, DEVICE, DTYPE)

    # Same input generation order as official_numerical_check Test 2 (seed 0):
    # latents_full, context, real_noise.
    gen = torch.Generator(device="cuda").manual_seed(onc.SEED)
    latents_full = torch.randn(1, 48, 2, 16, 28, device=DEVICE, dtype=DTYPE, generator=gen)
    context = torch.randn(1, 23, 4096, device=DEVICE, dtype=DTYPE, generator=gen)
    real_noise = torch.randn(1, 32, 256, device=DEVICE, dtype=DTYPE, generator=gen)
    context_mask = torch.ones(1, 23, dtype=torch.bool, device=DEVICE)
    first_frame = latents_full[:, :, :1].clone()

    tokens_per_frame = 112
    history_frames = 1
    action_seq_len = 32

    # Schedulers, identical to the check script.
    video_sched = onc.OfficialFlowMatchScheduler(
        shift=5, sigma_min=0.0, extra_one_step=True, exponential_shift=True,
        exponential_shift_mu=1.609)
    video_sched.set_timesteps(NUM_STEPS, denoising_strength=1.0, training=False,
                              dynamic_shift_len=tokens_per_frame, num_frames=2)
    action_sched = onc.OfficialFlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    action_sched.set_timesteps(NUM_STEPS, denoising_strength=1.0)
    timestep = video_sched.timesteps[0].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
    timestep_action = action_sched.timesteps[0].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)

    def kw():
        return dict(all_atten_history=vd.all_atten_history, atten_modes=vd.atten_modes,
                    window_size=vd.window_size, dilated_length=vd.dilated_length,
                    flex_block_size=vd.flex_block_size, attn_method=vd.attn_method,
                    restrict_history_query_to_history=vd.restrict_history_query_to_history,
                    action_attend_all_video=vd.action_attend_all_video,
                    video_attend_action=vd.video_attend_action,
                    action_attend_video_mode=vd.action_attend_video_mode)

    masks_joint = build_mot_attention_mask_info_dict_wrapper(
        video_seq_len=224, action_seq_len=action_seq_len,
        video_tokens_per_frame=tokens_per_frame,
        num_history_frames=history_frames, device=DEVICE,
        mask_types=["video_action_mixed", "video_only", "action_only",
                    "action_with_video_cache"],
        **kw())

    # ---- hooks --------------------------------------------------------------
    def mk_pre(store, key):
        def pre(_m, args):
            t = args[0] if args and isinstance(args[0], torch.Tensor) else None
            if t is not None:
                store[key] = t.detach().float().cpu()
            return None
        return pre

    def mk_post(store, key):
        def hook(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                store[key] = t.detach().float().cpu()
            return None
        return hook

    off = {}
    for i, block in enumerate(ad.blocks):
        block.self_attn_norm.register_forward_pre_hook(mk_pre(off, f"b{i}:in"))
        block.ffn_norm.register_forward_pre_hook(mk_pre(off, f"b{i}:fin"))
        # pre-o attention output (input of the o linear)
        block.self_attn.o.register_forward_pre_hook(mk_pre(off, f"b{i}:attn_pre_o"))
        block.self_attn.norm_q.register_forward_hook(mk_post(off, f"b{i}:q"))
        block.self_attn.norm_k.register_forward_hook(mk_post(off, f"b{i}:k"))
    ad.action_encoder_real.register_forward_hook(mk_post(off, "enc"))

    ours = {}
    for i, block in enumerate(our_action.blocks):
        block.self_attn_norm.register_forward_pre_hook(mk_pre(ours, f"b{i}:in"))
        block.ffn_norm.register_forward_pre_hook(mk_pre(ours, f"b{i}:fin"))
        block.self_attn.o.register_forward_pre_hook(mk_pre(ours, f"b{i}:attn_pre_o"))
        block.self_attn.norm_q.register_forward_hook(mk_post(ours, f"b{i}:q"))
        block.self_attn.norm_k.register_forward_hook(mk_post(ours, f"b{i}:k"))

    with torch.no_grad():
        official_pred_video, official_pred_action = mot_infer_joint_video_action_dit_once(
            video_dit=vd, action_dit=ad,
            context=context, context_mask=context_mask, attention_mask_d=masks_joint,
            latents=latents_full, timestep=timestep,
            fuse_vae_embedding_in_latents=True, first_frame_latents=first_frame,
            action_latents=real_noise, timestep_action=timestep_action,
            action_domain="real")
        print(f"[official] pred_action norm={float(official_pred_action.float().norm()):.1f}")

        # Our side: same-step video cache (bit-exact video path), then our
        # real-only action forward.
        cache, _ = engine.video.forward_with_cache(
            latents_full, history_frames, context, context_mask,
            future_timestep=timestep)
        our_pred_action = engine.action(
            real_noise, timestep_action, context, context_mask, None, cache,
            BENCHMARK, history_frames * tokens_per_frame)
        print(f"[ours] pred_action norm={float(our_pred_action.float().norm()):.1f}")

    report = {"pred_action": rel(our_pred_action, official_pred_action)}
    print(f"[final] pred_action rel_l2={report['pred_action']['rel_l2']:.3e} "
          f"max_abs={report['pred_action']['max_abs']:.3e}")

    # Encoder output (hook on the bank module itself vs our BenchmarkLinear forward)
    enc_off = off.get("enc")
    if enc_off is not None:
        enc_ours = our_action.action_encoder_real.benchmark(BENCHMARK)(
            real_noise).detach().float().cpu()
        report["encoder_tokens"] = rel(enc_ours, enc_off)
        print(f"[enc] tokens rel_l2={report['encoder_tokens']['rel_l2']:.3e} "
              f"norms ours={report['encoder_tokens']['a_norm']:.1f} "
              f"off={report['encoder_tokens']['b_norm']:.1f}")

    # freqs comparison
    from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import mot_pre_action_dit
    with torch.no_grad():
        action_pre = mot_pre_action_dit(
            dit=ad, action_tokens=real_noise, timestep=timestep_action,
            context=context, context_mask=context_mask, rope_mode='legacy')
    our_freqs = our_action.rope(action_seq_len, DEVICE)
    # complex [S,1,64] both sides
    off_freqs = action_pre["freqs"]
    report["freqs"] = rel(torch.view_as_real(our_freqs), torch.view_as_real(off_freqs))
    print(f"[freqs] rel_l2={report['freqs']['rel_l2']:.3e} "
          f"our_shape={tuple(our_freqs.shape)} off_shape={tuple(off_freqs.shape)}")
    report["t_mod"] = rel(ours.get("t_mod", torch.zeros(0)), off.get("t_mod", torch.zeros(0))) \
        if "t_mod" in ours and "t_mod" in off else None

    # per-block stream comparisons
    first_bad = None
    for i in range(32):
        row = {}
        for key in ("in", "q", "k", "attn_pre_o", "fin"):
            ko, km = f"b{i}:{key}", f"b{i}:{key}"
            if ko in off and km in ours and off[ko].shape == ours[km].shape:
                row[key] = rel(ours[km], off[ko])
            elif ko in off and km in ours:
                row[key] = {"shape_mismatch": [list(ours[km].shape), list(off[ko].shape)]}
        cells = " ".join(f"{k}={d['rel_l2']:.2e}" if "rel_l2" in d else f"{k}=SHAPE{x['shape_mismatch']}"
                         for k, d in row.items())
        print(f"block{i:02d} {cells}")
        report[f"block{i}"] = row
        if first_bad is None and any(
                d.get("rel_l2", 0) > 1e-2 for d in row.values() if "rel_l2" in d):
            first_bad = i
    print(f"[probe] first diverging block: {first_bad}")

    out_path = REPO / "results/official_action_probe.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
