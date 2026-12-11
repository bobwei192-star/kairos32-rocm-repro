import torch

from kairos_rocm.model import ActionDiT, VideoDiT, video_attention_mask
from kairos_rocm.pipeline import FlowMatchScheduler, KairosWAM
from kairos_rocm.primitives import GatedDeltaNet, gated_delta_recurrence, l2_normalize


def test_delta_rule_hand_computed_step():
    q = torch.tensor([[[[0.0, 1.0]]]])
    k = torch.tensor([[[[0.0, 1.0]]]])
    v = torch.tensor([[[[3.0]]]])
    g = torch.zeros(1, 1, 1)
    beta = torch.ones(1, 1, 1)
    out, state = gated_delta_recurrence(q, k, v, g, beta)
    # S <- 0 + k (v - k^T S) = [[0,0],[3,0]], q^T S = 3.
    assert torch.equal(out, v)
    assert torch.equal(state, torch.tensor([[[[0.0], [3.0]]]]))


def test_gated_delta_matches_sequential_reference():
    torch.manual_seed(7)
    module = GatedDeltaNet(dim=32, num_heads=4)
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        q = l2_normalize(module.q_conv1d(module.q_proj(x)).reshape(2, 5, 4, module.head_k_dim))
        k = l2_normalize(module.k_conv1d(module.k_proj(x)).reshape(2, 5, 4, module.head_k_dim))
        v = module.v_conv1d(module.v_proj(x)).reshape(2, 5, 4, module.head_v_dim)
        beta = module.b_proj(x).sigmoid()
        g = -module.A_log.exp() * torch.nn.functional.softplus(module.a_proj(x) + module.dt_bias)
        # Module applies the official FLA default readout scale 1/sqrt(K).
        o, _ = gated_delta_recurrence(q, k, v, g, beta, scale=module.head_k_dim**-0.5)
        gate = module.g_proj(x).reshape(2, 5, 4, module.head_v_dim)
        # Official order: normalize o first (RMSNorm includes the weight),
        # then multiply the silu gate (fla_local gated_deltanet.py:311).
        expected = module.o_proj((module.o_norm(o) * torch.nn.functional.silu(gate))
                                 .reshape(2, 5, module.value_dim))
    torch.testing.assert_close(module(x), expected, rtol=1e-5, atol=1e-6)


def test_fla_chunk_matches_sequential_reference():
    """GPU: official-FLA chunk kernel vs our sequential reference.

    The kernel receives un-normalized q/k (use_qk_l2norm_in_kernel=True) and
    defaults to the 1/sqrt(K) readout scale; the reference applies l2 norm and
    the same scale explicitly.
    """
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError:
        return  # fla not installed; sequential path is the only path
    if not torch.cuda.is_available():
        return
    torch.manual_seed(19)
    b, t, h, kd, vd = 1, 256, 2, 64, 128
    q = torch.randn(b, t, h, kd, device="cuda")
    k = torch.randn(b, t, h, kd, device="cuda")
    v = torch.randn(b, t, h, vd, device="cuda")
    g = -torch.rand(b, t, h, device="cuda").exp()  # log-space decay, negative
    beta = torch.rand(b, t, h, device="cuda")
    out_kernel, state_kernel = chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, use_qk_l2norm_in_kernel=True, output_final_state=True
    )
    scale = kd**-0.5
    out_ref, state_ref = gated_delta_recurrence(
        l2_normalize(q), l2_normalize(k), v, g, beta, scale=scale
    )
    torch.testing.assert_close(out_kernel, out_ref.to(out_kernel.dtype), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(state_kernel, state_ref, rtol=1e-2, atol=1e-2)


def test_video_and_action_forward_small():
    torch.manual_seed(11)
    video = VideoDiT(dim=32, ffn_dim=64, text_dim=16, num_heads=4, num_layers=4, in_dim=4, out_dim=4)
    action = ActionDiT(dim=16, attn_hidden_dim=32, text_dim=16, num_heads=4, num_layers=4,
                       ffn_dim=32, latent_dim=6, real_dim=8, proprio_dim=5)
    latents = torch.randn(1, 4, 2, 4, 4)
    context = torch.randn(1, 3, 16)
    context_mask = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    cache = video.prefill(latents, 1, context, context_mask)
    assert len(cache) == 4  # one slot per layer; GATED slots are None.
    assert cache[3] is None
    assert cache[0]["k"].shape == (1, 8, 32)
    latent, real = action(torch.randn(1, 2, 6), torch.randn(1, 2, 8), torch.tensor([0.5]),
                          context, context_mask, torch.randn(1, 5), cache)
    assert latent.shape == (1, 2, 6)
    assert real.shape == (1, 2, 8)
    assert torch.isfinite(latent).all() and torch.isfinite(real).all()


def test_history_mask_and_dual_flow_visibility():
    mask = video_attention_mask(3, 2, 1, "FA")
    assert mask[0, 4] == False  # history query cannot see future
    assert mask[4, 0] == True   # future query can see history


def test_joint_loop_and_head_unpatchify():
    """Small-model end-to-end: per-token timestep video forward, official
    Head contract (pre-projection t), unpatchified velocity, scheduler step,
    history re-pinning."""
    torch.manual_seed(3)
    video = VideoDiT(dim=32, ffn_dim=64, text_dim=16, num_heads=4, num_layers=4, in_dim=4, out_dim=4)
    action = ActionDiT(dim=16, attn_hidden_dim=32, text_dim=16, num_heads=4, num_layers=4,
                       ffn_dim=32, latent_dim=6, real_dim=8, proprio_dim=5)
    engine = KairosWAM(video, action, torch.device("cpu"), torch.float32)
    ctx = torch.randn(1, 3, 16)
    mask = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    history = torch.randn(1, 4, 1, 4, 4)
    future_noise = torch.randn(1, 4, 1, 4, 4)
    with torch.inference_mode():
        future_video, latent, real = engine.predict_action(
            history, future_noise, ctx, mask, torch.randn(1, 5),
            torch.randn(1, 2, 6), torch.randn(1, 2, 8), num_steps=5, seed=0,
        )
    assert future_video.shape == (1, 4, 1, 4, 4)
    assert latent.shape == (1, 2, 6) and real.shape == (1, 2, 8)
    assert torch.isfinite(future_video).all() and torch.isfinite(latent).all() and torch.isfinite(real).all()


def test_flow_match_scheduler_official_values():
    # Action scheduler: shift=5, sigma_min=0, extra_one_step.
    # linspace(1,0,6)[:-1] = [1,.8,.6,.4,.2]; sigma' = 5s/(1+4s).
    action = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    action.set_timesteps(5)
    expected = [1.0, 4 / 4.2, 3 / 3.4, 2 / 2.6, 1 / 1.8]
    torch.testing.assert_close(action.sigmas, torch.tensor(expected), rtol=1e-6, atol=1e-8)
    # Video scheduler (WAM): exponential shift, mu from calculate_shift.
    # mu = 0.5 + 0.4*(112-256)/(8192-256); shift = exp(mu)*sqrt(2).
    import math
    video = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True,
                               exponential_shift=True, exponential_shift_mu=1.609)
    video.set_timesteps(5, dynamic_shift_len=112, num_frames=2)
    mu = 0.5 + 0.4 * (112 - 256) / (8192 - 256)
    assert abs(video.shift - math.exp(mu) * math.sqrt(2)) < 1e-9
    assert video.sigmas[0] == 1.0  # first step is pure noise


def test_cfg_video_only_matches_manual_two_pass():
    """CFG contract (one step isolates it): video velocity = nega +
    cfg*(posi-nega) on the SAME pre-step latents; the action branch consumes
    the POSITIVE pass cache, so with num_steps=1 its output must equal the
    no-CFG run exactly."""
    torch.manual_seed(5)
    video = VideoDiT(dim=32, ffn_dim=64, text_dim=16, num_heads=4, num_layers=4, in_dim=4, out_dim=4)
    action = ActionDiT(dim=16, attn_hidden_dim=32, text_dim=16, num_heads=4, num_layers=4,
                       ffn_dim=32, latent_dim=6, real_dim=8, proprio_dim=5)
    engine = KairosWAM(video, action, torch.device("cpu"), torch.float32)
    ctx = torch.randn(1, 3, 16)
    nega = torch.randn(1, 3, 16)
    mask = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    generator = torch.Generator().manual_seed(0)
    history = torch.randn(1, 4, 1, 4, 4, generator=generator)
    noise = torch.randn(1, 4, 1, 4, 4, generator=generator)
    la = torch.randn(1, 2, 6, generator=generator)
    ra = torch.randn(1, 2, 8, generator=generator)
    proprio = torch.randn(1, 5, generator=generator)
    with torch.inference_mode():
        video_plain, latent_plain, real_plain = engine.predict_action(
            history, noise, ctx, mask, proprio, la, ra, num_steps=1, seed=None)
        video_cfg, latent_cfg, real_cfg = engine.predict_action(
            history, noise, ctx, mask, proprio, la, ra, num_steps=1, seed=None,
            cfg_scale=2.0, negative_context=nega)
        # Manual reference: same schedulers (1 step, sigma=1 -> step is sample - velocity).
        latents0 = torch.cat((history, noise), dim=2)
        _, vel_p = video.forward_with_cache(latents0, 1, ctx, mask, future_timestep=torch.tensor([1000.0]))
        _, vel_n = video.forward_with_cache(latents0, 1, nega, mask, future_timestep=torch.tensor([1000.0]))
        expected_future = (noise - (vel_n + 2.0 * (vel_p - vel_n))[:, :, 1:])
    torch.testing.assert_close(latent_cfg, latent_plain, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(real_cfg, real_plain, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(video_cfg, expected_future, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(video_plain, (noise - vel_p[:, :, 1:]), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    test_delta_rule_hand_computed_step()
    test_gated_delta_matches_sequential_reference()
    test_fla_chunk_matches_sequential_reference()
    test_video_and_action_forward_small()
    test_history_mask_and_dual_flow_visibility()
    test_joint_loop_and_head_unpatchify()
    test_flow_match_scheduler_official_values()
    test_cfg_video_only_matches_manual_two_pass()
    print("8 tests passed")
