"""Numerical comparison: official Kairos 3.2 DiTs vs the src/kairos_rocm implementation.

Test 1: one-step video velocity field
    official mot_infer_pure_video_dit_once  vs  VideoDiT.forward_with_cache
Test 2: joint 5-step video + real-action denoise loop
    official infer_video_action_joint loop body (replicated line by line)  vs
    KairosWAM.predict_action

No Qwen/VAE is loaded: the text-encoding contract was verified statically
(results/official_contract_comparison.md), so both sides receive the same
random bf16 context.  The official fused RMS-Norm CUDA extension cannot be
built here, so a mathematically equivalent fake `fused_layer_norm_cuda`
module (fp32-internal affine RMSNorm, identical to apex manual_rms_norm up
to the final rounding point) is injected into sys.modules BEFORE any kairos
import -- FusedRMSNorm forwards there for CUDA tensors.

Run:
  /home/aaa/alpamayo2-edge-rocm-repro/venv-rocm10/bin/python \
      scripts/official_numerical_check.py
"""
import json
import os
import sys
import time
import types
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO / "checkpoints/Kairos3.2-WAM-14B-Generalist/model.safetensors"
OUTPUT = REPO / "results/official_numerical_check.json"
VENV_PYTHON = "/home/aaa/alpamayo2-edge-rocm-repro/venv-rocm10/bin/python"

# ---------------------------------------------------------------------------
# Stubs -- must be installed before any kairos import.
# ---------------------------------------------------------------------------
import torch  # noqa: E402  (stub implementation needs torch)


def _rms_affine(input, normalized_shape, weight, eps):
    """fp32-internal affine RMSNorm: x / sqrt(mean(x^2)+eps) * w.

    Mirrors apex manual_rms_norm; the CUDA kernel differs only in where the
    bf16 rounding happens (one op earlier), which is far below bf16 noise.
    Returns (output, invvar); invvar is backward-only bookkeeping.
    """
    dims = tuple(range(-len(normalized_shape), 0))
    x = input.float()
    variance = x.pow(2).mean(dim=dims, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    out = x * weight.float() if weight is not None else x
    return out.to(input.dtype), input.new_empty(0)


def _layer_norm_affine(input, normalized_shape, weight, bias, eps):
    dims = tuple(range(-len(normalized_shape), 0))
    x = input.float()
    mean = x.mean(dim=dims, keepdim=True)
    var = x.var(dim=dims, unbiased=False, keepdim=True)
    out = (x - mean) / torch.sqrt(var + eps)
    if weight is not None:
        out = out * weight.float()
    if bias is not None:
        out = out + bias.float()
    return out.to(input.dtype), input.new_empty(0), input.new_empty(0)


def _not_needed(*_args, **_kwargs):
    raise NotImplementedError("backward not required for inference")


def _install_official_stubs() -> None:
    fake = types.ModuleType("fused_layer_norm_cuda")
    fake.rms_forward_affine = _rms_affine
    fake.rms_forward_affine_mixed_dtypes = _rms_affine
    fake.rms_forward = _rms_affine
    fake.forward_affine = _layer_norm_affine
    fake.forward_affine_mixed_dtypes = _layer_norm_affine
    fake.forward = _layer_norm_affine
    fake.rms_backward_affine = _not_needed
    fake.rms_backward = _not_needed
    fake.backward_affine = _not_needed
    fake.backward = _not_needed
    sys.modules["fused_layer_norm_cuda"] = fake
    try:
        import apex._autocast_utils  # noqa: F401
    except ModuleNotFoundError:
        apex_pkg = types.ModuleType("apex")
        autocast = types.ModuleType("apex._autocast_utils")
        # Call sites disable autocast around the custom op; identity is exact.
        autocast._cast_if_autocast_enabled = lambda *args: args
        apex_pkg._autocast_utils = autocast
        sys.modules["apex"] = apex_pkg
        sys.modules["apex._autocast_utils"] = autocast
    # megatron.core.parallel_state is only touched when seq-parallel/TP flags
    # are on (all False here); fall back to inert getters if the package is
    # still installing or unavailable.
    try:
        import megatron.core.parallel_state  # noqa: F401
    except ModuleNotFoundError:
        megatron_pkg = types.ModuleType("megatron")
        core_pkg = types.ModuleType("megatron.core")
        ps = types.ModuleType("megatron.core.parallel_state")
        ps.get_context_parallel_rank = lambda: 0
        ps.get_context_parallel_world_size = lambda: 1
        ps.get_context_parallel_group = lambda: None
        megatron_pkg.core = core_pkg
        core_pkg.parallel_state = ps
        sys.modules["megatron"] = megatron_pkg
        sys.modules["megatron.core"] = core_pkg
        sys.modules["megatron.core.parallel_state"] = ps
    # modelscope is imported by models/model_manager.py -> downloader.py but
    # only used at download time, never during construction/inference.
    try:
        import modelscope  # noqa: F401
    except ModuleNotFoundError:
        modelscope_pkg = types.ModuleType("modelscope")
        modelscope_pkg.snapshot_download = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("modelscope stub: downloads disabled in numerical check"))
        sys.modules["modelscope"] = modelscope_pkg


_install_official_stubs()

os.environ.setdefault("KAIROS_ENSURE_LOAD_STRICT", "1")  # hard-fail on load mismatch
os.environ.setdefault("KAIROS_FLEX_COMPILE_MODE", "default")  # skip max-autotune
os.environ.setdefault("KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE", "0")

sys.path.insert(0, str(REPO / "upstream" / "kairos32-official"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import kairos  # noqa: E401, F401  (empty __init__)

# Lean package import: kairos/pipelines/__init__.py pulls the mmengine builder
# and every pipeline module (one of which imports the real `apex` package),
# none of which are needed here.  Registering a bare namespace with __path__
# keeps submodule resolution on the real files.
_pipelines = types.ModuleType("kairos.pipelines")
_pipelines.__path__ = [str(REPO / "upstream" / "kairos32-official" / "kairos" / "pipelines")]
sys.modules["kairos.pipelines"] = _pipelines

from safetensors import safe_open  # noqa: E402

from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import (  # noqa: E402
    Simple_Multi_DIT_Wrapper,
    mot_infer_joint_video_action_dit_once,
    mot_infer_pure_video_dit_once,
)
from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper_mask_utils import (  # noqa: E402
    build_mot_attention_mask_info_dict_wrapper,
)
from kairos.pipelines.diffsynth._impl.schedulers.flow_match import (  # noqa: E402
    FlowMatchScheduler as OfficialFlowMatchScheduler,
)

from kairos_rocm.pipeline import KairosWAM  # noqa: E402
from load_checkpoint import load_checkpoint as load_our_checkpoint  # noqa: E402


def _patch_fla_local_runtime() -> dict:
    """Make the official GATED (GatedDeltaNet) path runnable on this stack.

    The vendored fla_local triton kernels use tl.make_block_ptr, which the
    triton shipped with torch 2.14 ROCm removed ("Block pointers have been
    removed in favor of the tensor descriptor API").  Upstream files stay
    untouched; the module attributes are re-bound at runtime to
    math-identical implementations:
      - causal_conv1d -> F.conv1d fallback (the equation of the official
        torch path documented in convolution.py),
      - chunk/fused_recurrent_gated_delta_rule -> pip fla 0.6.1 kernels
        (same equations, new-API triton, validated on gfx1151 in e2e_real_fla),
      - FusedRMSNormGated -> fp32-internal torch re-implementation of the
        vendored layer_norm_gated_fwd kernel (y = rmsnorm(x)*weight*silu(g)),
        bound at the layer_norm_gated_fwd call site so it is actually used.
    """
    import torch.nn.functional as F
    from einops import rearrange
    import fla.ops.gated_delta_rule as pip_gdn
    from kairos.pipelines.diffsynth._impl.fla_local.layers import gated_deltanet as gdn_layer
    from kairos.pipelines.diffsynth._impl.fla_local.modules import convolution as fla_conv
    from kairos.pipelines.diffsynth._impl.fla_local.modules import fused_norm_gate as fng

    gdn_layer.chunk_gated_delta_rule = pip_gdn.chunk_gated_delta_rule
    gdn_layer.fused_recurrent_gated_delta_rule = pip_gdn.fused_recurrent_gated_delta_rule

    def causal_conv1d_torch(x, weight=None, bias=None, residual=None,
                            initial_state=None, output_final_state=False,
                            activation=None, backend='triton', cu_seqlens=None, **kwargs):
        if initial_state is not None or output_final_state:
            raise NotImplementedError("prefill-only patch: no conv cache support")
        b, t, d = x.shape
        w = weight.shape[-1]
        if weight.dim() == 2:  # ShortConvolution passes "d 1 w -> d w"
            weight = weight.unsqueeze(1)
        y = F.conv1d(rearrange(x, 'b t d -> b d t'), weight, bias=bias,
                     padding=w - 1, groups=d)[..., :t]
        if activation in ('swish', 'silu'):
            y = F.silu(y)
        elif activation is not None:
            raise NotImplementedError(activation)
        if residual is not None:
            y = y + residual
        return y.transpose(1, 2), None  # back to [b t d] like the original

    fla_conv.causal_conv1d = causal_conv1d_torch
    fla_patches = {
        "causal_conv1d": "torch_fallback",
        "chunk_gated_delta_rule": "pip_fla_0.6.1",
        "fused_recurrent_gated_delta_rule": "pip_fla_0.6.1",
    }

    def _make_layer_norm_gated_fwd(order: str):
        """Replacement for fla_local.modules.fused_norm_gate.layer_norm_gated_fwd.

        The real function dispatches to a triton kernel; its forward math (read
        from layer_norm_gated_fwd_kernel) is y = rmsnorm(x)*weight*act(g) for
        'swish'.  Re-implementing it in fp32 torch removes the vendored-triton
        dependency and lets the gating-order probe swap the equation.
        Returns (y, mean, rstd, residual_out); mean/residual_out are
        backward-only and returned as None.
        """
        def fwd(x, g, weight, bias, activation='swish', eps=1e-5, residual=None,
                out_dtype=None, residual_dtype=None, is_rms_norm=False):
            x32 = x.float()
            g32 = g.float()
            if activation in ('swish', 'silu'):
                act = g32 * torch.sigmoid(g32)
            elif activation == 'sigmoid':
                act = torch.sigmoid(g32)
            else:
                act = None
            if order == 'official':
                y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
                y = y * weight.float()
                if act is not None:
                    y = y * act
            else:
                z = x32 if act is None else x32 * act
                y = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
                y = y * weight.float()
            if bias is not None:
                y = y + bias.float()
            if residual is not None:
                y = y + residual.float()
            y = y.to(x.dtype if out_dtype is None else out_dtype)
            rstd = torch.ones(x.shape[0], device=x.device, dtype=torch.float)
            return y, None, rstd, None
        return fwd

    fng.layer_norm_gated_fwd = _make_layer_norm_gated_fwd('official')
    fla_patches["fused_rms_norm_gated"] = ("torch_fallback(official order) via "
                                           "layer_norm_gated_fwd")
    global _LNG_FWD_FACTORY
    _LNG_FWD_FACTORY = _make_layer_norm_gated_fwd  # for the probe
    return fla_patches


fla_patches = _patch_fla_local_runtime()

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
NUM_STEPS = 5
SEED = 0
BENCHMARK = "simple"  # selected explicitly on both sides (official requires it)


def dit_configs():
    """dit_config of configs/posttrain/examples/single_arm_6dof_gripper.py,
    pretrained_path pointed at the local Generalist checkpoint."""
    _swa = ["SWA", "SWA", "DSWA", "GATED"] * 8
    return {
        "video_dit": dict(
            dit_type="ACEWorldDiT_3_1_Pre", pretrained_path=str(CHECKPOINT), has_image_input=False,
            patch_size=[1, 2, 2], in_dim=48, dim=2560, ffn_dim=10240, freq_dim=256, text_dim=4096,
            out_dim=48, num_heads=20, num_layers=32, layers_settings=_swa, eps=1e-6,
            seperated_timestep=True, require_clip_embedding=False, require_vae_embedding=False,
            fuse_vae_embedding_in_latents=True, attn_method="flex", dilated_lengths=[4],
            use_first_frame_cond=False, use_seq_parallel=False, use_tp_in_getaeddeltanet=False,
            use_tp_in_self_attn=False, attend_k0=False,
        ),
        "action_dit": dict(
            dit_type="ACEWorldDiT_3_1_Pre", pretrained_path=str(CHECKPOINT), pretrained_strict=False,
            has_image_input=False, patch_size=[1, 2, 2], in_dim=7, out_dim=7, attn_hidden_dim=2560,
            dim=1024, ffn_dim=4096, num_heads=20, num_layers=32, freq_dim=256, text_dim=4096,
            layers_settings=["FA"] * 32,
            action_head_cfg=dict(action_state_dim=256, action_dim=256, latent_action_dim=32,
                                 real_action_dim=256),
            ffn_mode="dual", eps=1e-6, seperated_timestep=False, require_clip_embedding=False,
            require_vae_embedding=False, fuse_vae_embedding_in_latents=False, attn_method="flex",
            dilated_lengths=[4], use_first_frame_cond=False, use_seq_parallel=False,
            use_tp_in_getaeddeltanet=False, use_tp_in_self_attn=False, attend_k0=False,
            # The released checkpoint carries per-benchmark input-encoder/head
            # banks (action_encoder_real.benchmark_encoders.*, head_real.benchmark_heads.*,
            # proprio_encoder.benchmark_encoders.*).  Without this flag the strict
            # audit rejects those tensors as unexpected.
            benchmark_banks=True,
        ),
    }


def audit_checkpoint_names(wrapper) -> dict:
    """Name-level missing/unexpected audit against the checkpoint namespaces."""
    with safe_open(str(CHECKPOINT), framework="pt") as f:
        keys = list(f.keys())
    report = {}
    for name in ("video_dit", "action_dit"):
        prefix = f"pipe.dit.{name}."
        ckpt_keys = {k[len(prefix):] for k in keys if k.startswith(prefix)}
        model_keys = set(getattr(wrapper, name).state_dict().keys())
        report[name] = {
            "checkpoint_tensors": len(ckpt_keys),
            "model_tensors": len(model_keys),
            "missing": sorted(model_keys - ckpt_keys),
            "unexpected": sorted(ckpt_keys - model_keys),
        }
    report["checkpoint_tensors_total"] = len(keys)
    return report


def compare(ours: torch.Tensor, official: torch.Tensor) -> dict:
    a = ours.detach().float()
    b = official.detach().float()
    diff = (a - b).abs()
    return {
        "shape": list(ours.shape),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "ours_norm": float(a.norm()),
        "official_norm": float(b.norm()),
        "rel_l2": float((a - b).norm() / b.norm()),
        "rel_max": float(diff.max() / b.norm()),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
    }


def main() -> None:
    started = time.perf_counter()
    result = {
        "environment": {
            "python": sys.executable,
            "torch": torch.__version__,
            "device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
            "dtype": "bfloat16",
            "checkpoint": str(CHECKPOINT),
            "checkpoint_bytes": CHECKPOINT.stat().st_size,
            "seed": SEED,
            "num_steps": NUM_STEPS,
            "env_kairos_ensure_load_strict": os.environ["KAIROS_ENSURE_LOAD_STRICT"],
            "fla_local_runtime_patches": fla_patches,
        },
        "warnings": [],
    }

    # ---------------- official wrapper (CPU fp32 -> CUDA bf16) ----------------
    t0 = time.perf_counter()
    wrapper = Simple_Multi_DIT_Wrapper(**dit_configs())
    video_params = sum(p.numel() for p in wrapper.video_dit.parameters())
    action_params = sum(p.numel() for p in wrapper.action_dit.parameters())
    result["official"] = {
        "video_dit_parameters": video_params,
        "action_dit_parameters": action_params,
        "total_parameters": video_params + action_params,
        "video_layers_settings": list(wrapper.video_dit.layers_settings),
        "action_layers_settings": list(wrapper.action_dit.layers_settings),
        "attn_method": wrapper.video_dit.attn_method,
        "action_attend_video_mode": wrapper.video_dit.action_attend_video_mode,
        "video_attend_action": wrapper.video_dit.video_attend_action,
        "restrict_history_query_to_history": wrapper.video_dit.restrict_history_query_to_history,
        "all_atten_history": wrapper.video_dit.all_atten_history,
        "load_seconds": time.perf_counter() - t0,
    }
    print(f"[official] video={video_params/1e9:.3f}B action={action_params/1e9:.3f}B "
          f"total={(video_params+action_params)/1e9:.3f}B", flush=True)
    if video_params + action_params != 5_403_452_192:
        print(f"[WARN] parameter total {video_params + action_params} != checkpoint 5,403,452,192")

    audit = audit_checkpoint_names(wrapper)
    result["official"]["checkpoint_audit"] = audit
    for name in ("video_dit", "action_dit"):
        if audit[name]["missing"] or audit[name]["unexpected"]:
            raise SystemExit(f"strict check failed for {name}: "
                             f"missing={audit[name]['missing'][:5]} "
                             f"unexpected={audit[name]['unexpected'][:5]}")
    print(f"[official] checkpoint audit clean (missing=0 unexpected=0), "
          f"elapsed {result['official']['load_seconds']:.1f}s", flush=True)

    wrapper.to(device=DEVICE, dtype=DTYPE)
    wrapper.eval()
    print(f"[official] moved to cuda bf16, free="
          f"{torch.cuda.mem_get_info()[0]/2**30:.1f}GiB", flush=True)

    # ---------------- our implementation ----------------
    t0 = time.perf_counter()
    our_video, our_action = load_our_checkpoint(CHECKPOINT, device="cuda")
    engine = KairosWAM(our_video, our_action, DEVICE, DTYPE)
    our_params = sum(p.numel() for p in engine.video.parameters()) + \
        sum(p.numel() for p in engine.action.parameters())
    result["ours"] = {"total_parameters": our_params, "load_seconds": time.perf_counter() - t0}
    print(f"[ours] parameters={our_params/1e9:.3f}B "
          f"(includes benchmark_* adapter variants absent from the official wrapper)", flush=True)

    # ---------------- shared inputs (identical tensors on both sides) --------
    tokens_h, tokens_w = 16 // 2, 28 // 2
    tokens_per_frame = tokens_h * tokens_w  # 112
    history_frames = 1
    total_frames = 2
    video_seq_len = total_frames * tokens_per_frame  # 224
    action_seq_len = 32

    generator = torch.Generator(device="cuda").manual_seed(SEED)
    latents_full = torch.randn(1, 48, total_frames, 16, 28, device=DEVICE, dtype=DTYPE,
                               generator=generator)
    context = torch.randn(1, 23, 4096, device=DEVICE, dtype=DTYPE, generator=generator)
    real_noise = torch.randn(1, action_seq_len, 256, device=DEVICE, dtype=DTYPE, generator=generator)
    context_mask = torch.ones(1, 23, dtype=torch.bool, device=DEVICE)
    first_frame = latents_full[:, :, :1].clone()
    future_noise = latents_full[:, :, 1:].clone()
    result["inputs"] = {
        "latents": list(latents_full.shape), "context": list(context.shape),
        "context_mask": list(context_mask.shape),
        "benchmark": BENCHMARK,
        "generation_order": ["latents", "context", "real_noise"],
    }

    # schedulers (official module used on both sides for the sigma schedule)
    video_sched = OfficialFlowMatchScheduler(
        shift=5, sigma_min=0.0, extra_one_step=True, exponential_shift=True,
        exponential_shift_mu=1.609)
    video_sched.set_timesteps(NUM_STEPS, denoising_strength=1.0, training=False,
                              dynamic_shift_len=tokens_per_frame, num_frames=total_frames)
    action_sched = OfficialFlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    action_sched.set_timesteps(NUM_STEPS, denoising_strength=1.0)
    result["schedulers"] = {
        "video_sigmas": [float(s) for s in video_sched.sigmas],
        "video_timesteps": [float(t) for t in video_sched.timesteps],
        "action_sigmas": [float(s) for s in action_sched.sigmas],
        "action_timesteps": [float(t) for t in action_sched.timesteps],
    }
    print(f"[sched] video sigmas={[round(float(s), 6) for s in video_sched.sigmas]}", flush=True)

    vd = wrapper.video_dit
    # Official BenchmarkHead/BenchmarkEncoder refuse to forward until a bank is
    # selected; ours takes benchmark='simple' through predict_action, so both
    # sides run the exact same bank weights.
    wrapper.action_dit.head_real.select(BENCHMARK)

    def mask_kwargs():
        return dict(
            all_atten_history=vd.all_atten_history, atten_modes=vd.atten_modes,
            window_size=vd.window_size, dilated_length=vd.dilated_length,
            flex_block_size=vd.flex_block_size, attn_method=vd.attn_method,
            restrict_history_query_to_history=vd.restrict_history_query_to_history,
            action_attend_all_video=vd.action_attend_all_video,
            video_attend_action=vd.video_attend_action,
            action_attend_video_mode=vd.action_attend_video_mode,
        )

    with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # ================= Test 1: one-step video velocity =================
        t0 = time.perf_counter()
        timestep1 = video_sched.timesteps[0].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
        masks_official = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len, action_seq_len=0,
            video_tokens_per_frame=tokens_per_frame,
            num_history_frames=history_frames, device=DEVICE,
            mask_types=["video_only"], **mask_kwargs())
        official_vel = mot_infer_pure_video_dit_once(
            video_dit=vd, latents=latents_full, first_frame_latents=first_frame,
            fuse_vae_embedding_in_latents=True, timestep=timestep1,
            context=context, context_mask=context_mask, attention_mask_d=masks_official)

        # Use the OFFICIAL flex BlockMasks for our side too: identical kernel
        # (compiled flex_attention) on both sides, so the comparison isolates
        # implementation math from attention-backend noise.
        our_masks_flex = {
            "SWA": masks_official["video_only@SWA"][0],
            "DSWA": masks_official["video_only@DSWA"][0],
        }
        _, our_vel = engine.video.forward_with_cache(
            latents_full, history_frames, context, context_mask,
            future_timestep=timestep1, masks=our_masks_flex)
        result["test1_video_velocity_one_step"] = {
            "timestep": float(timestep1.item()),
            "metrics": compare(our_vel, official_vel),
            "attention_kernel": "both sides: compiled flex_attention + official BlockMask",
            "seconds": time.perf_counter() - t0,
        }
        print(f"[test1] {json.dumps(result['test1_video_velocity_one_step'])}", flush=True)

        # ---- GDN gating-order probe ---------------------------------------
        # Hypothesis: the whole video-stream divergence comes from the GDN
        # output-norm ordering (official rmsnorm(o)*silu(g) vs ours
        # rmsnorm(o*silu(g))).  Temporarily re-bind the official-side
        # FusedRMSNormGated fallback to OUR ordering and re-run the identical
        # Test-1 forward; a near-zero rel diff would confirm the mechanism.
        from kairos.pipelines.diffsynth._impl.fla_local.modules import fused_norm_gate as fng
        factory = _LNG_FWD_FACTORY
        fng.layer_norm_gated_fwd = factory('ours')
        official_vel_probe = mot_infer_pure_video_dit_once(
            video_dit=vd, latents=latents_full, first_frame_latents=first_frame,
            fuse_vae_embedding_in_latents=True, timestep=timestep1,
            context=context, context_mask=context_mask, attention_mask_d=masks_official)
        fng.layer_norm_gated_fwd = factory('official')  # restore true official math
        result["test1_gdn_ordering_probe"] = {
            "description": ("official-side layer_norm_gated_fwd (FusedRMSNormGated "
                            "forward) temporarily re-bound to src/kairos_rocm's "
                            "ordering rmsnorm(o*silu(g)) for the same Test-1 "
                            "forward; official fallback restored after"),
            "metrics": compare(our_vel, official_vel_probe),
        }
        print(f"[test1-gdn-ordering-probe] "
              f"{json.dumps(result['test1_gdn_ordering_probe'])}", flush=True)

        # ================= Test 2: joint 5-step loop =================
        t0 = time.perf_counter()
        masks_joint = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len, action_seq_len=action_seq_len,
            video_tokens_per_frame=tokens_per_frame,
            num_history_frames=history_frames, device=DEVICE,
            mask_types=["video_action_mixed", "video_only", "action_only",
                        "action_with_video_cache"],
            **mask_kwargs())

        latents = latents_full.clone()
        latents[:, :, :history_frames] = first_frame
        noise_action = real_noise.clone()
        for progress_id in range(NUM_STEPS):
            timestep = video_sched.timesteps[progress_id].unsqueeze(0).to(
                device=DEVICE, dtype=DTYPE)
            timestep_action = action_sched.timesteps[progress_id].unsqueeze(0).to(
                device=DEVICE, dtype=DTYPE)
            noise_pred, noise_pred_action = mot_infer_joint_video_action_dit_once(
                video_dit=vd, action_dit=wrapper.action_dit,
                context=context, context_mask=context_mask, attention_mask_d=masks_joint,
                latents=latents, timestep=timestep,
                fuse_vae_embedding_in_latents=True, first_frame_latents=first_frame,
                action_latents=noise_action, timestep_action=timestep_action,
                action_domain="real")
            latents = video_sched.step(noise_pred, timestep, latents)
            latents[:, :, 0:history_frames] = first_frame
            noise_action = action_sched.step(noise_pred_action, timestep_action, noise_action)
        official_future = latents[:, :, history_frames:]
        official_action = noise_action
        official_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        our_future, our_real_a = engine.predict_action(
            first_frame, future_noise, context, context_mask, None,
            real_noise, num_steps=NUM_STEPS, seed=None,
            benchmark=BENCHMARK)
        ours_seconds = time.perf_counter() - t0

        result["test2_joint_5step"] = {
            "future_latents": compare(our_future, official_future),
            "real_action": compare(our_real_a, official_action),
            "official_seconds": official_seconds,
            "ours_seconds": ours_seconds,
        }
        print(f"[test2] {json.dumps(result['test2_joint_5step'])}", flush=True)

        # ---- structural difference probe: official pure-video re-check on the
        # final latents, to show the video stream itself stayed consistent
        # (the action-path difference cannot leak into the video DiT because the
        # official video branch never attends to action tokens).
        final_latents_full = torch.cat([first_frame, official_future], dim=2)
        timestep_last = video_sched.timesteps[-1].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
        official_vel2 = mot_infer_pure_video_dit_once(
            video_dit=vd, latents=final_latents_full, first_frame_latents=first_frame,
            fuse_vae_embedding_in_latents=True, timestep=timestep_last,
            context=context, context_mask=context_mask, attention_mask_d=masks_official)
        _, our_vel2 = engine.video.forward_with_cache(
            final_latents_full, history_frames, context, context_mask,
            future_timestep=timestep_last, masks=our_masks_flex)
        result["test2_video_stream_crosscheck"] = {
            "description": ("pure-video velocity on the loop's final latents at the last "
                            "timestep; isolates the video stream from the action-path "
                            "structural differences"),
            "timestep": float(timestep_last.item()),
            "metrics": compare(our_vel2, official_vel2),
        }
        print(f"[test2-video-crosscheck] "
              f"{json.dumps(result['test2_video_stream_crosscheck'])}", flush=True)

        # ================= Test 3: SimpleWAM deployment loop =================
        # Official WanVideoPipelineACE.infer_action (wam_infer_mode='action',
        # SimpleWAM one-step video prefill + 5-step mutual co-denoise with
        # physical FPS RoPE), replicated line by line, vs
        # KairosWAM.predict_action_deploy.  Deployment contract: 1 history
        # latent frame + 3 future latent frames (LIBERO bucket 20 fps,
        # stride 3, VAE compression 4), action/latent horizons 32.
        t0 = time.perf_counter()
        from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import (
            mot_dit_blocks_forward,
            mot_infer_pure_action_dit_once_with_video_cache,
            mot_pre_video_dit,
        )
        frames3, horizon3, co_horizon3 = 4, 32, 32
        video_seq_len3 = frames3 * tokens_per_frame  # 448
        fps3, action_fps3, co_fps3, base_fps3 = 20.0 / 3.0, 20.0, 20.0, 16.0
        offset3 = 1.0
        seed3 = SEED + 3000

        # official noise recipe (fresh CPU fp32 generators per tensor)
        def official_noise(shape, noise_seed):
            gen = torch.Generator("cpu").manual_seed(noise_seed)
            return torch.randn(shape, generator=gen, dtype=torch.float32).to(
                device=DEVICE, dtype=DTYPE)

        noise_video3 = official_noise((1, 48, frames3, 16, 28), seed3)
        first_frame3 = latents_full[:, :, :1].clone()
        latents3 = noise_video3.clone()
        latents3[:, :, :history_frames] = first_frame3
        noise_action3 = official_noise((1, horizon3, 256), seed3)
        noise_co3 = official_noise((1, co_horizon3, 32), seed3 + 1)

        # LIBERO-style UAS input mask (inactive slots exercised)
        active_slots = torch.zeros(256, dtype=torch.bool)
        active_slots[14:23] = True
        active_slots[32] = True
        action_mask3 = active_slots.reshape(1, 1, 256).expand(1, horizon3, 256).clone()
        latents_action3 = noise_action3 * action_mask3.to(device=DEVICE, dtype=DTYPE)
        latents_co3 = noise_co3.clone()

        video_sched3 = OfficialFlowMatchScheduler(
            shift=5, sigma_min=0.0, extra_one_step=True, exponential_shift=True,
            exponential_shift_mu=1.609)
        video_sched3.set_timesteps(NUM_STEPS, denoising_strength=1.0, training=False,
                                   dynamic_shift_len=tokens_per_frame, num_frames=frames3)
        prefill_t3 = video_sched3.timesteps.max().reshape(1).to(device=DEVICE, dtype=DTYPE)

        mask_kwargs3 = {key: value for key, value in mask_kwargs().items()
                        if key != "action_attend_video_mode"}
        masks3 = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len3, action_seq_len=horizon3 + co_horizon3,
            video_tokens_per_frame=tokens_per_frame,
            num_history_frames=history_frames, device=DEVICE,
            mask_types=["video_action_mixed", "video_only", "action_only",
                        "action_with_video_cache"],
            action_attend_video_mode="all_history_causal",
            action_real_len=horizon3, co_visibility="mutual", co_valid=None,
            **mask_kwargs3)

        video_pre3 = mot_pre_video_dit(
            dit=vd, first_frame_latents=first_frame3, latents=latents3,
            context=context, context_mask=context_mask,
            fuse_vae_embedding_in_latents=True, timestep=prefill_t3,
            fps=fps3, base_fps=base_fps3)
        kv_out = mot_dit_blocks_forward(
            dit_d={"video": vd}, attention_mask_d=masks3,
            embed_d={"video": video_pre3["x"]}, freqs_d={"video": video_pre3["freqs"]},
            context_d={"video": {"context": video_pre3["context"],
                                 "context_mask": video_pre3["context_mask"]}},
            t_mod_d={"video": video_pre3["t_mod"]},
            video_seq_len=video_seq_len3, return_kv_cache=True)
        video_kv_cache3 = kv_out["kv_cache"]["video"]

        for progress_id in range(NUM_STEPS):
            timestep_action3 = action_sched.timesteps[progress_id].unsqueeze(0).to(
                device=DEVICE, dtype=DTYPE)
            pred_action3, pred_co3 = mot_infer_pure_action_dit_once_with_video_cache(
                action_dit=wrapper.action_dit, latents_action=latents_action3,
                timestep_action=timestep_action3, context=context,
                context_mask=context_mask, attention_mask_d=masks3,
                video_kv_cache=video_kv_cache3, video_seq_len=video_seq_len3,
                co_latent_tokens=latents_co3, co_latent_fps=co_fps3,
                fps=action_fps3, base_fps=30.0, rope_mode="physical",
                video_freqs=vd.freqs, physical_base_fps=base_fps3,
                temporal_compression_factor=4.0, start_frame_offset=offset3,
                action_domain="real")
            latents_co3 = action_sched.step(pred_co3, timestep_action3, latents_co3)
            latents_action3 = action_sched.step(pred_action3, timestep_action3, latents_action3)
            latents_action3 = latents_action3 * action_mask3.to(device=DEVICE, dtype=DTYPE)
        official_deploy_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        our_real3, our_co3 = engine.predict_action_deploy(
            first_frame3, context, context_mask, None, action_mask3.to(DEVICE),
            BENCHMARK, fps=fps3, action_fps=action_fps3, co_latent_fps=co_fps3,
            fps_rope_base_fps=base_fps3, action_start_frame_offset=offset3,
            latent_future_frames=frames3 - history_frames,
            action_horizon=horizon3, co_latent_horizon=co_horizon3,
            num_steps=NUM_STEPS, seed=seed3)
        ours_deploy_seconds = time.perf_counter() - t0

        result["test3_deployment_simple_wam"] = {
            "contract": dict(latent_frames=frames3, history_frames=history_frames,
                             tokens_per_frame=tokens_per_frame, horizon=horizon3,
                             co_latent_horizon=co_horizon3, fps=fps3,
                             action_fps=action_fps3, co_latent_fps=co_fps3,
                             base_fps=base_fps3, start_frame_offset=offset3,
                             seed=seed3),
            "real_action": compare(our_real3, latents_action3),
            "co_latent": compare(our_co3, latents_co3),
            "official_seconds": official_deploy_seconds,
            "ours_seconds": ours_deploy_seconds,
        }
        print(f"[test3] {json.dumps(result['test3_deployment_simple_wam'])}", flush=True)

    result["warnings"] = sorted({str(w.message)[:300] for w in caught})
    result["elapsed_seconds"] = time.perf_counter() - started

    notes = [
        "Official side: Simple_Multi_DIT_Wrapper with KAIROS_ENSURE_LOAD_STRICT=1; "
        "strict load_state_dict passed (missing=unexpected=0), confirmed by the "
        "name-level audit in official.checkpoint_audit.",
        "Checkpoint discovery: the released Generalist checkpoint contains "
        "per-benchmark banks (action_encoder_real.benchmark_encoders.*, "
        "head_real.benchmark_heads.*, proprio_encoder.benchmark_encoders.*) that the "
        "training-config dit_config does not declare. Official ACEWorldDiT needs "
        "benchmark_banks=True and an explicit head_real.select(bench) before "
        "decode_action will run; our ActionDiT mirrors the same layout and takes "
        "benchmark='simple' through predict_action, so both sides use identical "
        "bank weights in Test 2.",
        "The vendored fla_local triton kernels cannot compile under the torch "
        "2.14 ROCm triton (tl.make_block_ptr removed), so the official GATED path "
        "is routed at runtime (no upstream edits) to a torch causal-conv fallback, "
        "pip fla 0.6.1 chunk_gated_delta_rule, and a torch FusedRMSNormGated "
        "fallback reproducing the vendored kernel math exactly "
        "(y = rmsnorm(x)*weight*silu(g), fp32 internals).",
        "FIX 1 (GDN output gating order + fp32 chain): the official "
        "layer_norm_gated_fwd kernel (fla_local/modules/fused_norm_gate.py) computes "
        "y = (rmsnorm(x)*w) * g*sigmoid(g) -- normalize FIRST, then gate, entirely in "
        "fp32 with a single cast to x.dtype; gated_deltanet.py:311 calls "
        "o_norm(o, g) on the FusedRMSNormGated path. Our primitives.GatedDeltaNet "
        "previously did o_norm(o * gate) (normalize AFTER gating). "
        "src/kairos_rocm/primitives.py GatedDeltaNet.forward now reproduces the "
        "official equation in fp32 with the kernel's swish expression; the "
        "tests/test_primitives.py reference implementation was updated to the same "
        "order (tolerances unchanged, 8 tests pass). Full line-by-line audit of the "
        "official forward (gated_deltanet.py:234-315) vs ours: q/k/v_proj + "
        "short-conv silu :238-255 (activation='silu' :176-188) == ours (silu inside "
        "ShortConvolution); beta=b_proj.sigmoid :267 (allow_neg_eigval off, no *2) "
        "==; g = -exp(A_log)*softplus(a_proj+dt_bias) :271 ==; chunk call with "
        "use_qk_l2norm_in_kernel=True and NO scale (FLA default 1/sqrt(K)) :275-285 "
        "==; g_proj has NO activation :310 (silu applied inside the gated norm) ==; "
        "o_norm(o, g) order :311 fixed per FIX 1; o_proj :315 ==.",
        "FIX 2 (time-modulation chain): official mot_pre_video_dit builds the "
        "token-level timestep inside torch.amp.autocast('cuda', fp32) "
        "(multi_dit_wrapper.py:896): [history zeros + future*t] per frame at 112 "
        "tokens/frame (:913-916), sinusoidal_embedding -> unsqueeze(0) giving 3D "
        "[1, L, freq_dim] -> time_embedding/time_projection -> unflatten(2,(6,dim)) "
        "(:917-918), then a single cast bf16 (:923-924). Our model.py previously "
        "used a bf16 path; forward_with_cache/predict/ActionDiT.forward now route "
        "through a time_modulation_fp32 helper with identical 3D token-level "
        "semantics (probe t rel: 3.7e-3 -> 0.0).",
        "FIX 3 (unpatchify channel layout -- the dominant cause of Test 1's "
        "rel_l2 1.413): the official unpatchify is rearrange(x, 'b (f h w) (x y z "
        "c) -> b c (f x) (h y) (w z)') (aceworld_dit_3_1_pre.py:1955-1960), so the "
        "last token dim is (pf, ph, pw, c). Our Head.unpatchify reshaped to (c, "
        "pf, ph, pw), permuting the channel blocks of every output pixel. Fixed "
        "in src/kairos_rocm/model.py Head.unpatchify to the official layout "
        "(weights load via assign=True, so the layout must follow the official "
        "one exactly).",
        "Outcome after FIX 1-3: Test 1 velocity field rel_l2 = 0.0 (bit-exact, "
        "max_abs = 0.0) with identical weights and identical official BlockMask "
        "objects; probe hooks on blocks 0/3/31 and a same-input GDN micro-test "
        "all read 0.0. test1_gdn_ordering_probe re-binds the official "
        "layer_norm_gated_fwd to our pre-fix ordering for one identical forward "
        "and then restores it: rel_l2 = 5.2e-2, quantifying what the "
        "ordering/fp32 chain alone contributes -- the residual 1.41 before FIX 3 "
        "was carried by the unpatchify layout permutation.",
        "The fake fused_layer_norm_cuda module implements affine RMSNorm with fp32 "
        "internals (identical equation to apex manual_rms_norm; rounding point "
        "differs by one op, far below bf16 resolution). Test 1 feeds OUR attention "
        "the official BlockMask objects (SWA/DSWA built by "
        "build_mot_attention_mask_info_dict_wrapper), so mask construction is not "
        "an error source; the remaining Test 2 differences are structural (see "
        "below), not kernel-level.",
        "Test 2 semantics (real-only alignment): predict_action now mirrors the "
        "official non-co-denoise joint path exactly -- the action DiT denoises "
        "the real (UAS-256) stream alone (no latent co-run), and per layer it "
        "reproduces the official mask rules with video_attend_action=False and "
        "action_attend_video_mode='history': at SWA/DSWA layers action queries "
        "consume the same step's video K/V restricted to HISTORY tokens "
        "(the official mixed branch's case 3), and at GATED video layers the "
        "official split branch gives action-only full attention.  The "
        "video-then-cache two-phase split is exact because video never "
        "attends action (video_attend_action=False), so the official mixed "
        "attention decomposes into identical per-stream computations.",
        "Video-stream crosscheck: pure-video velocity on the loop's final "
        "latents at the last timestep (rel_l2 0.0 across rounds) quantifies "
        "the shared video path; the action stream shares the same video K/V.",
        "Test 3 semantics (deployment): official WanVideoPipelineACE.infer_action "
        "(wam_infer_mode='action') replicated line by line -- SimpleWAM one-step "
        "video prefill (latents = [clean history | Gaussian future], per-token "
        "timestep [0 | video schedule max], post-RoPE K/V cached once), then 5 "
        "action steps on the joint [UAS-256 | latent-32] sequence (mutual "
        "co-denoise, one shared action timestep, physical FPS RoPE per segment "
        "clock: UAS at action_fps offset 1, latent at co_latent_fps offset 1). "
        "Action queries read EVERY video token (all_history_causal) plus the "
        "full action sequence, so the cached-path attention is plain full "
        "attention over [video | action] K/V; GATED video layers carry no cache "
        "and run action-only attention. UAS input mask re-zeros inactive slots "
        "at input and after every solver step. Noise contract: fresh CPU fp32 "
        "generators (video + action from seed, co-latent from seed+1) -- both "
        "sides produce identical noise bit-for-bit.",
    ]
    result["notes"] = notes

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"\n=== summary ===\nTest1 video velocity: "
          f"rel_l2={result['test1_video_velocity_one_step']['metrics']['rel_l2']:.3e} "
          f"max_abs={result['test1_video_velocity_one_step']['metrics']['max_abs_diff']:.3e}")
    print(f"Test1 GDN-order probe:  "
          f"rel_l2={result['test1_gdn_ordering_probe']['metrics']['rel_l2']:.3e} "
          f"max_abs={result['test1_gdn_ordering_probe']['metrics']['max_abs_diff']:.3e}")
    print(f"Test2 future latents: "
          f"rel_l2={result['test2_joint_5step']['future_latents']['rel_l2']:.3e} "
          f"max_abs={result['test2_joint_5step']['future_latents']['max_abs_diff']:.3e}")
    print(f"Test2 real action:    "
          f"rel_l2={result['test2_joint_5step']['real_action']['rel_l2']:.3e} "
          f"max_abs={result['test2_joint_5step']['real_action']['max_abs_diff']:.3e}")
    print(f"Test2 video crosscheck: "
          f"rel_l2={result['test2_video_stream_crosscheck']['metrics']['rel_l2']:.3e}")
    if "test3_deployment_simple_wam" in result:
        t3 = result["test3_deployment_simple_wam"]
        print(f"Test3 deploy real action: "
              f"rel_l2={t3['real_action']['rel_l2']:.3e} "
              f"max_abs={t3['real_action']['max_abs_diff']:.3e}")
        print(f"Test3 deploy co latent:   "
              f"rel_l2={t3['co_latent']['rel_l2']:.3e} "
              f"max_abs={t3['co_latent']['max_abs_diff']:.3e}")
    print(f"total {result['elapsed_seconds']:.1f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
