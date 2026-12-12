"""Checkpoint-shaped Kairos 3.2 Video/Action DiT, without CUDA-only imports."""

import math
from typing import Optional

import torch
from torch import nn

from .primitives import (
    Attention,
    GatedDeltaNet,
    apply_rope,
    build_action_physical_rope,
    freqs_cis_at_positions,
    modulate,
    precompute_freqs,
    precompute_freqs_3d,
    sinusoidal_embedding,
)
from .primitives import _FLEX_AVAILABLE as _FLEX_OK

# flex wins only at long sequences; crossover between measured points
# 1950 (slower) and 8190 (faster) tokens, exact value unmeasured.
_FLEX_MIN_TOKENS = 4096

BENCHMARKS = ("libero", "libero_plus", "robocasa50", "robodojo", "robotwin", "simple")
VIDEO_SETTINGS = tuple(
    setting for _ in range(8) for setting in ("SWA", "SWA", "DSWA", "GATED")
)


def build_video_masks(
    frames: int,
    tokens_per_frame: int,
    history_frames: int,
    window_size: int,
    dilated_length: int,
    device: torch.device,
) -> dict:
    """Official SWA/DSWA masks as flex BlockMasks on GPU (banded compute)
    or dense bool masks elsewhere.  Both encode the official history rule:
    history queries never see future keys.

    flex wins only at long L (measured: neutral at 1008 tokens, ~3% slower
    at 1950, 22% faster at 8190), so it is gated at >= _FLEX_MIN_TOKENS; the
    exact crossover is unmeasured.
    """
    length = frames * tokens_per_frame
    bool_masks = {
        setting: video_attention_mask(
            frames, tokens_per_frame, history_frames, setting,
            window_size, dilated_length, device,
        )
        for setting in ("SWA", "DSWA")
    }
    if not (_FLEX_OK and device.type == "cuda" and length >= _FLEX_MIN_TOKENS):
        return bool_masks
    from torch.nn.attention.flex_attention import create_block_mask

    frame_ids = torch.arange(length, device=device) // tokens_per_frame
    history_tokens = min(history_frames * tokens_per_frame, length)

    def swa(_b, _h, qi, ki):
        visible = (frame_ids[qi] - frame_ids[ki]).abs() < window_size
        if history_tokens:
            visible = visible & ~((qi < history_tokens) & (ki >= history_tokens))
        return visible

    def dswa(_b, _h, qi, ki):
        difference = frame_ids[ki] - frame_ids[qi]
        visible = (difference % dilated_length == 0) & (
            (difference // dilated_length).abs() < window_size
        )
        if history_tokens:
            visible = visible & ~((qi < history_tokens) & (ki >= history_tokens))
        return visible

    return {
        "SWA": create_block_mask(swa, None, None, length, length, device=device),
        "DSWA": create_block_mask(dswa, None, None, length, length, device=device),
    }


def normalize_context_mask(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    if mask.ndim == 2:
        return mask[:, None, None, :]
    if mask.ndim != 4:
        raise ValueError(f"context_mask must have 2 or 4 dimensions, got {mask.shape}")
    return mask


def video_attention_mask(
    frames: int,
    tokens_per_frame: int,
    history_frames: int,
    mode: str,
    window_size: int = 3,
    dilated_length: int = 4,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Reference mask from official mot_mask_utils.py::_build_mot_mask_mod."""
    length = frames * tokens_per_frame
    q_frame = torch.arange(frames, device=device)[:, None].expand(frames, tokens_per_frame).reshape(-1)
    k_frame = q_frame[:, None]
    kv_frame = q_frame[None, :]
    q_idx = torch.arange(length, device=device)[:, None]
    kv_idx = torch.arange(length, device=device)[None, :]
    if mode == "FA":
        visible = torch.ones(length, length, dtype=torch.bool, device=device)
    elif mode == "SWA":
        visible = (q_frame[:, None] - kv_frame[None, :]).abs() < window_size
    elif mode == "DSWA":
        difference = kv_frame[None, :] - q_frame[:, None]
        visible = (difference % dilated_length == 0) & (
            (difference // dilated_length).abs() < window_size
        )
    else:
        raise ValueError(mode)
    history_tokens = min(history_frames * tokens_per_frame, length)
    if history_tokens:
        visible &= ~((q_idx < history_tokens) & (kv_idx >= history_tokens))
    return visible


def time_modulation_fp32(time_embedding, time_projection, emb_input, out_dtype):
    """Official mot_pre_video_dit / mot_pre_action_dit run the time-embedding
    chain under fp32 autocast and only afterwards cast to the latent dtype
    (multi_dit_wrapper.py:896/:917-918/:923-924 and :1027).  On CPU the
    autocast is a no-op, matching the older bf16 behaviour of the tests."""
    with torch.amp.autocast(device_type='cuda', dtype=torch.float32,
                            enabled=torch.cuda.is_available()):
        t = time_embedding(emb_input)
        t_mod = time_projection(t)
    return t.to(out_dtype), t_mod.to(out_dtype)


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        attn_hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        setting: str,
        eps: float = 1e-6,
        window_size: int = 3,
        dilated_length: int = 4,
        dual_ffn: bool = False,
    ):
        super().__init__()
        self.setting = setting
        self.dual_ffn = dual_ffn
        self.use_linear_attn = setting == "GATED"
        if self.use_linear_attn:
            self.gated_delta = GatedDeltaNet(dim, num_heads, eps)
        else:
            self.self_attn = Attention(dim, attn_hidden_dim, num_heads, eps)
        self.cross_attn = Attention(dim, attn_hidden_dim, num_heads, eps)
        self.self_attn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.cross_attn_norm = nn.LayerNorm(dim, eps=eps)
        self.ffn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        if dual_ffn:
            self.ffn_latent = nn.Sequential(nn.Linear(dim, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, dim))
            self.ffn_real = nn.Sequential(nn.Linear(dim, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, dim))
        else:
            self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))
        nn.init.normal_(self.modulation, std=dim**-0.5)

    def project(
        self, x: torch.Tensor, freqs: torch.Tensor, t_mod: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        has_sequence = t_mod.ndim == 4
        values = (self.modulation + t_mod).chunk(6, dim=2 if has_sequence else 1)
        if has_sequence:
            values = tuple(value.squeeze(2) for value in values)
        scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = values
        normalized = modulate(self.self_attn_norm(x), shift_msa, scale_msa)
        if self.use_linear_attn:
            q = k = v = None
            gated_out = self.gated_delta(normalized)
        else:
            q, k, v = self.self_attn.project_qkv(normalized, freqs)
            gated_out = None
        return x, q, k, v, gate_msa, shift_mlp, scale_mlp, gate_mlp, gated_out

    def finish(
        self,
        residual: torch.Tensor,
        attention_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        flow: str = "video",
        co_real_len: Optional[int] = None,
    ) -> torch.Tensor:
        if not self.use_linear_attn:
            attention_out = self.self_attn.o(attention_out)
        x = residual + gate_msa * attention_out
        q = self.cross_attn.norm_q(self.cross_attn.q(self.cross_attn_norm(x)))
        k = self.cross_attn.norm_k(self.cross_attn.k(context))
        v = self.cross_attn.v(context)
        x = x + self.cross_attn.o(Attention.attend(q, k, v, self.cross_attn.num_heads, context_mask))
        normalized = modulate(self.ffn_norm(x), shift_mlp, scale_mlp)
        if self.dual_ffn and co_real_len is not None:
            # Official CoDenoiseDomain routing (aceworld_dit_3_1_pre.ffn_forward:
            # 1382-1390): UAS tokens -> ffn_real, latent tokens -> ffn_latent.
            ffn_out = torch.cat(
                (self.ffn_real(normalized[:, :co_real_len]),
                 self.ffn_latent(normalized[:, co_real_len:])), dim=1)
        else:
            ffn = self.ffn_real if flow == "real" else self.ffn_latent if flow == "latent" else self.ffn
            ffn_out = ffn(normalized)
        return x + gate_mlp * ffn_out


class BenchmarkLinear(nn.Linear):
    """Default linear plus checkpoint's real.benchmark_* variants."""

    def __init__(self, in_features: int, out_features: int, names: tuple[str, ...], child_name: str = "benchmark_encoders"):
        super().__init__(in_features, out_features)
        variants = {name: nn.Linear(in_features, out_features) for name in names}
        self.add_module(child_name, nn.ModuleDict(variants))
        self.child_name = child_name

    def benchmark(self, name: Optional[str]) -> nn.Linear:
        return self if name is None else getattr(self, self.child_name)[name]


class BenchmarkProprio(nn.Sequential):
    def __init__(self, proprio_dim: int, text_dim: int, names: tuple[str, ...]):
        super().__init__(nn.Linear(proprio_dim, text_dim), nn.SiLU(), nn.Linear(text_dim, text_dim))
        self.benchmark_encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(proprio_dim, text_dim), nn.SiLU(), nn.Linear(text_dim, text_dim))
            for name in names
        })

    def benchmark(self, name: Optional[str]) -> nn.Sequential:
        return self if name is None else self.benchmark_encoders[name]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # nn.Sequential would also iterate benchmark_encoders, so call only the default stack.
        return nn.Sequential(*list(self)[:3])(x)


class TextTimeEmbedding(nn.Module):
    def __init__(self, dim: int, text_dim: int, freq_dim: int = 256):
        super().__init__()
        self.dim = dim
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

    def context(self, text: torch.Tensor) -> torch.Tensor:
        return self.text_embedding(text)

    def modulation(self, timestep: torch.Tensor) -> torch.Tensor:
        t = self.time_projection(self.time_embedding(sinusoidal_embedding(256, timestep))).unflatten(-1, (6, self.dim))


class VideoDiT(nn.Module):
    def __init__(
        self,
        dim: int = 2560,
        ffn_dim: int = 10240,
        text_dim: int = 4096,
        freq_dim: int = 256,
        num_heads: int = 20,
        num_layers: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        in_dim: int = 48,
        out_dim: int = 48,
        eps: float = 1e-6,
        window_size: int = 3,
        dilated_length: int = 4,
    ):
        super().__init__()
        self.dim, self.num_heads, self.patch_size = dim, num_heads, patch_size
        self.window_size, self.dilated_length = window_size, dilated_length
        self.patch_embedding = nn.Conv3d(in_dim, dim, patch_size, stride=patch_size)
        embeddings = TextTimeEmbedding(dim, text_dim, freq_dim)
        self.text_embedding = embeddings.text_embedding
        self.time_embedding = embeddings.time_embedding
        self.time_projection = embeddings.time_projection
        self.blocks = nn.ModuleList(
            DiTBlock(dim, dim, num_heads, ffn_dim, setting, eps, window_size, dilated_length)
            for setting in VIDEO_SETTINGS[:num_layers]
        )
        self.head = Head(dim, out_dim, patch_size, eps)

    def rope(self, frames: int, height: int, width: int, device: torch.device,
             fps: Optional[float] = None, base_fps: float = 16.0) -> torch.Tensor:
        """Official mot_pre_video_dit temporal RoPE (multi_dit_wrapper.py:935-971).

        fps=None (or fps == base_fps) keeps the cached integer positions
        [0..f-1].  A real fps scales positions by base_fps/fps (Qwen3VL /
        Cosmos3-style physical-clock modulation), reproducing the official
        freqs_cis_at_positions path bit-for-bit at integer positions."""
        f_cache, h_cache, w_cache = precompute_freqs_3d(self.dim // self.num_heads)
        if fps is None or float(fps) == float(base_fps):
            f = f_cache[:frames]
        else:
            f_half = f_cache.shape[-1]
            positions = torch.arange(frames, dtype=torch.float64) * (float(base_fps) / float(fps))
            f = freqs_cis_at_positions(2 * f_half, positions).to(f_cache.dtype)
        f = f.view(frames, 1, 1, -1).expand(frames, height, width, -1)
        h = h_cache[:height].view(1, height, 1, -1).expand(frames, height, width, -1)
        w = w_cache[:width].view(1, 1, width, -1).expand(frames, height, width, -1)
        return torch.cat((f, h, w), -1).reshape(frames * height * width, 1, -1).to(device)

    def build_masks(self, frames: int, tokens_per_frame: int, history_frames: int) -> dict:
        """Pre-build SWA/DSWA masks for reuse across denoise steps."""
        device = next(self.parameters()).device
        return build_video_masks(
            frames, tokens_per_frame, history_frames,
            self.window_size, self.dilated_length, device,
        )

    def forward_with_cache(
        self,
        latents: torch.Tensor,
        history_frames: int,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        future_timestep: float = 1000.0,
        masks: Optional[dict] = None,
        fps: Optional[float] = None,
        base_fps: float = 16.0,
    ) -> tuple[list[dict], torch.Tensor]:
        """One joint forward: per-token timestep, returns K/V cache + velocity.

        History tokens carry t=0 (clean); future tokens carry future_timestep
        (official seperated_timestep with fuse_vae_embedding_in_latents=True).
        The velocity is head-projected and unpatchified back to latent shape,
        matching official mot_post_video_dit.  `masks` (SWA/DSWA dict) may be
        pre-built and reused across denoise steps; it is built on demand
        otherwise.
        """
        context_mask = normalize_context_mask(context_mask)
        x = self.patch_embedding(latents)
        frames, height, width = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        tokens_per_frame = height * width
        token_t = torch.zeros(x.shape[1], device=x.device, dtype=x.dtype)
        if history_frames < frames:
            token_t[history_frames * tokens_per_frame:] = future_timestep
        # Official mot_pre_video_dit runs this chain under fp32 autocast and
        # feeds the embedding as a 3-D batch [1, T, freq_dim]
        # (multi_dit_wrapper.py:896/:913-918/:923); matching the 3-D layout
        # keeps the fp32 GEMM bitwise identical to the official run.
        if torch.is_tensor(future_timestep):
            t_value = future_timestep.reshape(-1)[0]
        else:
            t_value = float(future_timestep)
        future_vals = torch.full(((frames - history_frames) * tokens_per_frame,), t_value,
                                 device=x.device, dtype=x.dtype)
        frame_t = torch.cat([
            torch.zeros(history_frames * tokens_per_frame, device=x.device, dtype=x.dtype),
            future_vals,
        ])
        t, t_mod = time_modulation_fp32(
            self.time_embedding, self.time_projection,
            sinusoidal_embedding(256, frame_t).unsqueeze(0), x.dtype)
        t_mod = t_mod.unflatten(2, (6, self.dim))
        text = self.text_embedding(context)
        freqs = self.rope(frames, height, width, x.device, fps, base_fps)
        if masks is None:
            masks = build_video_masks(
                frames, tokens_per_frame, history_frames,
                self.window_size, self.dilated_length, x.device,
            )
        cache = []
        for block in self.blocks:
            residual, q, k, v, gate, shift, scale, gate_mlp, gated = block.project(x, freqs, t_mod)
            if block.setting in masks:
                out = Attention.attend(q, k, v, self.num_heads, masks[block.setting])
                cache.append({"k": k, "v": v})
            else:
                out = gated
                cache.append(None)
            x = block.finish(residual, out, gate, shift, scale, gate_mlp, text, context_mask)
        velocity = self.head(x, t)
        velocity = self.head.unpatchify(velocity, (frames, height, width))
        return cache, velocity

    def prefill(
        self,
        latents: torch.Tensor,
        history_frames: int,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        future_timestep: float = 1000.0,
        fps: Optional[float] = None,
        base_fps: float = 16.0,
    ) -> list[dict]:
        """One clean-history/noisy-future prefill; retain every layer's K/V."""
        return self.forward_with_cache(
            latents, history_frames, context, context_mask, future_timestep,
            fps=fps, base_fps=base_fps,
        )[0]

    def predict(
        self, latents: torch.Tensor, history_frames: int, context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        context_mask = normalize_context_mask(context_mask)
        x = self.patch_embedding(latents)
        frames, height, width = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        t, t_mod = time_modulation_fp32(
            self.time_embedding, self.time_projection,
            sinusoidal_embedding(256, torch.zeros(frames, device=x.device, dtype=x.dtype)).unsqueeze(0),
            x.dtype)
        t_mod = t_mod.unflatten(2, (6, self.dim))
        text = self.text_embedding(context)
        freqs = self.rope(frames, height, width, x.device)
        masks = build_video_masks(
            frames, height * width, history_frames,
            self.window_size, self.dilated_length, x.device,
        )
        for block in self.blocks:
            residual, q, k, v, gate, shift, scale, gate_mlp, gated = block.project(x, freqs, t_mod)
            if block.setting == "GATED":
                out = gated
            else:
                out = Attention.attend(q, k, v, self.num_heads, masks[block.setting])
            x = block.finish(residual, out, gate, shift, scale, gate_mlp, text, context_mask)
        return self.head.unpatchify(self.head(x, t), (frames, height, width))


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], eps: float):
        super().__init__()
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.empty(1, 2, dim))
        nn.init.normal_(self.modulation, std=dim**-0.5)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Official kairos_dit_v2.Head: t is the pre-projection time embedding,
        # [1, L, dim] per token or [1, dim] scalar.
        if t.ndim == 3:
            shift, scale = (self.modulation.unsqueeze(0) + t.unsqueeze(2)).chunk(2, dim=2)
            return self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        shift, scale = (self.modulation + t).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)

    def unpatchify(self, tokens: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        # Official token layout is (pf, ph, pw, c) — aceworld_dit unpatchify:
        # 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)' (aceworld_dit_3_1_pre.py:1956).
        b = tokens.shape[0]
        f, h, w = grid
        pf, ph, pw = self.patch_size
        c = tokens.shape[-1] // (pf * ph * pw)
        x = tokens.reshape(b, f, h, w, pf, ph, pw, c).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return x.reshape(b, c, f * pf, h * ph, w * pw)


class ActionDiT(nn.Module):
    def __init__(
        self, dim: int = 1024, attn_hidden_dim: int = 2560, text_dim: int = 4096,
        freq_dim: int = 256, num_heads: int = 20, num_layers: int = 32,
        ffn_dim: int = 4096, latent_dim: int = 32, real_dim: int = 256,
        proprio_dim: int = 256, eps: float = 1e-6,
    ):
        super().__init__()
        self.dim, self.num_heads = dim, num_heads
        self.attn_hidden_dim = attn_hidden_dim
        self.action_encoder_latent = nn.Linear(latent_dim, dim)
        self.action_encoder_real = BenchmarkLinear(real_dim, dim, BENCHMARKS)
        self.proprio_encoder = BenchmarkProprio(proprio_dim, text_dim, BENCHMARKS)
        embeddings = TextTimeEmbedding(dim, text_dim, freq_dim)
        self.text_embedding = embeddings.text_embedding
        self.time_embedding = embeddings.time_embedding
        self.time_projection = embeddings.time_projection
        self.blocks = nn.ModuleList(
            DiTBlock(dim, attn_hidden_dim, num_heads, ffn_dim, "FA", eps, dual_ffn=True)
            for _ in range(num_layers)
        )
        self.head_latent = nn.Linear(dim, latent_dim)
        self.head_real = BenchmarkLinear(dim, real_dim, BENCHMARKS, "benchmark_heads")

    def rope(self, length: int, device: torch.device) -> torch.Tensor:
        # Official code recomputes RoPE tables per forward and never registers
        # them as buffers; keeping that contract avoids dtype-cast corruption.
        freqs = precompute_freqs(self.attn_hidden_dim // self.num_heads)
        return freqs[:length].view(length, 1, -1).to(device)

    def physical_freqs(self, seq_len: int, fps: float, device: torch.device,
                       base_fps: float = 16.0, temporal_compression_factor: float = 4.0,
                       start_frame_offset: float = 1.0) -> torch.Tensor:
        """Official build_action_physical_rope on the video DiT's time basis."""
        video_freqs = precompute_freqs_3d(self.attn_hidden_dim // self.num_heads)
        rope = build_action_physical_rope(
            float(fps), seq_len, video_freqs, self.attn_hidden_dim // self.num_heads,
            device, base_fps=base_fps, temporal_compression_factor=temporal_compression_factor,
            start_frame_offset=start_frame_offset,
        )
        return rope.squeeze(0)  # B=1: [seq, 1, head_dim/2]

    def _append_proprio(self, context, context_mask, proprio, benchmark, device):
        if proprio is None:
            return context, context_mask
        if proprio.ndim == 2:
            proprio = proprio.unsqueeze(1)
        proprio_encoder = self.proprio_encoder.benchmark(benchmark)
        proprio_tokens = proprio_encoder(proprio)
        context = torch.cat((context, proprio_tokens), dim=1)
        if context_mask is not None:
            context_mask = torch.cat((context_mask, torch.ones(
                proprio_tokens.shape[0], 1, 1, proprio_tokens.shape[1], dtype=torch.bool, device=device
            )), dim=3)
        return context, context_mask

    def forward_deploy(
        self, real: torch.Tensor, co_latent: Optional[torch.Tensor],
        timestep: torch.Tensor, context: torch.Tensor,
        context_mask: Optional[torch.Tensor], proprio: torch.Tensor,
        video_cache: list[dict], benchmark: Optional[str] = None, *,
        action_fps: float, co_latent_fps: Optional[float] = None,
        base_fps: float = 16.0, temporal_compression_factor: float = 4.0,
        start_frame_offset: float = 1.0, co_latent_start_frame_offset: float = 1.0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Official deployment action update (mot_infer_pure_action_dit_once_
        with_video_cache, SimpleWAM): the joint [UAS | latent] action sequence
        denoises in one pass with physical FPS RoPE per segment clock, attends
        the cached video K/V with action_attend_video_mode='all_history_causal'
        (action queries read EVERY video token) and, under mutual co-denoise,
        full UAS<->latent visibility -- i.e. plain full attention over
        [video | action] K/V.  GATED video layers contribute no cache, so the
        official split branch runs action-only full attention there.

        Returns (pred_real [B,Hr,256], pred_co [B,Hl,32] or None), mirroring
        the official decode_action co-denoise tuple.
        """
        if len(video_cache) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} cache slots, got {len(video_cache)}")
        context_mask = normalize_context_mask(context_mask)
        real_x = self.action_encoder_real.benchmark(benchmark)(real)
        co_x = None if co_latent is None else self.action_encoder_latent(co_latent)
        t, t_mod = time_modulation_fp32(
            self.time_embedding, self.time_projection,
            sinusoidal_embedding(256, timestep), real_x.dtype)
        t_mod = t_mod.unflatten(-1, (6, self.dim))
        context, context_mask = self._append_proprio(
            context, context_mask, proprio, benchmark, real_x.device)
        text = self.text_embedding(context)

        freqs = self.physical_freqs(
            real_x.shape[1], action_fps, real_x.device, base_fps,
            temporal_compression_factor, start_frame_offset)
        if co_x is None:
            x = real_x
        else:
            co_freqs = self.physical_freqs(
                co_x.shape[1], co_latent_fps if co_latent_fps is not None else action_fps,
                real_x.device, base_fps, temporal_compression_factor,
                co_latent_start_frame_offset)
            x = torch.cat((real_x, co_x), dim=1)
            freqs = torch.cat((freqs, co_freqs), dim=0)

        n_real = real_x.shape[1]
        for block, cached in zip(self.blocks, video_cache):
            residual, q, k, v, gate, shift, scale, gate_mlp, _ = block.project(x, freqs, t_mod)
            if cached is None:
                # GATED video layer: official split branch, action-only FA.
                out = Attention.attend(q, k, v, self.num_heads)
            else:
                # all_history_causal + mutual co-denoise => every key visible.
                k_all = torch.cat((cached["k"], k), dim=1)
                v_all = torch.cat((cached["v"], v), dim=1)
                out = Attention.attend(q, k_all, v_all, self.num_heads)
            x = block.finish(residual, out, gate, shift, scale, gate_mlp, text,
                             context_mask, "real", co_real_len=None if co_x is None else n_real)
        head_real = self.head_real.benchmark(benchmark)
        if co_x is None:
            return head_real(x), None
        return head_real(x[:, :n_real]), self.head_latent(x[:, n_real:])

    def forward(
        self, real: torch.Tensor, timestep: torch.Tensor,
        context: torch.Tensor, context_mask: Optional[torch.Tensor],
        proprio: torch.Tensor, video_cache: list[dict], benchmark: Optional[str] = None,
        video_history_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        """Official real-only joint update (infer_video_action_joint, non-co).

        The action sequence is the encoded real (UAS-256) stream alone; the
        official non-co path runs no latent co-flow.  Per layer, mirroring
        mot_dit_blocks_forward with the joint mask flags (video_attend_action
        =False, action_attend_video_mode='history'): at SWA/DSWA layers the
        action queries consume the current step's video K/V restricted to
        history-frame tokens (video_action_mixed mask, case 3); at GATED video
        layers the official split branch runs action-only full attention.

        `video_history_tokens` is the number of leading video K/V tokens that
        belong to history frames (history_frames * tokens_per_frame).  None
        exposes the whole video cache (legacy behaviour, not the official
        joint-loop contract).
        """
        if len(video_cache) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} cache slots, got {len(video_cache)}")
        context_mask = normalize_context_mask(context_mask)
        real_encoder = self.action_encoder_real.benchmark(benchmark)
        x = real_encoder(real)
        freqs = self.rope(x.shape[1], x.device)
        # Official mot_pre_action_dit runs this chain under fp32 autocast
        # (:1027); the global timestep keeps the same [1, ...] shape on both
        # sides, so the fp32 GEMM is bitwise identical.
        t, t_mod = time_modulation_fp32(
            self.time_embedding, self.time_projection,
            sinusoidal_embedding(256, timestep), x.dtype)
        t_mod = t_mod.unflatten(-1, (6, self.dim))
        if proprio is not None:
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(1)
            proprio_encoder = self.proprio_encoder.benchmark(benchmark)
            # Match Kairos' RobotStateEncodeToContext: append in text_dim, then embed.
            proprio_tokens = proprio_encoder(proprio)
            context = torch.cat((context, proprio_tokens), dim=1)
            if context_mask is not None:
                context_mask = torch.cat((context_mask, torch.ones(
                    proprio_tokens.shape[0], 1, 1, proprio_tokens.shape[1], dtype=torch.bool, device=x.device
                )), dim=3)
        text = self.text_embedding(context)
        n = x.shape[1]
        for block, cached in zip(self.blocks, video_cache):
            residual, q, k, v, gate, shift, scale, gate_mlp, _ = block.project(x, freqs, t_mod)
            if cached is None:
                # Video GATED layer: official split branch, action attends
                # only within actions (action_only@FA).
                out = Attention.attend(q, k, v, self.num_heads)
            else:
                k_all = torch.cat((cached["k"], k), dim=1)
                v_all = torch.cat((cached["v"], v), dim=1)
                if video_history_tokens is None:
                    out = Attention.attend(q, k_all, v_all, self.num_heads)
                else:
                    visible = torch.zeros(n, k_all.shape[1], dtype=torch.bool, device=x.device)
                    visible[:, :video_history_tokens] = True  # history video
                    visible[:, k_all.shape[1] - n:] = True    # all action tokens
                    out = Attention.attend(q, k_all, v_all, self.num_heads, visible)
            x = block.finish(residual, out, gate, shift, scale, gate_mlp, text, context_mask, "real")
        return self.head_real.benchmark(benchmark)(x)
