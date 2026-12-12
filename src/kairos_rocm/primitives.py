"""ROCm/PyTorch primitives for the Kairos 3.2 WAM checkpoint.

The reference equations are the official Kairos 3.1 DiT and the FLA
GatedDeltaNet shipped in the same repository.  No apex/flash/fla kernels
are imported here; PyTorch executes them on AMD through HIP.
"""

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


def sinusoidal_embedding(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Match Kairos' float64 construction, then cast to position.dtype."""
    frequencies = 10000 ** (
        -torch.arange(dim // 2, dtype=torch.float64, device=position.device) / (dim // 2)
    )
    angles = torch.outer(position.to(torch.float64), frequencies)
    return torch.cat((angles.cos(), angles.sin()), dim=-1).to(position.dtype)


def precompute_freqs(dim: int, end: int = 4096, theta: float = 10000.0) -> torch.Tensor:
    if dim % 2:
        raise ValueError(f"RoPE dimension must be even, got {dim}")
    frequencies = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2] / dim)
    )
    return torch.polar(torch.ones_like(frequencies), torch.outer(torch.arange(end), frequencies))


def precompute_freqs_3d(
    dim: int, end: int = 4096, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    half = dim // 2
    h_half = half // 3
    w_half = half // 3
    f_half = half - h_half - w_half
    return (
        precompute_freqs(2 * f_half, end, theta),
        precompute_freqs(2 * h_half, end, theta),
        precompute_freqs(2 * w_half, end, theta),
    )


def freqs_cis_at_positions(dim: int, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Official aceworld_dit_3_1_pre.freqs_cis_at_positions: precompute_freqs
    evaluated at arbitrary (possibly fractional) positions; integer positions
    reproduce precompute_freqs(...)[:n] bit-for-bit.  Returns [..., n, dim/2]."""
    positions = positions.double()
    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float64, device=positions.device)[: dim // 2] / dim)
    )
    angles = positions.unsqueeze(-1) * freqs
    return torch.polar(torch.ones_like(angles), angles)


def build_action_physical_rope(
    action_fps: torch.Tensor,
    seq_len: int,
    video_freqs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    action_head_dim: int,
    device: torch.device,
    base_fps: float = 16.0,
    temporal_compression_factor: float = 4.0,
    start_frame_offset: float = 1.0,
) -> torch.Tensor:
    """Official action_physical_rope.build_action_physical_rope.

    Action token j represents the transition to frame j+1 (offset 1).  Its
    position sits on the video's physical latent-frame clock:
    (j + offset) * base_fps / compression / action_fps.  Angles reuse the
    video time-axis unit-time basis exactly (angle of cache row 1), so the
    frequency grid/theta are shared with the video stream.  Returns
    [B, seq, 1, head_dim/2] complex rotations in the video axis layout
    (temporal dims first, spatial dims identity).
    """
    fps = torch.as_tensor(action_fps, dtype=torch.float64, device=device).reshape(-1)
    offsets = torch.full((fps.shape[0],), float(start_frame_offset), dtype=torch.float64, device=device)
    # Official operand order: scalar ratio first, then tensor division by fps.
    step = float(base_fps) / float(temporal_compression_factor) / fps[:, None]
    positions = (
        torch.arange(seq_len, device=device, dtype=torch.float64)[None, :] + offsets[:, None]
    ) * step

    temporal_basis = torch.angle(video_freqs[0][1].to(device)).double()
    angles = positions[..., None] * temporal_basis
    temporal = torch.polar(torch.ones_like(angles), angles).to(video_freqs[0].dtype)
    spatial = torch.ones(
        fps.shape[0], seq_len, video_freqs[1].shape[-1] + video_freqs[2].shape[-1],
        device=device, dtype=temporal.dtype,
    )
    return torch.cat((temporal, spatial), dim=-1).unsqueeze(2)


def apply_rope(x: torch.Tensor, freqs: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Apply complex RoPE to [B,L,H*D]; freqs is [L,1,D/2] or batched
    [B,L,1,D/2] (official physical action RoPE layout)."""
    b, length, width = x.shape
    if freqs.dim() == 4:
        if freqs.shape[1] != length or freqs.shape[0] not in (1, b):
            raise ValueError(f"RoPE length {freqs.shape[1]} != tokens {length}")
    elif freqs.shape[0] != length:
        raise ValueError(f"RoPE length {freqs.shape[0]} != tokens {length}")
    x = x.reshape(b, length, num_heads, -1)
    real_imag = torch.view_as_complex(x.to(torch.float64).reshape(b, length, num_heads, -1, 2))
    rotated = torch.view_as_real(real_imag * freqs).flatten(2)
    return rotated.reshape(b, length, width).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_float = x.float()
        normalized = x_float * torch.rsqrt(x_float.square().mean(-1, keepdim=True) + self.eps)
        # Official FusedRMSNorm (apex fused_layer_norm / manual_rms_norm) keeps
        # the whole x_hat * weight product in fp32 and casts to bf16 once.
        return (normalized * self.weight.float()).to(dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, attn_hidden_dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        if attn_hidden_dim % num_heads:
            raise ValueError("attention width must be divisible by num_heads")
        self.dim = dim
        self.attn_hidden_dim = attn_hidden_dim
        self.num_heads = num_heads
        self.head_dim = attn_hidden_dim // num_heads
        self.q = nn.Linear(dim, attn_hidden_dim)
        self.k = nn.Linear(dim, attn_hidden_dim)
        self.v = nn.Linear(dim, attn_hidden_dim)
        self.o = nn.Linear(attn_hidden_dim, dim)
        self.norm_q = RMSNorm(attn_hidden_dim, eps)
        self.norm_k = RMSNorm(attn_hidden_dim, eps)

    def project_qkv(
        self, x: torch.Tensor, freqs: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        if freqs is not None:
            q = apply_rope(q, freqs, self.num_heads)
            k = apply_rope(k, freqs, self.num_heads)
        return q, k, self.v(x)

    @staticmethod
    def attend(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_heads: int,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, q_len, width = q.shape
        kv_len = k.shape[1]
        q = q.reshape(b, q_len, num_heads, -1).transpose(1, 2)
        k = k.reshape(b, kv_len, num_heads, -1).transpose(1, 2)
        v = v.reshape(b, kv_len, num_heads, -1).transpose(1, 2)
        if attn_mask is not None and attn_mask.__class__.__name__ == "BlockMask":
            # Official fast path: flex_attention with a banded BlockMask
            # (torch.compile'd).  Default scale matches SDPA (1/sqrt(D)).
            out = compiled_flex_attention()(q, k, v, block_mask=attn_mask)
        else:
            if attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[2] == 1:
                # Accept [B,1,1,S] padding masks and expand over queries.
                attn_mask = attn_mask.expand(b, attn_mask.shape[1], q_len, attn_mask.shape[-1])
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return out.transpose(1, 2).reshape(b, q_len, width)


class ShortConvolution(nn.Module):
    """Depthwise causal convolution with SiLU and FLA-compatible weight layout."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Official FLA kernel accumulates x[t+i] * weight[W-1+i], i=-(W-1)..0.
        y = F.conv1d(x.transpose(1, 2), self.weight, padding=self.kernel_size - 1, groups=self.channels)
        return F.silu(y[:, :, : x.shape[1]].transpose(1, 2))


def l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # FLA's normalize uses rsqrt(sum(x^2)+eps), not mean(x^2).
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


def gated_delta_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential reference for the Gated Delta Rule.

    Inputs are [B,T,H,K], [B,T,H,V], [B,T,H], [B,T,H].  q and k are
    already L2-normalized.  Returns [B,T,H,V] and final state [B,H,K,V].
    This intentionally favors transparency over speed.

    scale mirrors the official FLA chunk kernel default (``1/sqrt(K)`` on
    the per-step ``q @ S`` readout); pass None for the raw recurrence.
    """
    b, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    state = q.new_zeros(b, heads, key_dim, value_dim, dtype=torch.float32)
    outputs = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        for t in range(start, end):
            q_t = q[:, t].float()
            k_t = k[:, t].float()
            v_t = v[:, t].float()
            decay = g[:, t].float().exp().unsqueeze(-1).unsqueeze(-1)
            state = state * decay
            prediction = torch.einsum("bhk,bhkv->bhv", k_t, state)
            delta = beta[:, t].float().unsqueeze(-1) * (v_t - prediction)
            state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            out_t = torch.einsum("bhk,bhkv->bhv", q_t, state)
            if scale is not None:
                out_t = out_t * scale
            outputs.append(out_t)
    return torch.stack(outputs, dim=1).to(q.dtype), state


try:  # Official Kairos calls the same Triton kernels via its vendored FLA.
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk
except ImportError:  # pragma: no cover - CPU-only environments
    _fla_chunk = None

try:  # Official fast path for windowed video attention (flex BlockMask).
    from torch.nn.attention.flex_attention import (
        BlockMask as _FlexBlockMask,
        flex_attention as _flex_attention,
    )
    _FLEX_AVAILABLE = True
except ImportError:  # pragma: no cover - older torch
    _FlexBlockMask = None
    _FLEX_AVAILABLE = False

_compiled_flex = None


def compiled_flex_attention():
    """Lazy torch.compile(flex_attention); compiled once per process."""
    global _compiled_flex
    if _compiled_flex is None:
        _compiled_flex = torch.compile(_flex_attention, dynamic=False)
    return _compiled_flex


class GatedDeltaNet(nn.Module):
    """Kairos/FLA GatedDeltaNet with the checkpoint's exact parameter names."""

    def __init__(self, dim: int = 2560, num_heads: int = 20, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # 3.2 weights expand keys 2x and values 4x relative to the input width.
        self.head_k_dim = self.head_dim * 2
        self.key_dim = self.head_k_dim * num_heads
        self.head_v_dim = self.head_k_dim * 2
        self.value_dim = self.head_v_dim * num_heads
        self.q_proj = nn.Linear(dim, self.key_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.key_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.value_dim, bias=False)
        self.g_proj = nn.Linear(dim, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, dim, bias=False)
        self.a_proj = nn.Linear(dim, num_heads, bias=False)
        self.b_proj = nn.Linear(dim, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(num_heads))
        self.dt_bias = nn.Parameter(torch.empty(num_heads))
        nn.init.uniform_(self.A_log, 0, 16)
        nn.init.zeros_(self.dt_bias)
        self.q_conv1d = ShortConvolution(self.key_dim)
        self.k_conv1d = ShortConvolution(self.key_dim)
        self.v_conv1d = ShortConvolution(self.value_dim)
        self.o_norm = RMSNorm(self.head_v_dim, eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_conv1d(self.q_proj(x)).reshape(*x.shape[:2], self.num_heads, self.head_k_dim)
        k = self.k_conv1d(self.k_proj(x)).reshape(*x.shape[:2], self.num_heads, self.head_k_dim)
        v = self.v_conv1d(self.v_proj(x)).reshape(*x.shape[:2], self.num_heads, self.head_v_dim)
        beta = self.b_proj(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        if _fla_chunk is not None and x.is_cuda:
            # Official layer contract: un-normalized q/k go in and the kernel
            # applies L2 norm + the 1/sqrt(K) readout scale internally.
            o, _ = _fla_chunk(q=q, k=k, v=v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        else:
            o, _ = gated_delta_recurrence(
                l2_normalize(q), l2_normalize(k), v, g, beta, scale=self.head_k_dim**-0.5
            )
        gate = self.g_proj(x).reshape(*x.shape[:2], self.num_heads, self.head_v_dim)
        # Official order (fla_local gated_deltanet.py:311 + fused_norm_gate.py
        # kernel): o = (RMSNorm(o) * weight) * silu(g) -- normalize first, then
        # apply the gate; silu lives inside the official norm kernel.  The
        # official layer_norm_gated_fwd keeps the whole chain in fp32 and casts
        # to x.dtype once, so we do the same to stay bit-identical.
        o32 = o.float()
        o32 = o32 * torch.rsqrt(o32.square().mean(-1, keepdim=True) + self.o_norm.eps)
        o32 = o32 * self.o_norm.weight.float()
        # Same swish expression as the official layer_norm_gated_fwd fallback
        # (numerical check script) so the two chains are bit-identical.
        gate32 = gate.float()
        o32 = o32 * (gate32 * torch.sigmoid(gate32))
        o = o32.to(x.dtype)
        return self.o_proj(o.reshape(*x.shape[:2], self.value_dim))
