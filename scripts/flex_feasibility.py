"""Feasibility probe: flex_attention banded SWA vs SDPA+bool mask.

Official Kairos uses flex_attention BlockMask for its windowed video
attention; this repro currently pays O(L^2) score computation through
SDPA bool masks.  This probe checks whether flex_attention works on
gfx1151 (ROCm Triton) and whether it is worth an integration PR.
"""
import time

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

device = torch.device("cuda")
dtype = torch.bfloat16
frames, tokens_per_frame, window = 9, 112, 3
L = frames * tokens_per_frame

q = torch.randn(1, 20, L, 128, device=device, dtype=dtype)
k = torch.randn(1, 20, L, 128, device=device, dtype=dtype)
v = torch.randn(1, 20, L, 128, device=device, dtype=dtype)

# Reference mask semantics from video_attention_mask(mode='SWA'):
# |q_frame - kv_frame| < window.
frame_ids = torch.arange(L, device=device) // tokens_per_frame  # [L]
bool_mask = (frame_ids[:, None] - frame_ids[None, :]).abs() < window  # [L, L] bool


def sdpa_ref(q, k, v, mask):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def swa_mod_b(batch, head, q_idx, kv_idx):
    return (q_idx // tokens_per_frame - kv_idx // tokens_per_frame).abs() < window


compiled_flex = torch.compile(flex_attention, dynamic=False)

with torch.inference_mode():
    start = time.perf_counter()
    ref = sdpa_ref(q, k, v, bool_mask)
    torch.cuda.synchronize()
    print(f"SDPA bool-mask forward: {time.perf_counter() - start:.3f}s")

    start = time.perf_counter()
    block_mask = create_block_mask(swa_mod_b, None, None, L, L, device=device)
    print(f"create_block_mask: {time.perf_counter() - start:.3f}s")

    start = time.perf_counter()
    out = compiled_flex(q, k, v, block_mask=block_mask)
    torch.cuda.synchronize()
    print(f"flex compiled first call: {time.perf_counter() - start:.3f}s")

    times = []
    for _ in range(3):
        start = time.perf_counter()
        out = compiled_flex(q, k, v, block_mask=block_mask)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    print(f"flex warm: min {min(times):.4f}s")

    diff = (out.float() - ref.float()).abs()
    print(f"max |flex - sdpa| = {diff.max().item():.4f} (bf16 tolerance expected ~1e-2)")
    print("finite:", bool(torch.isfinite(out).all()))
