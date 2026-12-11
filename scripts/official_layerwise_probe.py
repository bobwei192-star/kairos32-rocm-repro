"""Layer-wise divergence probe: official vs our video DiT, block by block.

Reuses the stubs/patches of official_numerical_check (importing it runs the
module-level setup but not main).  Builds both models, runs the identical
Test-1 one-step video forward on each side, and compares intermediate
activations: time_projection, text_embedding, per-block input/output, and
per-block sub-modules (self_attn, gated_delta, ffn, cross_attn).
Writes results/official_layerwise_probe.json.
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
    mot_infer_pure_video_dit_once,
)
from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper_mask_utils import (  # noqa: E402
    build_mot_attention_mask_info_dict_wrapper,
)
from kairos_rocm.model import Attention  # noqa: E402
from load_checkpoint import load_checkpoint as load_our_checkpoint  # noqa: E402

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
TOKENS = 224


def rel(a, b):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    denom = b.norm()
    return {"rel_l2": float((a - b).norm() / denom),
            "max_abs": float((a - b).abs().max()),
            "a_norm": float(a.norm()), "b_norm": float(denom)}


def main():
    wrapper = Simple_Multi_DIT_Wrapper_Wrapper = None
    from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import (
        Simple_Multi_DIT_Wrapper)
    wrapper = Simple_Multi_DIT_Wrapper(**onc.dit_configs())
    wrapper.to(device=DEVICE, dtype=DTYPE).eval()
    vd = wrapper.video_dit

    our_video, our_action = load_our_checkpoint(onc.CHECKPOINT, device="cuda")
    from kairos_rocm.pipeline import KairosWAM
    engine = KairosWAM(our_video, our_action, DEVICE, DTYPE)

    gen = torch.Generator(device="cuda").manual_seed(0)
    latents = torch.randn(1, 48, 2, 16, 28, device=DEVICE, dtype=DTYPE, generator=gen)
    context = torch.randn(1, 23, 4096, device=DEVICE, dtype=DTYPE, generator=gen)
    real_noise = torch.randn(1, 32, 256, device=DEVICE, dtype=DTYPE, generator=gen)
    latent_noise = torch.randn(1, 32, 32, device=DEVICE, dtype=DTYPE, generator=gen)
    del real_noise, latent_noise
    context_mask = torch.ones(1, 23, dtype=torch.bool, device=DEVICE)
    first_frame = latents[:, :, :1].clone()
    timestep = torch.tensor([1000.0], device=DEVICE, dtype=DTYPE)
    from kairos_rocm.primitives import sinusoidal_embedding

    def kw():
        return dict(all_atten_history=vd.all_atten_history, atten_modes=vd.atten_modes,
                    window_size=vd.window_size, dilated_length=vd.dilated_length,
                    flex_block_size=vd.flex_block_size, attn_method=vd.attn_method,
                    restrict_history_query_to_history=vd.restrict_history_query_to_history,
                    action_attend_all_video=vd.action_attend_all_video,
                    video_attend_action=vd.video_attend_action,
                    action_attend_video_mode=vd.action_attend_video_mode)

    masks_official = build_mot_attention_mask_info_dict_wrapper(
        video_seq_len=TOKENS, action_seq_len=0, video_tokens_per_frame=112,
        num_history_frames=1, device=DEVICE, mask_types=["video_only"], **kw())

    # ---- official hooks ----------------------------------------------------
    off = {}
    def _first_tensor(v):
        if isinstance(v, torch.Tensor):
            return v
        if isinstance(v, (tuple, list)):
            for item in v:
                t = _first_tensor(item)
                if t is not None:
                    return t
        return None
    def mk_hook(store, key):
        def hook(_m, _i, out):
            t = _first_tensor(out)
            if t is not None:
                store[key] = t.detach().float().cpu()
            else:
                store[key + ":RAW"] = str(type(out))
            return None
        return hook
    def mk_pre(store, key):
        def pre(_m, args):
            t = _first_tensor(args)
            if t is not None:
                store[f"{key}:in"] = t.detach().float().cpu()
                if key == "block3:cin":
                    print(f"[cin-hook] trigger norm={float(t.float().norm()):.0f}")
            else:
                store[key + ":inRAW"] = str(tuple(type(a).__name__ for a in args))
            return None
        return pre

    for i, block in enumerate(vd.blocks):
        # Residual-stream probes: the three RMSNorms are called via
        # Module.__call__ inside the official block forward, so pre-hooks
        # capture the stream at block entry / after self-attn / after
        # cross-attn without touching the inline forward.
        block.self_attn_norm.register_forward_pre_hook(mk_pre(off, f"block{i}:sin"))
        block.cross_attn_norm.register_forward_pre_hook(mk_pre(off, f"block{i}:cin"))
        block.ffn_norm.register_forward_pre_hook(mk_pre(off, f"block{i}:fin"))
        if hasattr(block, "gated_delta"):
            block.gated_delta.register_forward_pre_hook(mk_pre(off, f"block{i}:gdn_in"))
            block.gated_delta.register_forward_hook(mk_hook(off, f"block{i}:gdn"))
        block.ffn.register_forward_pre_hook(mk_pre(off, f"block{i}:ffn_in"))
        block.ffn.register_forward_hook(mk_hook(off, f"block{i}:ffn"))
        block.cross_attn.register_forward_pre_hook(mk_pre(off, f"block{i}:xattn_in"))
        block.cross_attn.register_forward_hook(mk_hook(off, f"block{i}:xattn"))
    vd.time_projection.register_forward_hook(mk_hook(off, "tmod"))
    vd.text_embedding.register_forward_hook(mk_hook(off, "text"))

    with torch.no_grad():
        official_vel = mot_infer_pure_video_dit_once(
            video_dit=vd, latents=latents, first_frame_latents=first_frame,
            fuse_vae_embedding_in_latents=True, timestep=timestep,
            context=context, context_mask=context_mask, attention_mask_d=masks_official)
    print("official hook keys captured:", len(off),
          sorted(k for k in off if k.endswith(('RAW', 'inRAW')))[:6])

    # ---- our forward with captures ----------------------------------------
    ours = {}
    v = engine.video
    # Use the OFFICIAL flex BlockMasks so both sides run the same attention
    # kernel -- remaining differences are then purely implementation math.
    masks_ours = {
        "SWA": masks_official["video_only@SWA"][0],
        "DSWA": masks_official["video_only@DSWA"][0],
    }
    # Wrap block3.finish to see what the finish actually receives.
    _orig_finish = v.blocks[3].finish
    def _dbg_finish(residual, attention_out, gate_msa, shift_mlp, scale_mlp,
                    gate_mlp, context, context_mask, flow="video"):
        print(f"[finish-dbg] use_linear={v.blocks[3].use_linear_attn} "
              f"attn norm={float(attention_out.float().norm()):.0f} "
              f"gate norm={float(gate_msa.float().norm()):.0f} "
              f"residual norm={float(residual.float().norm()):.0f}")
        out = _orig_finish(residual, attention_out, gate_msa, shift_mlp, scale_mlp,
                           gate_mlp, context, context_mask, flow)
        print(f"[finish-dbg] returned norm={float(out.float().norm()):.0f}")
        return out
    v.blocks[3].finish = _dbg_finish
    for i, block in enumerate(v.blocks):
        block.self_attn_norm.register_forward_pre_hook(mk_pre(ours, f"block{i}:sin"))
        block.cross_attn_norm.register_forward_pre_hook(mk_pre(ours, f"block{i}:cin"))
        block.ffn_norm.register_forward_pre_hook(mk_pre(ours, f"block{i}:fin"))
        if hasattr(block, "gated_delta"):
            block.gated_delta.register_forward_pre_hook(mk_pre(ours, f"block{i}:gdn_in"))
            block.gated_delta.register_forward_hook(mk_hook(ours, f"block{i}:gdn"))
        block.ffn.register_forward_pre_hook(mk_pre(ours, f"block{i}:ffn_in"))
        block.ffn.register_forward_hook(mk_hook(ours, f"block{i}:ffn"))
    with torch.no_grad():
        x = v.patch_embedding(latents)
        f, h, w = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        token_t = torch.zeros(x.shape[1], device=x.device, dtype=x.dtype)
        token_t[112:] = timestep
        from kairos_rocm.model import time_modulation_fp32
        # Same chain as forward_with_cache: token-level values, 3-D embedding,
        # fp32 autocast (official multi_dit_wrapper.py:913-918).
        frame_t = torch.cat([torch.zeros(112, device=x.device, dtype=DTYPE),
                             torch.full((112,), float(timestep), device=x.device, dtype=DTYPE)])
        t, t_mod = time_modulation_fp32(
            v.time_embedding, v.time_projection,
            sinusoidal_embedding(256, frame_t).unsqueeze(0), x.dtype)
        t_mod = t_mod.unflatten(2, (6, v.dim))
        ours["tmod"] = t_mod.detach().float().cpu()
        text = v.text_embedding(context)
        ours["text"] = text.detach().float().cpu()
        freqs = v.rope(f, h, w, x.device)
        for i, block in enumerate(v.blocks):
            ours[f"block{i}:in"] = x.detach().float().cpu()
            residual, q, k, vv, gate, shift, scale, gate_mlp, gated = \
                block.project(x, freqs, t_mod)
            if i == 3:
                print(f"[manual] b3 setting={block.setting} "
                      f"gate norm={float(gate.float().norm()):.0f} "
                      f"gated norm={float(gated.float().norm()):.0f} "
                      f"residual norm={float(residual.float().norm()):.0f} "
                      f"manual_gate_incr norm={float((gate*gated).float().norm()):.0f}")
            if block.setting in masks_ours:
                out = Attention.attend(q, k, vv, v.num_heads, masks_ours[block.setting])
                ours[f"block{i}:sa_in"] = q.detach().float().cpu()  # post-rope q
                ours[f"block{i}:attn_pre_o"] = out.detach().float().cpu()
                ours[f"block{i}:attn"] = block.self_attn.o(out).detach().float().cpu()
            else:
                out = gated
                ours[f"block{i}:gdn"] = gated.detach().float().cpu()
            if i == 3:
                after_gate = residual + gate * gated
                print(f"[manual] b3 after_gate norm={float(after_gate.float().norm()):.0f} "
                      f"manual gated norm={float(gated.float().norm()):.0f} "
                      f"manual gate norm={float(gate.float().norm()):.0f} "
                      f"incr norm={float((gate*gated).float().norm()):.0f}")
                ours["block3:manual_gated"] = gated.detach().float().cpu()
                ours["block3:manual_gate"] = gate.detach().float().cpu()
                ours["block3:manual_after_gate"] = after_gate.detach().float().cpu()
            x = block.finish(residual, out, gate, shift, scale, gate_mlp, text,
                             context_mask)
            ours[f"block{i}:out"] = x.detach().float().cpu()
        # Final velocity through our head, compare against the official run's
        # return value (same forward, same inputs).
        vel = v.head(x, t)
        vel = v.head.unpatchify(vel, (f, h, w))
        print(f"[manual] velocity rel vs official = "
              f"{rel(vel.detach().float().cpu(), official_vel.detach().float().cpu())['rel_l2']:.3e} "
              f"(norms {float(vel.float().norm()):.0f} vs "
              f"{float(official_vel.float().norm()):.0f})")

    # ---- comparisons -------------------------------------------------------
    report = {"tmod": rel(ours["tmod"], off["tmod"]),
              "text": rel(ours["text"], off["text"])}
    print(f"tmod  rel_l2={report['tmod']['rel_l2']:.3e}  "
          f"text rel_l2={report['text']['rel_l2']:.3e}")
    for i in range(32):
        row = {}
        for key in ("sin", "cin", "fin", "ffn_in", "ffn", "gdn", "xattn_in", "xattn",
                    "gdn_in"):
            for suffix in (":in", ""):  # mk_pre stores "<key>:in"
                k = f"block{i}:{key}{suffix}"
                if k in ours and k in off:
                    row[key] = rel(ours[k], off[k])
        cells = " ".join(f"{k}={d['rel_l2']:.2e}" for k, d in row.items())
        print(f"block{i:02d} {cells}")
        report[f"block{i}"] = row

    # ---- GDN micro-test: identical input into both GDN modules -------------
    micro = {}
    # Micro-test on DEEPCOPIED modules: calling the live block3 modules would
    # fire their registered hooks and overwrite the real-forward captures.
    # (deepcopy carries the _forward_hooks dicts along, so strip them.)
    import copy
    def _bare(module):
        clone = copy.deepcopy(module).eval()
        for m in clone.modules():
            m._forward_hooks.clear()
            m._forward_pre_hooks.clear()
            m._forward_hooks_with_kwargs.clear()
            m._forward_pre_hooks_with_kwargs.clear()
        return clone
    o_gdn = _bare(vd.blocks[3].gated_delta)
    m_gdn = _bare(v.blocks[3].gated_delta)
    x_in = torch.randn(1, TOKENS, 2560, device=DEVICE, dtype=DTYPE,
                       generator=torch.Generator(device="cuda").manual_seed(7))

    def gdn_hooks(module, tag):
        module.q_conv1d.register_forward_hook(mk_hook(micro, f"{tag}:q_conv"))
        module.k_conv1d.register_forward_hook(mk_hook(micro, f"{tag}:k_conv"))
        module.v_conv1d.register_forward_hook(mk_hook(micro, f"{tag}:v_conv"))
        if hasattr(module, "o_norm"):
            module.o_norm.register_forward_hook(mk_hook(micro, f"{tag}:o_norm"))
        if hasattr(module, "o_proj"):
            module.o_proj.register_forward_hook(mk_hook(micro, f"{tag}:o_proj_pre_in"))
    gdn_hooks(o_gdn, "official:micro")
    gdn_hooks(m_gdn, "ours:micro")
    with torch.no_grad():
        o_out = o_gdn(x_in)
        m_out = m_gdn(x_in)
    micro["official:micro:out"] = _first_tensor(o_out).detach().float().cpu() \
        if not isinstance(o_out, torch.Tensor) else o_out.detach().float().cpu()
    micro["ours:micro:out"] = _first_tensor(m_out).detach().float().cpu() \
        if not isinstance(m_out, torch.Tensor) else m_out.detach().float().cpu()
    print(f"[gdn-micro] out rel_l2="
          f"{rel(micro['ours:micro:out'], micro['official:micro:out'])['rel_l2']:.3e}")
    for stage in ("q_conv", "k_conv", "v_conv", "o_norm", "o_proj_pre_in"):
        ko, km = f"official:micro:{stage}", f"ours:micro:{stage}"
        if ko in micro and km in micro:
            r = rel(micro[km], micro[ko])
            print(f"[gdn-micro] {stage} rel_l2={r['rel_l2']:.3e} "
                  f"shape={list(micro[km].shape)}")
        else:
            print(f"[gdn-micro] {stage}: captured official={ko in micro} "
                  f"ours={km in micro}")
    report["gdn_micro"] = {k: (rel(micro[f"ours:micro:{s}"], micro[f"official:micro:{s}"])
                               if f"ours:micro:{s}" in micro and f"official:micro:{s}" in micro
                               else None)
                           for s in ("out", "q_conv", "k_conv", "v_conv", "o_norm",
                                     "o_proj_pre_in")}

    # ---- block3 difference decomposition -----------------------------------
    # cin (= cross_attn_norm input) jumps from sin=1.3e-2 to 2.4e-1 inside the
    # first GATED block.  Recompute the self-attn gate combination offline:
    #   x_after_gate = x_in + gate_msa * gdn_out
    # and split the difference into (Δgate·a_off) + gate_ours·(Δa).
    def unflatten_tmod(t):
        t = t.detach().float().cpu()
        if t.ndim == 2:      # [T, 6*dim]
            t = t.view(t.shape[0], 6, -1).unsqueeze(0)
        elif t.ndim == 3:    # [1, T, 6*dim]
            t = t.view(1, t.shape[1], 6, -1)
        return t             # [1, T, 6, dim]

    tmod_o = unflatten_tmod(off["tmod"])
    tmod_u = unflatten_tmod(ours["tmod"])
    mod_o = vd.blocks[3].modulation.detach().float().cpu()
    mod_u = v.blocks[3].modulation.detach().float().cpu()
    gate_o = (mod_o + tmod_o).chunk(6, dim=2)[2].squeeze(2)
    gate_u = (mod_u + tmod_u).chunk(6, dim=2)[2].squeeze(2)
    x_in_o = off["block3:sin:in"]
    x_in_u = ours["block3:sin:in"]
    a_o = off["block3:gdn"]
    a_u = ours["block3:gdn"]
    after_o = x_in_o + gate_o * a_o
    after_u = x_in_u + gate_u * a_u
    delta = after_o - after_u
    term_gate = (gate_o - gate_u) * a_o          # modulation/t-embedding path
    term_attn = gate_u * (a_o - a_u)             # GDN output path
    xattn_gap = off.get("block3:xattn") is None
    decomp = {
        "sin_rel": rel(x_in_u, x_in_o),
        "cin_recomputed_rel": rel(after_u, after_o),
        "gate_msa_rel": rel(gate_u, gate_o),
        "gdn_in_rel": rel(ours["block3:gdn_in:in"], off["block3:gdn_in:in"]),
        "gdn_out_rel": rel(a_u, a_o),
        "a_off_norm": float(a_o.norm()), "a_ours_norm": float(a_u.norm()),
        "x_in_norm": float(x_in_o.norm()),
        "term_gate_share": float(term_gate.norm() / delta.norm()),
        "term_attn_share": float(term_attn.norm() / delta.norm()),
        "cin_measured_rel": rel(ours["block3:cin:in"], off["block3:cin:in"]),
    }
    report["block3_decomposition"] = decomp
    print("[block3-decomp] " + json.dumps(decomp))
    print(f"[block3-decomp] xattn hook captured on official side: {not xattn_gap}")

    # Sanity: does the measured cross_attn_norm input equal x_in + gate*gdn?
    cin_o = off["block3:cin:in"]
    cin_u = ours["block3:cin:in"]
    incr_o = cin_o - x_in_o
    incr_u = cin_u - x_in_u
    gate_incr_o = gate_o * a_o
    gate_incr_u = gate_u * a_u
    sanity = {
        "measured_incr_off_norm": float(incr_o.norm()),
        "gate_incr_off_norm": float(gate_incr_o.norm()),
        "measured_incr_ours_norm": float(incr_u.norm()),
        "gate_incr_ours_norm": float(gate_incr_u.norm()),
        "measured_vs_computed_off_rel": rel(incr_o, gate_incr_o),
        "measured_vs_computed_ours_rel": rel(incr_u, gate_incr_u),
    }
    report["block3_gate_sanity"] = sanity
    print("[block3-gate-sanity] " + json.dumps(sanity))

    # Which modulation chunk does each side actually multiply?  Recover the
    # effective gate from the measured increment and correlate it against all
    # six chunk components.
    def gate_probe(incr, a, mod, tmod, tag):
        mask = a.abs() > 1e-2
        ratio = (incr / a)[mask]                    # measured effective gate
        chunks = (mod + tmod).chunk(6, dim=2)
        out = {"ratio_norm": float(ratio.norm()),
               "ratio_mean": float(ratio.mean()), "ratio_std": float(ratio.std())}
        for idx, name in enumerate(("scale_msa", "shift_msa", "gate_msa",
                                    "scale_mlp", "shift_mlp", "gate_mlp")):
            g = chunks[idx].squeeze(2).expand_as(a)[mask]
            c = torch.corrcoef(torch.stack([ratio, g]))[0, 1]
            out[f"corr_{name}"] = float(c)
        print(f"[gate-probe {tag}] " + json.dumps(out))
        return out

    report["gate_probe_official"] = gate_probe(incr_o, a_o, mod_o, tmod_o, "official")
    report["gate_probe_ours"] = gate_probe(incr_u, a_u, mod_u, tmod_u, "ours")

    # Direct correlation scan: which chunk index k makes corr(incr, g_k*a) max?
    def gate_scan(incr, a, mod, tmod, tag):
        chunks = (mod + tmod).chunk(6, dim=2)
        out = {}
        for idx, name in enumerate(("scale_msa", "shift_msa", "gate_msa",
                                    "scale_mlp", "shift_mlp", "gate_mlp")):
            cand = (chunks[idx].squeeze(2) * a).flatten()
            c = torch.corrcoef(torch.stack([incr.flatten(), cand]))[0, 1]
            out[name] = float(c)
        best = max(out, key=out.get)
        print(f"[gate-scan {tag}] best={best} " + json.dumps(out))
        return out

    report["gate_scan_official"] = gate_scan(incr_o, a_o, mod_o, tmod_o, "official")
    report["gate_scan_ours"] = gate_scan(incr_u, a_u, mod_u, tmod_u, "ours")

    # ---- decisive: replicate official block3 line by line -------------------
    # Run the official mot_pre_video_dit to get the exact tensors the blocks
    # receive, then execute block 3's math step by step and compare each step
    # against the hook captures.
    from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import mot_pre_video_dit
    with torch.no_grad():
        pre = mot_pre_video_dit(
            dit=vd, first_frame_latents=first_frame, latents=latents,
            context=context, context_mask=context_mask, timestep=timestep,
            fuse_vae_embedding_in_latents=True)
        print(f"[repl] pre t_mod shape={tuple(pre['t_mod'].shape)} "
              f"x shape={tuple(pre['x'].shape)}")
        blk = vd.blocks[3]
        # Block 3's true input is the stream captured entering it, not pre['x'].
        x = off["block3:sin:in"].to(DEVICE, DTYPE)
        t_mod = pre["t_mod"].to(DTYPE)
        ctx = pre["context"]
        cmask = pre["context_mask"]
        has_seq = len(t_mod.shape) == 4
        cd = 2 if has_seq else 1
        s_msa, sh_msa, g_msa, s_mlp, sh_mlp, g_mlp = (
            blk.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=cd)
        if has_seq:
            s_msa, sh_msa, g_msa, s_mlp, sh_mlp, g_mlp = (
                s_msa.squeeze(2), sh_msa.squeeze(2), g_msa.squeeze(2),
                s_mlp.squeeze(2), sh_mlp.squeeze(2), g_mlp.squeeze(2))
        print(f"[repl] has_seq={has_seq} gate_msa shape={tuple(g_msa.shape)}")
        r1 = rel(g_msa.detach().float().cpu(), gate_o)  # vs from-hook reconstruction
        print(f"[repl] gate_msa vs decomp gate_o rel={r1['rel_l2']:.3e}")

        input_x = (blk.self_attn_norm(x) * (1 + s_msa) + sh_msa)
        attn_out = blk.gated_delta(input_x)[0]
        full_x = x + g_msa * attn_out
        r2 = rel(full_x.detach().float().cpu(), off["block3:cin:in"])
        print(f"[repl] after-gate vs measured cin rel={r2['rel_l2']:.3e} "
              f"(norms {float(full_x.detach().float().cpu().norm()):.0f} vs "
              f"{float(off['block3:cin:in'].norm()):.0f})")

        dx = blk.cross_attn_norm(full_x)
        ca = blk.cross_attn(dx, ctx, attn_mask=cmask)
        if isinstance(ca, tuple):
            ca = ca[0]
        full_x2 = full_x + ca
        dist_in = blk.ffn_norm(full_x2) * (1 + s_mlp) + sh_mlp
        r3 = rel(dist_in.detach().float().cpu(), off["block3:ffn_in:in"])
        print(f"[repl] pre-ffn vs measured ffn_in rel={r3['rel_l2']:.3e}")
        report["block3_replication"] = {
            "t_mod_shape": list(pre["t_mod"].shape), "has_seq": has_seq,
            "gate_msa_vs_hook": r1, "after_gate_vs_cin": r2, "pre_ffn_vs_ffn_in": r3,
        }

        # Same replication on OUR block 3 with our captured stream/t_mod.
        mblk = v.blocks[3]
        x_u = ours["block3:sin:in"].to(DEVICE, DTYPE)
        tmod_u_dev = ours["tmod"].to(DEVICE, DTYPE)          # [1,T,6,dim]
        vals = (mblk.modulation + tmod_u_dev).chunk(6, dim=2)
        g_u2 = vals[2].squeeze(2)
        norm_x = mblk.self_attn_norm(x_u)
        input_x_u = norm_x * (1 + vals[0].squeeze(2)) + vals[1].squeeze(2)
        gdn_in_u = ours["block3:gdn_in:in"].to(DEVICE, DTYPE)
        r_in = rel(input_x_u.detach().float().cpu(), gdn_in_u.float().cpu())
        print(f"[repl-ours] input_x norm={float(input_x_u.float().norm()):.0f} "
              f"vs forward gdn_in norm={float(gdn_in_u.float().norm()):.0f} "
              f"rel={r_in['rel_l2']:.3e}")
        with torch.no_grad():
            gated_u = mblk.gated_delta(input_x_u)
        after_u = x_u + g_u2 * gated_u
        r4 = rel(after_u.detach().float().cpu(), ours["block3:cin:in"])
        print(f"[repl-ours] after-gate vs measured cin rel={r4['rel_l2']:.3e} "
              f"(norms {float(after_u.norm()):.0f} vs "
              f"{float(ours['block3:cin:in'].float().norm()):.0f})")
        print(f"[repl-ours] gate norm={float(g_u2.float().norm()):.0f} "
              f"official gate norm={float(g_msa.float().norm()):.0f} "
              f"gated norm={float(gated_u.float().norm()):.0f} "
              f"official gated norm={float(attn_out.float().norm()):.0f}")
        print(f"[repl-ours] gated_u vs manual_gated rel="
              f"{rel(gated_u.detach().float().cpu(), ours['block3:manual_gated'])['rel_l2']:.3e} "
              f"g_u2 vs manual_gate rel="
              f"{rel(g_u2.detach().float().cpu(), ours['block3:manual_gate'])['rel_l2']:.3e} "
              f"after_gate vs manual_after_gate rel="
              f"{rel(after_u.detach().float().cpu(), ours['block3:manual_after_gate'])['rel_l2']:.3e} "
              f"manual_after_gate vs hook cin rel="
              f"{rel(ours['block3:manual_after_gate'], ours['block3:cin:in'])['rel_l2']:.3e}")
        report["block3_replication_ours"] = {
            "after_gate_vs_cin": r4,
            "gate_norm": float(g_u2.float().norm()),
            "official_gate_norm": float(g_msa.float().norm()),
            "gated_norm": float(gated_u.float().norm()),
            "official_gated_norm": float(attn_out.float().norm()),
        }

        # 2x2 decomposition for the final velocity: swap head module and t.
        #   our head + OFFICIAL t on OUR x -> isolates the t contribution
        #   official head + OFFICIAL t on OUR x -> isolates head weights
        t_official = pre["t"].to(DTYPE)                     # [1, T, dim]
        dt = (t_official.float().cpu() - t.float().cpu()).abs()
        print(f"[head-swap] t rel={rel(t_official.detach().float().cpu(), t.detach().float().cpu())['rel_l2']:.3e} "
              f"t_max_diff={float(dt.max()):.3e} frac_nonzero={float((dt > 0).float().mean()):.3f} "
              f"official_t_dtype={pre['t'].dtype} our_t_dtype={t.dtype} "
              f"official_t_shape={tuple(pre['t'].shape)} our_t_shape={tuple(t.shape)}")
        vel_ours_head_off_t = v.head.unpatchify(v.head(x, t_official), pre["grid_size"])
        vel_off_head = vd.unpatchify(vd.head(x, t_official), pre["grid_size"])
        r_t = rel(vel_ours_head_off_t.detach().float().cpu(),
                  official_vel.detach().float().cpu())
        r_head = rel(vel_off_head.detach().float().cpu(),
                     official_vel.detach().float().cpu())
        print(f"[head-swap] our-head + official-t (our x): rel={r_t['rel_l2']:.3e}")
        print(f"[head-swap] official-head + official-t (our x): rel={r_head['rel_l2']:.3e}"
              f"  (our full vel rel was 1.412)")
        report["head_swap"] = {"our_head_official_t": r_t,
                               "official_head_official_t_our_x": r_head}

        # ---- full 32-block replication via the official class methods -------
        # Run every official block through its own forward() (same weights,
        # same pre tensors).  The block-internal attention module may differ
        # from the wrapper's BlockMask path only at kernel level.
        xr = pre["x"].to(DTYPE)
        blk0_ok = None
        for i, blk in enumerate(vd.blocks):
            out_i = blk.forward(xr, pre["context"], pre["t_mod"].to(DTYPE),
                                pre["freqs"], pre["grid_size"], pre["context_mask"])
            if i == 0:
                b0 = out_i.detach().float().cpu()
            xr = out_i
        vel_off_repl = vd.head(xr, pre["t"].to(DTYPE))
        vel_off_repl = vd.unpatchify(vel_off_repl, pre["grid_size"])
        r_repl = rel(vel_off_repl.detach().float().cpu(),
                     official_vel.detach().float().cpu())
        print(f"[full-repl] official class-method chain vs official vel rel="
              f"{r_repl['rel_l2']:.3e} (norms {float(vel_off_repl.float().norm()):.0f})")
        # our final stream vs official final stream (direct, no hooks)
        x_ours_final = ours["block31:out"]
        r_stream = rel(x_ours_final, xr.detach().float().cpu())
        print(f"[full-repl] our x_final vs official x_final rel={r_stream['rel_l2']:.3e} "
              f"(norms {float(x_ours_final.float().norm()):.0f} vs "
              f"{float(xr.detach().float().cpu().norm()):.0f})")
        report["full_replication"] = {"vel_vs_official": r_repl, "x_final_rel": r_stream}

        # Cross head/unpatchify: same official-class-chain stream into BOTH
        # heads.  If our head+unpatchify diverges here, the bug is in the
        # head/unpatchify layer itself, not in the stream.
        vel_ours_head_on_xr = v.head.unpatchify(v.head(xr, pre["t"].to(DTYPE)),
                                                pre["grid_size"])
        r_cross = rel(vel_ours_head_on_xr.detach().float().cpu(),
                      official_vel.detach().float().cpu())
        print(f"[cross-head] our head + unpatchify on official xr stream rel="
              f"{r_cross['rel_l2']:.3e}  (official head on same stream: "
              f"{r_repl['rel_l2']:.3e})")
        # And the same token-level head output through both unpatchify impls.
        head_tok = vd.head(xr, pre["t"].to(DTYPE))
        vel_a = v.head.unpatchify(head_tok, pre["grid_size"])
        vel_b = vd.unpatchify(head_tok, pre["grid_size"])
        r_up = rel(vel_a.detach().float().cpu(), vel_b.detach().float().cpu())
        print(f"[cross-head] same tokens, our unpatchify vs official unpatchify rel="
              f"{r_up['rel_l2']:.3e}")
        report["cross_head"] = {"ours_on_xr": r_cross, "unpatchify_impls": r_up}

    out_path = REPO / "results/official_layerwise_probe.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
