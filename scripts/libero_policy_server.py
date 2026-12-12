"""LIBERO policy service over the official rollout protocol, on the official
deployment semantics (ROCm/gfx1151).

Implements the official closed-loop contract (tools/closed_loop_benchmarks/
evaluation/server.py + run_libero.py): the client sends the composed
[agentview | wrist] PNG and the physical UAS-256 state; the service owns the
checkpoint, normalization stats, UAS masks and returns a denormalized UAS
action chunk [horizon, 256].

Policy core (src/kairos_rocm KairosWAM.predict_action_deploy) mirrors the
official WanVideoPipelineACE.infer_action SimpleWAM deployment loop:
- one video DiT prefill (clean history t=0 + Gaussian future at the fully
  noised endpoint), K/V cached once;
- 5-step mutual co-denoise of the joint [UAS-256 | latent-32] action stream;
- physical FPS RoPE: video positions arange(T)*base_fps/fps (LIBERO bucket
  visual_512_256_20_20_37: fps=20/3 after the stride-3 downsample, base 16),
  UAS tokens on the action clock (action_fps=20, offset 1), latent tokens on
  the co-latent clock (co_latent_fps=20, offset 1);
- UAS input mask re-zeros inactive slots at input and after every step;
- noise contract: fresh CPU fp32 generators (video+action from seed,
  co-latent from seed+1);
- per-request prompt built with the official conditioning chain
  (kairos.inference.embodiment_prompt + task_prompt, all-public mappings):
  embodiment prefix + ' ' + raw task instruction, Qwen-encoded per request;
- benchmark bank: 'libero' (head_real / input encoders).

Run (GPU venv):
  /home/aaa/alpamayo2-edge-rocm-repro/venv-rocm10/bin/python \
      scripts/libero_policy_server.py --prompt "..." [--port 8008]
"""
import argparse
import base64
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

REPO = Path("/home/aaa/kairos32-rocm-repro")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "upstream" / "kairos-main"))

from kairos_rocm.pipeline import KairosWAM  # noqa: E402
from kairos_rocm.text_encoder import QwenTextEncoder  # noqa: E402
from load_checkpoint import load_checkpoint  # noqa: E402


def _stub_package(name: str, path: Path) -> None:
    """Register a package bypassing its __init__ (kairos.datasets pulls mmengine)."""
    import types
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


# The VAE lives in kairos-main; the official UAS stats/image-transform live in
# kairos32-official.  Both install a top-level `kairos` package, so load the
# VAE first and then re-point sys.modules["kairos"] at the official tree.
from kairos.modules.vaes.wan_video_vae import WanVideoVAE38  # noqa: E402

_OFFICIAL = REPO / "upstream" / "kairos32-official" / "kairos"
_stub_package("kairos", _OFFICIAL)
_stub_package("kairos.datasets", _OFFICIAL / "datasets")
_stub_package("kairos.datasets.uas_wholebody", _OFFICIAL / "datasets" / "uas_wholebody")
_stub_package("kairos.inference", _OFFICIAL / "inference")
from kairos.datasets.uas_wholebody.stats import (  # noqa: E402
    denormalize_q1_q99,
    normalize_q1_q99,
)
from kairos.inference.image_transform import Video_Resize_To_Target_WH  # noqa: E402

# kairos/datasets/lerobot_posttrain_dataset.py:39 (its module pulls the heavy
# dataset stack, so the constant is mirrored verbatim here)
PROMPT_TEMPLATE = ("A video recorded from a robot's point of view executing the "
                   "following instruction: {task}")

CHECKPOINT = REPO / "checkpoints/Kairos3.2-WAM-14B-Generalist/model.safetensors"
QWEN_DIR = REPO / "checkpoints/Qwen3.5-9B"
VAE_PATH = REPO / "checkpoints/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
STATS_PATH = REPO / "upstream/kairos32-official/tools/closed_loop_benchmarks/checkpoints/Generalist/normalization/libero.json"

TARGET_WH = (512, 256)  # libero_published bucket visual_512_256_20_20_37
HORIZON = 36
DENOISING_STEPS = 5
BENCHMARK_HEAD = "libero"
LIBERO_ACTIVE = tuple(range(14, 23)) + (32,)

CONTRACT = dict(action='libero_wholebody_chunk_anchor_v2_osc_scaled',
                gripper='openness_0_closed_1_open', rot6d='column_major')

INFER_CONFIG = REPO / ("upstream/kairos32-official/tools/closed_loop_benchmarks/"
                       "checkpoints/420k/inference_config.json")


def _libero_conditioning():
    """Replicate evaluation.conditioning.TrainingConditioning for benchmark
    'libero' (leaf libero_published) from the public inference_config.json:
    the embodiment prefix comes from kairos.inference.embodiment_prompt with
    the public kairos.inference.embodiment_mapping (the private mapping_file
    path in the config is unused by the released package)."""
    config = json.loads(INFER_CONFIG.read_text())
    leaf = next(leaf for leaf in config["dataset_lps"]["datasets"]
                if leaf["dataset_name"] == "libero_published")
    from kairos.inference.embodiment_prompt import (
        build_embodiment_prefix,
        prepare_embodiment_prompt_cfg,
    )
    cfg = prepare_embodiment_prompt_cfg(leaf["embodiment_prompt_cfg"])
    cameras = leaf["camera_keys"]
    metadata = dict(dataset_name="libero_published", primary_camera=cameras[0],
                    eposide_view_name=cameras[0], multi_view_view_names=cameras)
    prefix = build_embodiment_prefix(metadata, cfg)
    if not prefix or "unspecified" in prefix:
        raise ValueError(f"Unresolved libero embodiment prompt: {prefix!r}")
    return cfg, metadata, prefix


class Policy:
    def __init__(self, prompt: str | None = None, benchmark_head: str = BENCHMARK_HEAD):
        device = torch.device("cuda")
        dtype = torch.bfloat16
        self.device, self.dtype = device, dtype
        self.stats = json.loads(STATS_PATH.read_text())
        self.state_mask = np.array([i in LIBERO_ACTIVE for i in range(256)], bool)

        print("[load] official conditioning contract ...", flush=True)
        self.embodiment_cfg, self.embodiment_metadata, self.embodiment_prefix = _libero_conditioning()
        print(f"[load] prefix: {self.embodiment_prefix!r}", flush=True)

        print("[load] vae ...", flush=True)
        t0 = time.perf_counter()
        vae_state = torch.load(VAE_PATH, map_location="cpu", weights_only=True)
        converted = WanVideoVAE38.state_dict_converter().from_civitai(vae_state)
        vae = WanVideoVAE38().eval()
        vae.load_state_dict(converted, assign=True)
        self.vae = vae.to(dtype=dtype, device=device)
        print(f"[load] vae done {time.perf_counter()-t0:.1f}s", flush=True)

        print("[load] qwen text encoder (resident, per-request prompt) ...", flush=True)
        t0 = time.perf_counter()
        self.text_encoder = QwenTextEncoder(str(QWEN_DIR), device, dtype=dtype)
        print(f"[load] qwen done {time.perf_counter()-t0:.1f}s", flush=True)

        print("[load] dit checkpoint ...", flush=True)
        t0 = time.perf_counter()
        video, action = load_checkpoint(CHECKPOINT, device="cuda")
        self.engine = KairosWAM(video, action, device, dtype)
        torch.cuda.empty_cache()
        print(f"[load] dit done {time.perf_counter()-t0:.1f}s "
              f"free={torch.cuda.mem_get_info()[0]/2**30:.1f}GiB", flush=True)
        self.benchmark_head = benchmark_head
        self.resize = Video_Resize_To_Target_WH(keep_ratio=True, padding_mode="edge")
        self.checkpoint = str(CHECKPOINT)

    def _history_latents(self, png_bytes: bytes) -> torch.Tensor:
        from PIL import Image
        image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        frames = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1)[None]
        resized = self.resize(dict(video_frames=frames, target_resize_wh=TARGET_WH))
        frame = (resized["video_frames"][0].to(self.device, self.dtype).float() / 127.5 - 1.0)
        video_rgb = frame.unsqueeze(1).to(self.dtype)  # [C, 1, H, W] (official encode items are [C,T,H,W])
        with torch.inference_mode():
            latent = self.vae.encode([video_rgb], self.device)[0]  # [48, Lt, h, w]
        return latent.unsqueeze(0).to(self.dtype)

    def _encode_prompt(self, instruction: str):
        """Official conditioning.prompt chain: strip any POV wrapper, prepend
        the deterministic embodiment prefix, Qwen-encode."""
        import random

        from kairos.inference.embodiment_prompt import maybe_apply_embodiment_prompt
        from kairos.inference.task_prompt import model_prompt

        task = model_prompt(self.benchmark_head, instruction)
        prompt = maybe_apply_embodiment_prompt(
            task, self.embodiment_metadata, self.embodiment_cfg, random.Random(0))
        return self.text_encoder.encode([prompt])

    def predict(self, request: dict) -> dict:
        state = np.asarray(request["state_uas"], dtype=np.float32)
        if state.shape != (256,) or not np.isfinite(state).all():
            raise ValueError("state_uas must be a finite physical 256-vector")
        instruction = request.get("prompt")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("prompt must be a nonempty task instruction")
        horizon = int(request.get("horizon", HORIZON))
        if horizon != HORIZON:
            raise ValueError(f"horizon must be {HORIZON} (training branch)")
        steps = int(request.get("denoising_steps", DENOISING_STEPS))
        if steps != DENOISING_STEPS:
            raise ValueError("protocol requires five denoising steps")

        state_norm = normalize_q1_q99(state[None], self.stats["state"],
                                      self.state_mask[None].copy())
        state_norm[0][~self.state_mask] = 0.0
        robot_state = torch.as_tensor(state_norm, device=self.device, dtype=self.dtype)
        context, context_mask = self._encode_prompt(instruction)

        png = base64.b64decode(request["image_png"], validate=True)
        history_latents = self._history_latents(png)
        action_mask = torch.zeros(1, horizon, 256, dtype=torch.bool, device=self.device)
        action_mask[0, :, LIBERO_ACTIVE] = True
        generator_seed = int(request.get("seed", 0))

        # Official deployment contract for the LIBERO bucket
        # visual_512_256_20_20_37 (temporal_contract: video 20 fps, stride 3,
        # VAE compression 4 -> 13 VAE input frames = 4 latent frames;
        # action/latent horizons 36 at 20 Hz).
        with torch.inference_mode():
            real_a, co_a = self.engine.predict_action_deploy(
                history_latents, context, context_mask, robot_state,
                action_mask, self.benchmark_head,
                fps=20.0 / 3.0, action_fps=20.0, co_latent_fps=20.0,
                fps_rope_base_fps=16.0, action_start_frame_offset=1.0,
                latent_future_frames=3, action_horizon=horizon,
                co_latent_horizon=horizon, num_steps=steps, seed=generator_seed,
            )
        values = real_a.float().cpu().numpy()
        if values.shape != (1, horizon, 256) or not np.isfinite(values).all():
            raise RuntimeError(f"invalid action output {values.shape}")
        values[0][:, ~self.state_mask] = 0.0
        # Official server.py contract: denormalize with the embodiment action
        # stats before returning (gripper slot 32 keeps its own 0-1 scale;
        # inactive slots return 0).
        from kairos.datasets.uas_wholebody.stats import denormalize_q1_q99
        action_mask_np = np.broadcast_to(self.state_mask, values.shape).copy()
        physical = denormalize_q1_q99(values, self.stats["action"], action_mask_np)
        if not np.isfinite(physical).all():
            raise RuntimeError("non-finite denormalized action")
        return dict(benchmark=self.benchmark_head, checkpoint=self.checkpoint,
                    denoising_steps=steps, horizon=horizon,
                    action_uas=physical[0].tolist(),
                    action_slots=list(LIBERO_ACTIVE),
                    active_slots=LIBERO_ACTIVE,
                    libero_contract=CONTRACT,
                    video_fps=20.0 / 3.0, vae_frames=4,
                    co_latent_horizon=horizon, co_latent_fps=20.0,
                    latent_action_codenoise=True,
                    policy_core="kairos_rocm SimpleWAM deploy loop "
                                "(one video prefill + 5-step mutual co-denoise, "
                                "physical FPS RoPE)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=None,
                        help="deprecated: prompts come per request; kept for compatibility")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--benchmark-head", default=BENCHMARK_HEAD)
    args = parser.parse_args()

    policy = Policy(args.prompt, args.benchmark_head)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "unknown endpoint"})
            self.reply(200, dict(checkpoint=policy.checkpoint,
                                 benchmark_head=policy.benchmark_head,
                                 horizon=HORIZON, denoising_steps=DENOISING_STEPS,
                                 target_wh=list(TARGET_WH),
                                 libero_contract=CONTRACT,
                                 video_fps=20.0 / 3.0, vae_frames=4,
                                 co_latent_fps=20.0,
                                 policy_core="kairos_rocm SimpleWAM deploy loop "
                                             "(one video prefill + 5-step mutual co-denoise, "
                                             "physical FPS RoPE)"))

        def do_POST(self):
            if self.path != "/predict":
                return self.reply(404, {"error": "unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16 * 1024 * 1024:
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(length))
                result = policy.predict(request)
            except (ValueError, KeyError, TypeError) as exc:
                return self.reply(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                return self.reply(500, {"error": str(exc)})
            self.reply(200, result)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"SERVING {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
